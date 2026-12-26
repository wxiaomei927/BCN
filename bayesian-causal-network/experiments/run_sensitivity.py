"""Controlled hyperparameter sensitivity analysis for ALL 6 core BCN v2 hyperparameters
on independent ECOLI70 seed=2 (zero test-set leakage).

Sweeps all 6 core hyperparameters one factor at a time around the locked defaults
(lam_g=0.01, gamma=0.003, n_components=3, lam_s=0.01, lam_c=0.05, t_prune=2.0),
reporting 3-seed mean +/- std and caching completed grid points in
results/tuning/ecoli70_seed2_v2_sensitivity.json so incremental reruns reuse
already-computed points.
"""

from __future__ import annotations

import argparse
import json
import os
import statistics as st
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from paths import PROJECT_ROOT

from bcn.train import BCNConfig, train
from datasets import evaluate
from datasets.ecoli70 import load_ecoli70
from utils.metrics import error_breakdown


OUT_PATH = os.path.join(
    PROJECT_ROOT, "results", "tuning", "ecoli70_seed2_v2_sensitivity.json"
)

SWEEPS = [
    ("lam_g", [0.002, 0.005, 0.01, 0.03, 0.05]),
    ("gamma", [0.001, 0.003, 0.01, 0.03, 0.05]),
    ("n_components", [1, 2, 3, 4, 5]),
    ("lam_s", [0.0, 0.003, 0.01, 0.03, 0.05]),
    ("lam_c", [0.0, 0.02, 0.05, 0.10, 0.20]),
    ("t_prune", [0.0, 1.5, 2.0, 2.5, 3.0]),
]


def _load_existing() -> dict:
    if not os.path.exists(OUT_PATH):
        return {}
    with open(OUT_PATH, encoding="utf-8") as f:
        return json.load(f)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--force", action="store_true",
                        help="recompute all grid points even if cached on disk")
    args = parser.parse_args()

    x, _w_dag, w_mec, _ = load_ecoli70(seed=2)
    seeds = [0, 1, 2]

    prev = {} if args.force else _load_existing().get("sweeps", {})
    all_results = {"dataset": "ecoli70_seed2", "seeds": seeds, "sweeps": {}}

    # Reuse default-config runs across all 6 sweeps
    default_records = None
    if not args.force:
        for p_rows in prev.values():
            for item in p_rows:
                if item.get("is_default") and item.get("runs"):
                    default_records = item["runs"]
                    break
            if default_records is not None:
                break

    for param, values in SWEEPS:
        print(f"\n=== Sensitivity sweep: {param} ===", flush=True)
        prev_map = {item["value"]: item for item in prev.get(param, [])}
        rows = []
        for val in values:
            base = BCNConfig()
            is_default = getattr(base, param) == val

            if not args.force and val in prev_map and prev_map[val].get("runs"):
                recs = prev_map[val]["runs"]
                reused_tag = " [cached]"
            elif is_default and default_records is not None:
                recs = default_records
                reused_tag = " [shared]"
            else:
                reused_tag = ""
                recs = []
                for sd in seeds:
                    cfg = BCNConfig(seed=sd)
                    setattr(cfg, param, val)
                    if param == "t_prune" and val == 0.0:
                        cfg.use_refine = False
                    if param == "lam_c" and val == 0.0:
                        cfg.use_local_hsic = False
                    t0 = time.perf_counter()
                    model = train(x, cfg)
                    dt = time.perf_counter() - t0
                    m = evaluate(model.graph, w_mec)
                    b = error_breakdown(model.graph, w_mec)
                    recs.append({
                        "seed": sd,
                        "runtime": round(dt, 3),
                        **{k: float(v) for k, v in m.items()},
                        **{k: int(v) for k, v in b.items()},
                    })
                if is_default:
                    default_records = recs

            summary = {
                "value": val,
                "is_default": is_default,
                "f1": round(st.mean(r["f1"] for r in recs), 4),
                "f1_std": round(st.stdev(r["f1"] for r in recs), 4),
                "prec": round(st.mean(r["prec"] for r in recs), 4),
                "rec": round(st.mean(r["rec"] for r in recs), 4),
                "shd": round(st.mean(r["shd"] for r in recs), 1),
                "shd_std": round(st.stdev(r["shd"] for r in recs), 1),
                "missing": round(st.mean(r["missing"] for r in recs), 1),
                "extra": round(st.mean(r["extra"] for r in recs), 1),
                "reversed": round(st.mean(r["reversed"] for r in recs), 1),
                "runtime": round(st.mean(r["runtime"] for r in recs), 1),
                "runs": recs,
            }
            rows.append(summary)
            mark = " [default]" if is_default else ""
            print(
                f"  {param}={val:<6}{mark:10s}{reused_tag:9s} "
                f"F1={summary['f1']:.4f}+/-{summary['f1_std']:.4f} "
                f"P={summary['prec']:.4f} R={summary['rec']:.4f} "
                f"SHD={summary['shd']:.1f} (miss={summary['missing']:.1f} "
                f"ex={summary['extra']:.1f} rev={summary['reversed']:.1f}) {summary['runtime']:.1f}s",
                flush=True,
            )
        all_results["sweeps"][param] = rows
        os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)
        with open(OUT_PATH, "w", encoding="utf-8") as f:
            json.dump(all_results, f, ensure_ascii=False, indent=2)

    print(f"\nwrote {OUT_PATH}", flush=True)


if __name__ == "__main__":
    main()
