"""Batch runner for the ablation variants of BCN.

The variants cover all eight method-section claims plus the calibration-stage
consistency refinement:
  BCN          the full model
  BCN-ns       without the sparse penalty, lambda_s = 0 (also disables Stage-3 pruning)
  BCN-nh       without the local independence constraint, lambda_c = 0
  BCN-nsnh     without both sparse penalty and local independence constraint
  BCN-np       without the screening mask, C is all ones
  BCN-Gauss    the GMM likelihood replaced by a Gaussian maximum likelihood proxy
  BCN-nRLOO    without the leave-one-out baseline (zero-baseline REINFORCE, b = 0)
  BCN-2st      the joint learning replaced by learning the graph first
  BCN-nPrune   without Stage-3 calibration Vuong pruning / orient / forward recovery

Usage:
    python run_ablation.py <dataset> <n_seeds> [--variants v1,v2] [--force]
                           [--timeout 7200] [key=value ...]
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import shutil
import statistics as st
import subprocess
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from paths import PROJECT_ROOT, env_python


HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = PROJECT_ROOT
RESULTS = os.path.join(ROOT, "results")

PYTHON = env_python("lges")
WORKER = os.path.join(HERE, "_worker_bcn.py")

# Each variant is expressed by the configuration overrides it needs.
VARIANTS = {
    "BCN": [],
    "BCN-ns": ["lam_s=0"],
    "BCN-nh": ["lam_c=0"],
    "BCN-nsnh": ["lam_s=0", "lam_c=0"],
    "BCN-np": ["use_screening=0"],
    "BCN-Gauss": ["use_gmm=0"],
    "BCN-nRLOO": ["use_rloo=0"],
    "BCN-2st": ["two_stage=1"],
    "BCN-nPrune": ["calib_prune_tstat=0"],
}

FIELDS = [
    "variant", "dataset", "seed", "status", "shd", "shd_skel", "dir_err",
    "prec", "rec", "f1", "missing", "extra", "reversed", "n_edges_est",
    "n_edges_true", "runtime_sec",
]


def _try_reuse_formal_bcn(dataset: str, seed: int, out_json: str) -> dict | None:
    """Reuse formal results/bcn/<dataset>/seed<N>.json for the full BCN row."""
    src = os.path.join(RESULTS, "bcn", dataset, f"seed{seed}.json")
    if not os.path.exists(src):
        return None
    with open(src, encoding="utf-8") as f:
        rec = json.load(f)
    if rec.get("status", "ok") != "ok" or "f1" not in rec:
        return None
    os.makedirs(os.path.dirname(out_json), exist_ok=True)
    shutil.copy2(src, out_json)
    rec["status"] = "ok"
    return rec


def run_one(variant: str, dataset: str, seed: int, base: list,
            timeout: int = 7200, force: bool = False) -> dict:
    out_dir = os.path.join(RESULTS, "ablation", dataset, variant)
    os.makedirs(out_dir, exist_ok=True)
    out_json = os.path.join(out_dir, f"seed{seed}.json")

    if not force and os.path.exists(out_json):
        with open(out_json, encoding="utf-8") as f:
            existing = json.load(f)
        if existing.get("status") == "ok" and "f1" in existing:
            return existing

    if not force and variant == "BCN" and not base:
        reused = _try_reuse_formal_bcn(dataset, seed, out_json)
        if reused is not None:
            return reused

    if os.path.exists(out_json):
        os.remove(out_json)

    cmd = [PYTHON, WORKER, dataset, str(seed), out_json] + VARIANTS[variant] + base
    start = time.time()
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        record = {"variant": variant, "dataset": dataset, "seed": seed,
                  "status": "unfinished", "runtime": time.time() - start,
                  "timeout_sec": timeout}
        with open(out_json, "w", encoding="utf-8") as f:
            json.dump(record, f, ensure_ascii=False, indent=2)
        return record
    if proc.returncode != 0 or not os.path.exists(out_json):
        raise RuntimeError(
            f"{variant} dataset={dataset} seed={seed} failed:\n"
            f"{proc.stdout[-800:]}\n{proc.stderr[-800:]}")
    with open(out_json, encoding="utf-8") as f:
        record = json.load(f)
    record["status"] = "ok"
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(record, f, ensure_ascii=False, indent=2)
    return record


def write_summary(dataset: str, n_seeds: int) -> str:
    """Rebuild summary.csv from all variant JSONs currently on disk."""
    rows = []
    for variant in VARIANTS:
        for seed in range(n_seeds):
            p = os.path.join(RESULTS, "ablation", dataset, variant, f"seed{seed}.json")
            if not os.path.exists(p):
                continue
            with open(p, encoding="utf-8") as f:
                res = json.load(f)
            row = {"variant": variant, "dataset": dataset, "seed": seed,
                   "status": res.get("status", "ok"),
                   "runtime_sec": round(res.get("runtime", 0.0), 4)}
            for key in ("shd", "shd_skel", "dir_err", "prec", "rec", "f1",
                        "missing", "extra", "reversed", "n_edges_est",
                        "n_edges_true"):
                row[key] = res.get(key, "")
            rows.append(row)

    csv_dir = os.path.join(RESULTS, "ablation", dataset)
    os.makedirs(csv_dir, exist_ok=True)
    csv_path = os.path.join(csv_dir, "summary.csv")
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    return csv_path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("dataset", help="dataset name, e.g. ecoli70 or light_tunnel")
    parser.add_argument("n_seeds", type=int, help="number of seeds (0..n_seeds-1)")
    parser.add_argument("--variants", default=",".join(VARIANTS.keys()),
                        help="comma-separated variant names")
    parser.add_argument("--timeout", type=int, default=7200)
    parser.add_argument("--force", action="store_true",
                        help="re-run even if seed JSON already exists")
    args, extra = parser.parse_known_args()

    base = [item for item in extra if "=" in item]
    chosen = [v.strip() for v in args.variants.split(",") if v.strip()]
    for v in chosen:
        if v not in VARIANTS:
            raise SystemExit(f"unknown variant: {v}")

    for variant in chosen:
        v_ok = []
        for seed in range(args.n_seeds):
            t0 = time.time()
            res = run_one(variant, args.dataset, seed, base,
                          timeout=args.timeout, force=args.force)
            if res["status"] == "ok":
                v_ok.append(res)
                elapsed = time.time() - t0
                tag = "(reused)" if elapsed < 1.0 else f"{elapsed:.0f}s"
                print(f"{variant:12s} [{args.dataset}] seed={seed} "
                      f"SHD={res['shd']:.0f} F1={res['f1']:.4f} "
                      f"漏={res.get('missing', '?')} 多={res.get('extra', '?')} "
                      f"反={res.get('reversed', '?')} {tag}", flush=True)
            else:
                print(f"{variant:12s} [{args.dataset}] seed={seed} 未完成（超时）",
                      flush=True)
        if v_ok:
            f1s = [r["f1"] for r in v_ok]
            shds = [r["shd"] for r in v_ok]
            f1_s = f"{st.mean(f1s):.4f}" + (f"+/-{st.stdev(f1s):.4f}" if len(f1s) > 1 else "")
            shd_s = f"{st.mean(shds):.1f}" + (f"+/-{st.stdev(shds):.1f}" if len(shds) > 1 else "")
            print(f"  => {variant:12s} summary ({len(v_ok)}/{args.n_seeds}): "
                  f"F1={f1_s}  SHD={shd_s}", flush=True)
        write_summary(args.dataset, args.n_seeds)

    csv_path = write_summary(args.dataset, args.n_seeds)
    print(f"\nwrote {csv_path}", flush=True)


if __name__ == "__main__":
    main()
