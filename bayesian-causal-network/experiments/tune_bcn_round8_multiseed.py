"""Round 8 multi-seed BCN tuning on independent tuning set (ECOLI70 seed=2).

To eliminate single-seed winner's curse and minimise seed-to-seed variance,
every candidate is evaluated across 3 independent algorithm seeds (0, 1, 2) on
the SAME independent tuning data (ECOLI70 seed=2) — strictly zero peeking at
LightTunnel, ECOLI70 seed=1, or CauScale-NL.

Tests four principled improvements together:
  1. Higher-recall screening (lam_g=0.015, gamma=0.025 -> keep ~65-66/70 = 94%)
     paired with Stage-3 Vuong pruning.
  2. Delayed Plackett-Luce temperature annealing (pl_tau_delay=0.40) so rho
     explores freely before sharpening.
  3. Higher-recall Eq.(20) initial extraction (kappa=0.25 vs 0.50) feeding
     Stage-3 K-fold CV Vuong pruning (tstat=2.5 vs 3.0).
  4. Stage-3 Eq.(14) acyclic orientation refinement (eq14_acyclic_orient +
     second-pass pruning) to repair local-minimum edge reversals and moral edges.
"""

from __future__ import annotations

import json
import os
import statistics as st
import sys
import time
from dataclasses import asdict

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from paths import PROJECT_ROOT

ROOT = PROJECT_ROOT
from bcn.pruning import cv_backward_prune, eq14_acyclic_orient
from bcn.screening import screen
from bcn.train import BCNConfig, extract_graph, train
from datasets import evaluate
from datasets.ecoli70 import load_ecoli70
from utils.metrics import error_breakdown

DATA_SEED = 2
ALGO_SEEDS = [0, 1, 2]
OUT_DIR = os.path.join(ROOT, "results", "tuning")
OUT_JSON = os.path.join(OUT_DIR, "ecoli70_seed2_round8_multiseed.json")
TUNED_JSON = os.path.join(ROOT, "configs", "tuned.json")


def eval_full(graph: np.ndarray, truth: np.ndarray) -> dict:
    m = evaluate(graph, truth)
    b = error_breakdown(graph, truth)
    return {**m, **b}


def main() -> None:
    os.makedirs(OUT_DIR, exist_ok=True)
    x, w_dag, w_mec, _ = load_ecoli70(seed=DATA_SEED)
    n_true = int(w_dag.sum())
    print(f"Round 8 multi-seed tuning: ECOLI70 data_seed={DATA_SEED}, algo_seeds={ALGO_SEEDS}, "
          f"X={x.shape}, true_edges={n_true}", flush=True)

    base_kw = dict(
        lam_g=0.015, gamma=0.06, screen_fc2_l2=0.05, screen_steps=300,
        screen_proximal=False, screen_cosine_lr=True, screen_skip=True,
        screen_hidden=32,
        hidden=32, use_skip=True,
        steps=600, warmup_steps=120, n_samples=8, batch_size=256,
        init_prob=0.5, lam_s=0.02, lam_c=0.05, hsic_ref=0.01,
        lr_cpd=0.01, lr_struct=0.05, order_loss="dense", order_loss_weight=2.0,
        node_level_rloo=True, local_order_rloo=True, symmetric_beta=False,
        per_node_hsic_bw=True, unbiased_hsic=True,
        cosine_lr=False, cpd_cosine_only=False, cpd_weight_decay=0.0,
        cpd_group_l1=0.015, cpd_fc2_l2=0.05, beta_clamp=0.0,
        pl_tau_end=0.20, pl_tau_delay=0.0, active_order_thr=0.0,
        adaptive_threshold=False, kappa=0.5, forward_only_threshold=True,
        sparse_on_expectation=False,
        calib_prune_tstat=0.0, calib_prune_folds=5, calib_prune_steps=120,
        calib_orient=False, calib_orient_margin=0.005,
    )

    stage2_configs = [
        ("C1_R7_base",         {}),
        ("C2_delay40",         {"pl_tau_delay": 0.40}),
        ("C3_hiRec_g025_loc",  {"gamma": 0.025, "pl_tau_delay": 0.40}),
        ("C4_hiRec_g025_glob", {"gamma": 0.025, "pl_tau_delay": 0.40, "local_order_rloo": False}),
    ]

    stage3_grid = [
        (0.50, 2.5, False),
        (0.50, 3.0, False),
        (0.50, 2.5, True),
        (0.50, 3.0, True),
        (0.25, 2.5, False),
        (0.25, 3.0, False),
        (0.25, 2.5, True),
        (0.25, 3.0, True),
    ]

    # Collect per-(stage2, stage3) metrics across all 3 algo seeds
    combo_records: dict[str, list[dict]] = {}
    combo_meta: dict[str, dict] = {}
    all_runs = []

    for cname, delta in stage2_configs:
        print(f"\n================ {cname} ================", flush=True)
        for aseed in ALGO_SEEDS:
            kw = dict(base_kw)
            kw.update(delta)
            kw["seed"] = aseed
            cfg = BCNConfig(**kw)

            t0 = time.time()
            c_mask, _ = screen(
                x, cfg.lam_g, cfg.gamma, cfg.screen_hidden,
                cfg.screen_steps, cfg.screen_lr, aseed,
                fc2_l2=cfg.screen_fc2_l2,
                cosine_lr=cfg.screen_cosine_lr,
                use_skip=cfg.screen_skip,
            )
            kept_scr = sum(1 for i, j in np.argwhere(w_dag > 0) if c_mask[i, j] > 0)
            model = train(x, cfg, c_mask=c_mask)
            dt_tr = time.time() - t0
            raw = eval_full(model.graph, w_mec)
            print(
                f"  [{cname} seed={aseed}] C={int(c_mask.sum()):3d}({kept_scr}/70) "
                f"RAW F1={raw['f1']:.4f} P={raw['prec']:.4f} R={raw['rec']:.4f} "
                f"SHD={raw['shd']:2.0f}(m={raw['missing']:2d} e={raw['extra']:2d} r={raw['reversed']:2d}) {dt_tr:.1f}s",
                flush=True,
            )

            rho_t = torch.as_tensor(model.rho, dtype=torch.float64)
            beta_t = torch.as_tensor(model.beta, dtype=torch.float64)
            cv_cache: dict = {}

            seed_out = {
                "config_name": cname, "algo_seed": aseed,
                "n_cand": int(c_mask.sum()), "kept_screen": kept_scr,
                "train_sec": round(dt_tr, 2), "raw": raw, "stage3": {},
            }

            for kappa, tstat, orient in stage3_grid:
                g0 = extract_graph(rho_t, beta_t, c_mask, model.edges, kappa, 0, False)
                t_p0 = time.time()
                gp = cv_backward_prune(
                    x, g0, k_folds=5, threshold=tstat, use_gmm=True,
                    hidden=16, n_components=3, steps=120, seed=aseed,
                    cache=cv_cache,
                )
                if orient:
                    gp = eq14_acyclic_orient(
                        x, gp, lam_c=cfg.lam_c, hsic_ref=cfg.hsic_ref,
                        k_folds=5, use_gmm=True, hidden=16, n_components=3,
                        steps=120, margin=0.005, seed=aseed, cache=cv_cache,
                    )
                    gp = cv_backward_prune(
                        x, gp, k_folds=5, threshold=tstat, use_gmm=True,
                        hidden=16, n_components=3, steps=120, seed=aseed,
                        cache=cv_cache,
                    )
                dt_p = time.time() - t_p0
                r = eval_full(gp, w_mec)
                r["s3_sec"] = round(dt_p, 2)
                s3_key = f"k{kappa}_t{tstat}_or{int(orient)}"
                full_key = f"{cname}__{s3_key}"
                seed_out["stage3"][s3_key] = r
                combo_records.setdefault(full_key, []).append(r)
                if full_key not in combo_meta:
                    mkw = dict(kw)
                    mkw["kappa"] = kappa
                    mkw["calib_prune_tstat"] = tstat
                    mkw["calib_orient"] = orient
                    combo_meta[full_key] = mkw
                print(
                    f"    {s3_key:<16} F1={r['f1']:.4f} P={r['prec']:.4f} R={r['rec']:.4f} "
                    f"SHD={r['shd']:2.0f}(m={r['missing']:2d} e={r['extra']:2d} r={r['reversed']:2d}) ({dt_p:.1f}s)",
                    flush=True,
                )
            all_runs.append(seed_out)

    # Rank all 32 combinations by 3-seed mean F1 (tie-break by lower mean SHD)
    print("\n================ 3-SEED SUMMARY (RANKED BY MEAN F1) ================", flush=True)
    summary = []
    for full_key, recs in combo_records.items():
        f1s = [r["f1"] for r in recs]
        shds = [r["shd"] for r in recs]
        precs = [r["prec"] for r in recs]
        recs_v = [r["rec"] for r in recs]
        revs = [r["reversed"] for r in recs]
        entry = {
            "key": full_key,
            "f1_mean": round(st.mean(f1s), 4),
            "f1_std": round(st.stdev(f1s), 4) if len(f1s) > 1 else 0.0,
            "shd_mean": round(st.mean(shds), 2),
            "prec_mean": round(st.mean(precs), 4),
            "rec_mean": round(st.mean(recs_v), 4),
            "rev_mean": round(st.mean(revs), 2),
            "f1_per_seed": [round(v, 4) for v in f1s],
        }
        summary.append(entry)

    summary.sort(key=lambda e: (e["f1_mean"], -e["shd_mean"], -e["f1_std"]), reverse=True)
    for rank, e in enumerate(summary[:15], 1):
        print(
            f"  #{rank:2d} {e['key']:<36} F1={e['f1_mean']:.4f}+/-{e['f1_std']:.4f} "
            f"P={e['prec_mean']:.4f} R={e['rec_mean']:.4f} SHD={e['shd_mean']:5.2f} "
            f"rev={e['rev_mean']:4.2f} seeds={e['f1_per_seed']}",
            flush=True,
        )

    best = summary[0]
    base_entry = next((e for e in summary if e["key"] == "C1_R7_base__k0.5_t2.5_or0"), None)
    print(f"\nCurrent tuned.json 3-seed baseline: {base_entry}", flush=True)
    print(f"Round 8 3-seed winner:              {best}", flush=True)

    report = {
        "data_seed": DATA_SEED,
        "algo_seeds": ALGO_SEEDS,
        "summary_ranked": summary,
        "runs": all_runs,
    }
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    print(f"Wrote {OUT_JSON}", flush=True)

    # Update configs/tuned.json if 3-seed mean strictly beats current tuned.json baseline
    if base_entry is None or (best["f1_mean"], -best["shd_mean"]) > (base_entry["f1_mean"], -base_entry["shd_mean"]):
        win_cfg = dict(combo_meta[best["key"]])
        win_cfg.pop("seed", None)
        save_keys = [
            "lam_g", "gamma", "screen_fc2_l2", "screen_proximal",
            "screen_cosine_lr", "screen_skip", "screen_hidden", "hidden", "use_skip",
            "screen_steps", "screen_lr", "n_components", "lam_s", "lam_c",
            "hsic_ref", "n_samples", "batch_size", "steps", "warmup_steps",
            "cosine_lr", "cpd_cosine_only", "lr_cpd", "lr_struct", "kappa", "init_prob",
            "adaptive_threshold", "calib_steps", "lr_calib", "order_loss",
            "order_loss_weight", "node_level_rloo", "local_order_rloo",
            "symmetric_beta", "per_node_hsic_bw", "unbiased_hsic",
            "val_split", "cpd_weight_decay", "cpd_group_l1", "cpd_fc2_l2",
            "beta_clamp", "pl_tau_end", "pl_tau_delay", "active_order_thr",
            "forward_only_threshold", "sparse_on_expectation",
            "calib_prune_tstat", "calib_prune_folds", "calib_prune_steps",
            "calib_orient", "calib_orient_margin",
        ]
        tuned_out = {k: win_cfg[k] for k in save_keys if k in win_cfg}
        with open(TUNED_JSON, "w", encoding="utf-8") as f:
            json.dump(tuned_out, f, ensure_ascii=False, indent=2)
        print(f"\nUPDATED {TUNED_JSON} with 3-seed winner {best['key']} "
              f"(3-seed mean F1={best['f1_mean']:.4f} +/- {best['f1_std']:.4f}):", flush=True)
        print(json.dumps(tuned_out, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
