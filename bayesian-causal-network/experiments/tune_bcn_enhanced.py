"""Fast, focused diagnostic + hyperparameter sweep for BCN on ECOLI70 seed=2.

Strictly uses the independent tuning set (ECOLI70 seed=2) to avoid any leakage
from the formal evaluation sets (LightTunnel, ECOLI70 seed=1, CauScale-NL 1..5).
Saves full before-vs-after and sensitivity records to
results/tuning/ecoli70_seed2_diagnostics.json and writes the winning config
to configs/tuned.json.
"""

from __future__ import annotations

import json
import os
import sys
import time
from dataclasses import asdict

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from paths import PROJECT_ROOT

ROOT = PROJECT_ROOT
from bcn.screening import screen
from bcn.train import BCNConfig, extract_graph, train
from datasets import evaluate
from datasets.ecoli70 import load_ecoli70
from utils.metrics import error_breakdown

TUNE_SEED = 2
OUT_DIR = os.path.join(ROOT, "results", "tuning")
OUT_JSON = os.path.join(OUT_DIR, "ecoli70_seed2_diagnostics.json")
TUNED_JSON = os.path.join(ROOT, "configs", "tuned.json")


def eval_full(graph: np.ndarray, truth: np.ndarray) -> dict:
    m = evaluate(graph, truth)
    b = error_breakdown(graph, truth)
    return {**m, **b}


def run_cfg(label: str, x: np.ndarray, truth: np.ndarray, cfg: BCNConfig,
            c_mask: np.ndarray | None = None):
    t0 = time.time()
    model = train(x, cfg, c_mask=c_mask)
    dt = time.time() - t0
    res = eval_full(model.graph, truth)
    res["runtime"] = round(dt, 2)
    res["label"] = label
    res["cfg"] = asdict(cfg)
    print(
        f"{label:<28} F1={res['f1']:.4f} P={res['prec']:.4f} R={res['rec']:.4f} "
        f"SHD={res['shd']:3.0f} skel={res['shd_skel']:3.0f} dir={res['dir_err']:2.0f} "
        f"(miss={res['missing']:2d} ext={res['extra']:2d} rev={res['reversed']:2d}) "
        f"edges={int(res['n_edges_est']):3d}/70 {dt:5.1f}s",
        flush=True,
    )
    return res, model


def main() -> None:
    os.makedirs(OUT_DIR, exist_ok=True)
    x, w_dag, w_mec, _ = load_ecoli70(seed=TUNE_SEED)
    n_true = int(w_dag.sum())
    n_pairs = x.shape[1] * (x.shape[1] - 1)
    print(f"Tuning set: ECOLI70 seed={TUNE_SEED}, X={x.shape}, true DAG edges={n_true}", flush=True)

    report = {"dataset": "ecoli70_seed2", "screening": [], "upgrades": [], "sweeps": {}, "kappa_sweep": []}

    # --- Stage 1: Tight, high-recall screening sweep ---
    print("\n=== Stage 1: Screening comparison (ECOLI70 seed=2) ===", flush=True)
    best_scr = None
    best_c_mask = None
    for fc2_l2, steps, lam_g, gamma in [
        (0.0, 200, 0.01, 0.10),   # original default baseline
        (0.05, 200, 0.01, 0.05),
        (0.05, 200, 0.01, 0.08),
        (0.05, 300, 0.01, 0.05),
        (0.05, 300, 0.01, 0.08),
        (0.05, 300, 0.008, 0.06),
        (0.05, 300, 0.008, 0.08),
        (0.05, 300, 0.012, 0.05),
        (0.10, 300, 0.01, 0.05),
        (0.10, 300, 0.01, 0.08),
    ]:
        t0 = time.time()
        c, _ = screen(x, lam_g=lam_g, gamma=gamma, hidden=16, steps=steps,
                      lr=0.01, seed=TUNE_SEED, fc2_l2=fc2_l2)
        dt = time.time() - t0
        keep = sum(1 for i, j in np.argwhere(w_dag > 0) if c[i, j] > 0)
        nc = int(c.sum())
        n_undir = nc // 2
        skel_prec = keep / max(n_undir, 1)
        skel_rec = keep / n_true
        # F2 score of the candidate mask emphasizes high recall while penalizing bloat
        f2 = 5 * skel_prec * skel_rec / max(4 * skel_prec + skel_rec, 1e-9)
        rec = {
            "fc2_l2": fc2_l2, "screen_steps": steps, "lam_g": lam_g, "gamma": gamma,
            "n_cand": nc, "kept": keep, "n_true": n_true,
            "keep_rate": round(skel_rec, 4),
            "cand_prec": round(skel_prec, 4),
            "f2": round(f2, 4),
            "shrink": round(n_pairs / max(nc, 1), 2),
            "runtime": round(dt, 2),
        }
        report["screening"].append(rec)
        print(
            f"  fc2={fc2_l2:<4} st={steps} lam_g={lam_g:<5} gam={gamma:<4} "
            f"C={nc:3d} keep={keep:2d}/{n_true} ({100*skel_rec:5.1f}%) "
            f"cP={skel_prec:.3f} F2={f2:.4f} shrink={rec['shrink']:5.2f}x {dt:4.1f}s",
            flush=True,
        )
        if best_scr is None or f2 > best_scr[0]:
            best_scr = (f2, rec)
            best_c_mask = c

    scr_win = best_scr[1]
    print(
        f"\nSelected screening: fc2_l2={scr_win['fc2_l2']}, steps={scr_win['screen_steps']}, "
        f"lam_g={scr_win['lam_g']}, gamma={scr_win['gamma']} "
        f"-> C={scr_win['n_cand']}, keep={scr_win['kept']}/{n_true}, F2={scr_win['f2']}",
        flush=True,
    )

    c_orig, _ = screen(x, lam_g=0.01, gamma=0.10, hidden=16, steps=200, lr=0.01, seed=TUNE_SEED)

    # --- Stage 2: Clean Before-vs-After Upgrades on tight mask ---
    print("\n=== Stage 2: Incremental Methodological Upgrades (steps=450, R=8) ===", flush=True)
    scr_kw = dict(
        seed=TUNE_SEED,
        lam_g=scr_win["lam_g"],
        gamma=scr_win["gamma"],
        screen_steps=scr_win["screen_steps"],
        screen_fc2_l2=scr_win["fc2_l2"],
    )

    r0, _ = run_cfg(
        "M0_original_C230", x, w_mec,
        BCNConfig(seed=TUNE_SEED, steps=450, n_samples=8, lam_g=0.01, gamma=0.10,
                  init_prob=0.1, lam_s=0.01, lam_c=0.1, adaptive_threshold=True),
        c_mask=c_orig,
    )
    report["upgrades"].append(r0)

    r1, _ = run_cfg(
        "M1_original_on_newC", x, w_mec,
        BCNConfig(**scr_kw, steps=450, n_samples=8,
                  init_prob=0.1, lam_s=0.01, lam_c=0.1, adaptive_threshold=True),
        c_mask=best_c_mask,
    )
    report["upgrades"].append(r1)

    r2, _ = run_cfg(
        "M2_+nodeRLOO_warm100", x, w_mec,
        BCNConfig(**scr_kw, steps=450, warmup_steps=100, n_samples=8,
                  init_prob=0.5, lam_s=0.03, lam_c=0.0,
                  node_level_rloo=True, per_node_hsic_bw=True, unbiased_hsic=True,
                  adaptive_threshold=False, kappa=0.5, forward_only_threshold=True),
        c_mask=best_c_mask,
    )
    report["upgrades"].append(r2)

    r3, _ = run_cfg(
        "M3_+unbiasedHSIC_0.05", x, w_mec,
        BCNConfig(**scr_kw, steps=450, warmup_steps=100, n_samples=8,
                  init_prob=0.5, lam_s=0.03, lam_c=0.05, hsic_ref=0.01,
                  node_level_rloo=True, per_node_hsic_bw=True, unbiased_hsic=True,
                  adaptive_threshold=False, kappa=0.5, forward_only_threshold=True),
        c_mask=best_c_mask,
    )
    report["upgrades"].append(r3)

    r4, _ = run_cfg(
        "M4_+actOrd0.25_wd1e-3", x, w_mec,
        BCNConfig(**scr_kw, steps=450, warmup_steps=100, n_samples=8,
                  init_prob=0.5, lam_s=0.03, lam_c=0.05, hsic_ref=0.01,
                  node_level_rloo=True, per_node_hsic_bw=True, unbiased_hsic=True,
                  cpd_weight_decay=1e-3, active_order_thr=0.25, order_loss_weight=2.0,
                  adaptive_threshold=False, kappa=0.5, forward_only_threshold=True),
        c_mask=best_c_mask,
    )
    report["upgrades"].append(r4)

    r5, _ = run_cfg(
        "M5_+val_split0.2", x, w_mec,
        BCNConfig(**scr_kw, steps=450, warmup_steps=100, n_samples=8,
                  init_prob=0.5, lam_s=0.03, lam_c=0.05, hsic_ref=0.01,
                  node_level_rloo=True, per_node_hsic_bw=True, unbiased_hsic=True,
                  cpd_weight_decay=1e-3, active_order_thr=0.25, order_loss_weight=2.0,
                  val_split=0.2,
                  adaptive_threshold=False, kappa=0.5, forward_only_threshold=True),
        c_mask=best_c_mask,
    )
    report["upgrades"].append(r5)

    # Pick winning architecture among M2..M5
    arch_best = max(report["upgrades"][2:], key=lambda r: (r["f1"], -r["shd"]))
    arch_cfg = arch_best["cfg"]
    print(f"\nWinning upgrade architecture: {arch_best['label']} "
          f"(F1={arch_best['f1']:.4f}, SHD={arch_best['shd']:.0f}, dir={arch_best['dir_err']:.0f})", flush=True)

    # --- Stage 3A: Sparsity lam_s sweep (proper scale) ---
    print("\n=== Stage 3A: Sparsity lam_s sweep ===", flush=True)
    lam_s_rows = []
    for lam_s in (0.005, 0.015, 0.03, 0.05, 0.08):
        kw = dict(arch_cfg)
        kw["lam_s"] = lam_s
        row, _ = run_cfg(f"lam_s={lam_s}", x, w_mec, BCNConfig(**kw), c_mask=best_c_mask)
        lam_s_rows.append(row)
    report["sweeps"]["lam_s"] = lam_s_rows
    best_lam_s = max(lam_s_rows, key=lambda r: (r["f1"], -r["shd"]))["cfg"]["lam_s"]

    # --- Stage 3B: Local HSIC lam_c sweep ---
    print(f"\n=== Stage 3B: Local HSIC lam_c sweep (at lam_s={best_lam_s}) ===", flush=True)
    lam_c_rows = []
    for lam_c in (0.0, 0.02, 0.05, 0.10, 0.20):
        kw = dict(arch_cfg)
        kw["lam_s"] = best_lam_s
        kw["lam_c"] = lam_c
        row, _ = run_cfg(f"lam_c={lam_c}", x, w_mec, BCNConfig(**kw), c_mask=best_c_mask)
        lam_c_rows.append(row)
    report["sweeps"]["lam_c"] = lam_c_rows
    best_lam_c = max(lam_c_rows, key=lambda r: (r["f1"], -r["shd"]))["cfg"]["lam_c"]

    # --- Stage 3C: Steps, R, lr_struct, hidden ---
    print(f"\n=== Stage 3C: Optimization schedule sweep (lam_s={best_lam_s}, lam_c={best_lam_c}) ===", flush=True)
    sched_rows = []
    best_model = None
    best_overall = None
    for steps, warmup, n_samples, lr_struct, ow in [
        (450, 100, 8, 0.05, 2.0),
        (600, 120, 8, 0.05, 2.0),
        (600, 120, 12, 0.05, 2.0),
        (600, 120, 8, 0.08, 3.0),
        (800, 150, 8, 0.05, 2.0),
    ]:
        kw = dict(arch_cfg)
        kw.update(lam_s=best_lam_s, lam_c=best_lam_c, steps=steps,
                  warmup_steps=warmup, n_samples=n_samples,
                  lr_struct=lr_struct, order_loss_weight=ow)
        row, model = run_cfg(f"st={steps}_w={warmup}_R={n_samples}_lr={lr_struct}_ow={ow}",
                             x, w_mec, BCNConfig(**kw), c_mask=best_c_mask)
        sched_rows.append(row)
        if best_overall is None or (row["f1"], -row["shd"]) > (best_overall["f1"], -best_overall["shd"]):
            best_overall = row
            best_model = model
    report["sweeps"]["schedule"] = sched_rows

    # --- Stage 3D: Kappa threshold sensitivity on best model ---
    print("\n=== Stage 3D: Threshold kappa sensitivity on best model ===", flush=True)
    rho_t = torch.as_tensor(best_model.rho, dtype=torch.float64)
    beta_t = torch.as_tensor(best_model.beta, dtype=torch.float64)
    best_kappa = 0.5
    best_adaptive = False
    best_k_score = (-1.0, -9999.0)
    for kappa in (0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8):
        g = extract_graph(rho_t, beta_t, best_c_mask, best_model.edges, kappa, 0, False)
        r = eval_full(g, w_mec)
        r["kappa"] = kappa
        r["adaptive"] = False
        report["kappa_sweep"].append(r)
        print(f"  kappa={kappa:<4} F1={r['f1']:.4f} P={r['prec']:.4f} R={r['rec']:.4f} "
              f"SHD={r['shd']:3.0f} dir={r['dir_err']:2.0f} edges={int(r['n_edges_est'])}", flush=True)
        if (r["f1"], -r["shd"]) > best_k_score:
            best_k_score = (r["f1"], -r["shd"])
            best_kappa = kappa
            best_adaptive = False
    g_ad = extract_graph(rho_t, beta_t, best_c_mask, best_model.edges, 0.5, 0, True, forward_only=True)
    r_ad = eval_full(g_ad, w_mec)
    r_ad["kappa"] = "adaptive_fwd"
    r_ad["adaptive"] = True
    report["kappa_sweep"].append(r_ad)
    print(f"  adaptive_fwd F1={r_ad['f1']:.4f} P={r_ad['prec']:.4f} R={r_ad['rec']:.4f} "
          f"SHD={r_ad['shd']:3.0f} dir={r_ad['dir_err']:2.0f} edges={int(r_ad['n_edges_est'])}", flush=True)
    if (r_ad["f1"], -r_ad["shd"]) > best_k_score:
        best_k_score = (r_ad["f1"], -r_ad["shd"])
        best_kappa = 0.5
        best_adaptive = True

    final_cfg = dict(best_overall["cfg"])
    final_cfg["kappa"] = best_kappa
    final_cfg["adaptive_threshold"] = best_adaptive
    save_keys = [
        "lam_g", "gamma", "screen_fc2_l2", "hidden", "screen_steps", "screen_lr",
        "n_components", "lam_s", "lam_c", "hsic_ref", "n_samples", "batch_size",
        "steps", "warmup_steps", "lr_cpd", "lr_struct", "kappa", "init_prob",
        "adaptive_threshold", "calib_steps", "lr_calib", "order_loss",
        "order_loss_weight", "node_level_rloo", "per_node_hsic_bw",
        "unbiased_hsic", "val_split", "cpd_weight_decay", "active_order_thr",
        "forward_only_threshold",
    ]
    tuned_out = {k: final_cfg[k] for k in save_keys if k in final_cfg}
    report["selected_tuned"] = tuned_out
    report["selected_tune_metrics"] = {
        "f1": best_k_score[0],
        "shd": -best_k_score[1],
    }

    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    with open(TUNED_JSON, "w", encoding="utf-8") as f:
        json.dump(tuned_out, f, ensure_ascii=False, indent=2)

    print(f"\nSaved diagnostics to {OUT_JSON}", flush=True)
    print(f"Saved tuned config to {TUNED_JSON}:", flush=True)
    print(json.dumps(tuned_out, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
