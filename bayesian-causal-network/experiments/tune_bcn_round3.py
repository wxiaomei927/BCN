"""Round 3 BCN optimization on independent tuning set (ECOLI70 seed=2).

Tests three principled improvements on top of Round 2's 0.7826 winner:
  1. Proximal Group Lasso with cosine LR decay in screening (Eq.2 exact solver).
  2. Symmetric edge-existence parameter beta_{u,v} shared across (u->v, v->u)
     with exact per-node Rao-Blackwellized RLOO gradient (100% sample usage).
  3. Cosine LR annealing + mild MLP L2 weight decay to prevent late-stage
     overfitting on false edges.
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
OUT_JSON = os.path.join(OUT_DIR, "ecoli70_seed2_round3.json")
TUNED_JSON = os.path.join(ROOT, "configs", "tuned.json")


def eval_full(graph: np.ndarray, truth: np.ndarray) -> dict:
    m = evaluate(graph, truth)
    b = error_breakdown(graph, truth)
    return {**m, **b}


def run_cfg(label: str, x: np.ndarray, truth: np.ndarray, cfg: BCNConfig,
            c_mask: np.ndarray):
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
    print(f"Round 3 tuning set: ECOLI70 seed={TUNE_SEED}, X={x.shape}, true DAG edges={n_true}", flush=True)

    report = {"dataset": "ecoli70_seed2", "screening": [], "runs": [], "kappa_sweep": []}

    # --- Stage 1: Proximal vs non-proximal screening ---
    print("\n=== Stage 1: Proximal Group Lasso screening sweep ===", flush=True)
    candidates = [
        (False, 0.05, 200, 0.01, 0.08),  # Round 2 winner
        (True,  0.05, 250, 0.01, 0.02),
        (True,  0.05, 250, 0.01, 0.05),
        (True,  0.05, 250, 0.02, 0.01),
        (True,  0.05, 250, 0.02, 0.03),
        (True,  0.05, 250, 0.02, 0.05),
        (True,  0.05, 250, 0.03, 0.01),
        (True,  0.05, 250, 0.03, 0.03),
        (True,  0.05, 250, 0.04, 0.01),
        (True,  0.05, 250, 0.04, 0.02),
        (True,  0.05, 250, 0.05, 0.01),
    ]
    best_scr = None
    best_c_mask = None
    for prox, fc2_l2, steps, lam_g, gamma in candidates:
        t0 = time.time()
        c, _ = screen(x, lam_g=lam_g, gamma=gamma, hidden=16, steps=steps,
                      lr=0.01, seed=TUNE_SEED, fc2_l2=fc2_l2, proximal=prox)
        dt = time.time() - t0
        keep = sum(1 for i, j in np.argwhere(w_dag > 0) if c[i, j] > 0)
        nc = int(c.sum())
        n_undir = nc // 2
        skel_prec = keep / max(n_undir, 1)
        skel_rec = keep / n_true
        f2 = 5 * skel_prec * skel_rec / max(4 * skel_prec + skel_rec, 1e-9)
        rec = {
            "screen_proximal": prox, "screen_fc2_l2": fc2_l2, "screen_steps": steps,
            "lam_g": lam_g, "gamma": gamma, "n_cand": nc, "kept": keep,
            "keep_rate": round(skel_rec, 4), "cand_prec": round(skel_prec, 4),
            "f2": round(f2, 4), "shrink": round(n_pairs / max(nc, 1), 2),
            "runtime": round(dt, 2),
        }
        report["screening"].append(rec)
        print(
            f"  prox={str(prox):<5} lam_g={lam_g:<5} gam={gamma:<4} "
            f"C={nc:3d} keep={keep:2d}/{n_true} ({100*skel_rec:5.1f}%) "
            f"cP={skel_prec:.3f} F2={f2:.4f} shrink={rec['shrink']:5.2f}x {dt:4.1f}s",
            flush=True,
        )
        # Require at least 88% true edge recall to keep F1 ceiling high
        if skel_rec >= 0.88 and (best_scr is None or f2 > best_scr[0]):
            best_scr = (f2, rec)
            best_c_mask = c

    scr_win = best_scr[1]
    print(
        f"\nSelected screening: prox={scr_win['screen_proximal']}, lam_g={scr_win['lam_g']}, "
        f"gamma={scr_win['gamma']}, steps={scr_win['screen_steps']} "
        f"-> C={scr_win['n_cand']}, keep={scr_win['kept']}/{n_true} ({100*scr_win['keep_rate']:.1f}%), "
        f"cP={scr_win['cand_prec']:.3f}, F2={scr_win['f2']:.4f}",
        flush=True,
    )

    base_kw = dict(
        seed=TUNE_SEED,
        lam_g=scr_win["lam_g"],
        gamma=scr_win["gamma"],
        screen_fc2_l2=scr_win["screen_fc2_l2"],
        screen_steps=scr_win["screen_steps"],
        screen_proximal=scr_win["screen_proximal"],
        steps=600, warmup_steps=120, n_samples=8,
        init_prob=0.5, lam_s=0.03, lam_c=0.05, hsic_ref=0.01,
        lr_cpd=0.01, lr_struct=0.05, order_loss="dense", order_loss_weight=2.0,
        node_level_rloo=True, per_node_hsic_bw=True, unbiased_hsic=True,
        adaptive_threshold=False, kappa=0.5, forward_only_threshold=True,
    )

    print("\n=== Stage 2: Symmetric Beta + Cosine LR + Weight Decay + Lam_s ===", flush=True)
    experiments = [
        ("R2_on_best_C",      {}),
        ("R3_sym_beta",       {"symmetric_beta": True}),
        ("R3_sym_cos",        {"symmetric_beta": True, "cosine_lr": True}),
        ("R3_sym_cos_wd3e4",  {"symmetric_beta": True, "cosine_lr": True, "cpd_weight_decay": 3e-4}),
        ("R3_sym_cos_wd1e3",  {"symmetric_beta": True, "cosine_lr": True, "cpd_weight_decay": 1e-3}),
        ("R3_sym_cos_ls04",   {"symmetric_beta": True, "cosine_lr": True, "cpd_weight_decay": 3e-4, "lam_s": 0.04}),
        ("R3_sym_cos_ls05",   {"symmetric_beta": True, "cosine_lr": True, "cpd_weight_decay": 3e-4, "lam_s": 0.05}),
        ("R3_sym_cos_ls06",   {"symmetric_beta": True, "cosine_lr": True, "cpd_weight_decay": 3e-4, "lam_s": 0.06}),
        ("R3_sym_cos_exp04",  {"symmetric_beta": True, "cosine_lr": True, "cpd_weight_decay": 3e-4, "lam_s": 0.04, "sparse_on_expectation": True}),
        ("R3_sym_cos_h32",    {"symmetric_beta": True, "cosine_lr": True, "cpd_weight_decay": 3e-4, "lam_s": 0.04, "hidden": 32}),
    ]

    best_row = None
    best_model = None
    for label, delta in experiments:
        kw = dict(base_kw)
        kw.update(delta)
        row, model = run_cfg(label, x, w_mec, BCNConfig(**kw), c_mask=best_c_mask)
        report["runs"].append(row)
        if best_row is None or (row["f1"], -row["shd"]) > (best_row["f1"], -best_row["shd"]):
            best_row = row
            best_model = model

    print(f"\nBest Round 3 model: {best_row['label']} (F1={best_row['f1']:.4f}, SHD={best_row['shd']:.0f})", flush=True)

    print("\n=== Stage 3: Kappa threshold check on best Round 3 model ===", flush=True)
    rho_t = torch.as_tensor(best_model.rho, dtype=torch.float64)
    beta_t = torch.as_tensor(best_model.beta, dtype=torch.float64)
    best_kappa = 0.5
    best_adaptive = False
    best_k_score = (-1.0, -9999.0)
    for kappa in (0.3, 0.4, 0.5, 0.6, 0.7, 0.8):
        g = extract_graph(rho_t, beta_t, best_c_mask, best_model.edges, kappa, 0, False)
        r = eval_full(g, w_mec)
        r["kappa"] = kappa
        report["kappa_sweep"].append(r)
        print(f"  kappa={kappa:<4} F1={r['f1']:.4f} P={r['prec']:.4f} R={r['rec']:.4f} "
              f"SHD={r['shd']:3.0f} dir={r['dir_err']:2.0f} edges={int(r['n_edges_est'])}", flush=True)
        if (r["f1"], -r["shd"]) > best_k_score:
            best_k_score = (r["f1"], -r["shd"])
            best_kappa = kappa
            best_adaptive = False

    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    # Update configs/tuned.json if improved over Round 2 (0.7826)
    prev_f1 = 0.7826
    if best_k_score[0] >= prev_f1:
        final_cfg = dict(best_row["cfg"])
        final_cfg["kappa"] = best_kappa
        final_cfg["adaptive_threshold"] = best_adaptive
        save_keys = [
            "lam_g", "gamma", "screen_fc2_l2", "screen_proximal", "hidden",
            "screen_steps", "screen_lr", "n_components", "lam_s", "lam_c",
            "hsic_ref", "n_samples", "batch_size", "steps", "warmup_steps",
            "cosine_lr", "lr_cpd", "lr_struct", "kappa", "init_prob",
            "adaptive_threshold", "calib_steps", "lr_calib", "order_loss",
            "order_loss_weight", "node_level_rloo", "symmetric_beta",
            "per_node_hsic_bw", "unbiased_hsic", "val_split", "cpd_weight_decay",
            "active_order_thr", "forward_only_threshold", "sparse_on_expectation",
        ]
        tuned_out = {k: final_cfg[k] for k in save_keys if k in final_cfg}
        with open(TUNED_JSON, "w", encoding="utf-8") as f:
            json.dump(tuned_out, f, ensure_ascii=False, indent=2)
        print(f"\nUPDATED {TUNED_JSON} (F1={best_k_score[0]:.4f} >= {prev_f1}):", flush=True)
        print(json.dumps(tuned_out, ensure_ascii=False, indent=2), flush=True)
    else:
        print(f"\nKept Round 2 configs/tuned.json (Round 3 best {best_k_score[0]:.4f} < {prev_f1})", flush=True)


if __name__ == "__main__":
    main()
