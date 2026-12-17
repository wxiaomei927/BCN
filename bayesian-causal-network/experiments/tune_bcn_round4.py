"""Round 4 BCN optimization on independent tuning set (ECOLI70 seed=2).

Tests clean, additive upgrades on top of Round 2's 0.7826 winner
(keeping symmetric_beta=False, since Round 3 showed symmetric_beta cost -5.0% F1):
  1. Cosine LR annealing without symmetric_beta.
  2. Higher Neural ANM hidden width (hidden=32) + optional linear skip connection
     inside BatchedMaskedMLP (Eq.8).
  3. Exact closed-neighborhood Rao-Blackwellized Plackett-Luce ordering gradient
     (local_order_rloo=True, exact zero bias proved to 2.2e-16).
  4. Active-edge dense ordering (active_order_thr=0.15) to avoid HSIC dilution
     from dead candidate edges.
  5. Stronger unbiased HSIC weight (lam_c=0.15), sparsity (lam_s=0.04), mild
     weight decay, and tighter cosLR+skip screening mask (C=206, keep=63/70).
  6. Extended cosine schedule (steps=800) on the winning Round 4 setup + full
     kappa sweep + error anatomy (screening miss vs Stage 2 miss, extra types).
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
from utils.metrics import error_breakdown, to_skeleton

TUNE_SEED = 2
OUT_DIR = os.path.join(ROOT, "results", "tuning")
OUT_JSON = os.path.join(OUT_DIR, "ecoli70_seed2_round4.json")
TUNED_JSON = os.path.join(ROOT, "configs", "tuned.json")


def eval_full(graph: np.ndarray, truth: np.ndarray) -> dict:
    m = evaluate(graph, truth)
    b = error_breakdown(graph, truth)
    return {**m, **b}


def analyze_errors(est: np.ndarray, w_dag: np.ndarray, w_mec: np.ndarray,
                   c_mask: np.ndarray, model) -> dict:
    """Break down missing, extra, and reversed errors to guide diagnosis."""
    d = w_dag.shape[0]
    se = to_skeleton(est)
    st = to_skeleton(w_dag)

    # Transitive closure (reachability) for detecting ancestor-descendant shortcuts
    reach = (w_dag > 0).astype(int).copy()
    for k in range(d):
        reach = ((reach + reach @ reach) > 0).astype(int)

    # Moral / spouse pairs: share a common child in w_dag
    moral = ((w_dag @ w_dag.T) > 0).astype(int)
    np.fill_diagonal(moral, 0)

    miss_in_screen = 0
    miss_in_stage2 = 0
    ext_shortcut = 0
    ext_spouse = 0
    ext_other = 0

    for i in range(d):
        for j in range(i + 1, d):
            if st[i, j] and not se[i, j]:
                if c_mask[i, j] == 0:
                    miss_in_screen += 1
                else:
                    miss_in_stage2 += 1
            elif se[i, j] and not st[i, j]:
                if reach[i, j] or reach[j, i]:
                    ext_shortcut += 1
                elif moral[i, j]:
                    ext_spouse += 1
                else:
                    ext_other += 1

    # Forward probability distribution on true vs false candidate edges
    rho_np = model.rho
    order = np.lexsort((np.arange(d), -rho_np))
    pos = np.empty(d, dtype=np.int64)
    pos[order] = np.arange(d)
    p = 1.0 / (1.0 + np.exp(-np.clip(model.beta, -40, 40)))
    p_true_fwd, p_false_fwd = [], []
    for k, (i, j) in enumerate(model.edges):
        if pos[i] < pos[j]:
            if st[i, j]:
                p_true_fwd.append(float(p[k]))
            else:
                p_false_fwd.append(float(p[k]))

    info = {
        "miss_in_screen": miss_in_screen,
        "miss_in_stage2": miss_in_stage2,
        "ext_shortcut": ext_shortcut,
        "ext_spouse": ext_spouse,
        "ext_other": ext_other,
        "p_true_fwd_median": round(float(np.median(p_true_fwd)), 4) if p_true_fwd else 0.0,
        "p_false_fwd_median": round(float(np.median(p_false_fwd)), 4) if p_false_fwd else 0.0,
        "p_true_above_05": sum(v > 0.5 for v in p_true_fwd),
        "p_false_above_05": sum(v > 0.5 for v in p_false_fwd),
    }
    return info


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
        f"{label:<30} F1={res['f1']:.4f} P={res['prec']:.4f} R={res['rec']:.4f} "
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
    print(f"Round 4 tuning set: ECOLI70 seed={TUNE_SEED}, X={x.shape}, true DAG edges={n_true}", flush=True)

    # Precompute the two high-recall screening masks (both keep 63/70 = 90.0%)
    t0 = time.time()
    c_base, _ = screen(x, lam_g=0.01, gamma=0.08, hidden=16, steps=200,
                       lr=0.01, seed=TUNE_SEED, fc2_l2=0.05)
    keep_base = sum(1 for i, j in np.argwhere(w_dag > 0) if c_base[i, j] > 0)
    print(f"Mask A (R2 base):    C={int(c_base.sum()):3d}, keep={keep_base}/{n_true} ({100*keep_base/n_true:.1f}%), {time.time()-t0:.1f}s", flush=True)

    t0 = time.time()
    c_tight, _ = screen(x, lam_g=0.015, gamma=0.06, hidden=32, steps=300,
                        lr=0.01, seed=TUNE_SEED, fc2_l2=0.05,
                        cosine_lr=True, use_skip=True)
    keep_tight = sum(1 for i, j in np.argwhere(w_dag > 0) if c_tight[i, j] > 0)
    print(f"Mask B (cosLR+skip): C={int(c_tight.sum()):3d}, keep={keep_tight}/{n_true} ({100*keep_tight/n_true:.1f}%), {time.time()-t0:.1f}s", flush=True)

    report = {
        "dataset": "ecoli70_seed2",
        "masks": {
            "A_base": {"n_cand": int(c_base.sum()), "kept": keep_base},
            "B_cosLR_skip": {"n_cand": int(c_tight.sum()), "kept": keep_tight},
        },
        "runs": [],
        "kappa_sweep": [],
        "error_anatomy": {},
    }

    base_kw = dict(
        seed=TUNE_SEED,
        lam_g=0.01, gamma=0.08, screen_fc2_l2=0.05, screen_steps=200,
        screen_proximal=False, screen_cosine_lr=False, screen_skip=False,
        screen_hidden=16,
        hidden=16, use_skip=False,
        steps=600, warmup_steps=120, n_samples=8, batch_size=256,
        init_prob=0.5, lam_s=0.03, lam_c=0.05, hsic_ref=0.01,
        lr_cpd=0.01, lr_struct=0.05, order_loss="dense", order_loss_weight=2.0,
        node_level_rloo=True, local_order_rloo=False, symmetric_beta=False,
        per_node_hsic_bw=True, unbiased_hsic=True,
        cosine_lr=False, cpd_weight_decay=0.0, active_order_thr=0.0,
        adaptive_threshold=False, kappa=0.5, forward_only_threshold=True,
        sparse_on_expectation=False,
    )

    print("\n=== Stage 1: Additive upgrades on asymmetric beta (Mask A & Mask B) ===", flush=True)
    experiments = [
        ("R4_1_cos",                  c_base,  {"cosine_lr": True}),
        ("R4_2_cos_h32",              c_base,  {"cosine_lr": True, "hidden": 32}),
        ("R4_3_cos_h32_skip",         c_base,  {"cosine_lr": True, "hidden": 32, "use_skip": True}),
        ("R4_4_locOrd",               c_base,  {"cosine_lr": True, "hidden": 32, "use_skip": True, "local_order_rloo": True}),
        ("R4_5_locOrd_act15",         c_base,  {"cosine_lr": True, "hidden": 32, "use_skip": True, "local_order_rloo": True, "active_order_thr": 0.15}),
        ("R4_6_locOrd_lc15",          c_base,  {"cosine_lr": True, "hidden": 32, "use_skip": True, "local_order_rloo": True, "lam_c": 0.15}),
        ("R4_7_locOrd_ls04",          c_base,  {"cosine_lr": True, "hidden": 32, "use_skip": True, "local_order_rloo": True, "lam_s": 0.04}),
        ("R4_8_locOrd_ls04_lc15_wd",  c_base,  {"cosine_lr": True, "hidden": 32, "use_skip": True, "local_order_rloo": True, "lam_s": 0.04, "lam_c": 0.15, "cpd_weight_decay": 1e-3}),
        ("R4_9_locOrd_maskB",         c_tight, {"cosine_lr": True, "hidden": 32, "use_skip": True, "local_order_rloo": True,
                                                "lam_g": 0.015, "gamma": 0.06, "screen_steps": 300,
                                                "screen_hidden": 32, "screen_cosine_lr": True, "screen_skip": True}),
    ]

    best_row = None
    best_model = None
    best_mask = c_base
    for label, mask, delta in experiments:
        kw = dict(base_kw)
        kw.update(delta)
        row, model = run_cfg(label, x, w_mec, BCNConfig(**kw), c_mask=mask)
        report["runs"].append(row)
        if best_row is None or (row["f1"], -row["shd"]) > (best_row["f1"], -best_row["shd"]):
            best_row = row
            best_model = model
            best_mask = mask

    print(f"\nStage 1 winner: {best_row['label']} (F1={best_row['f1']:.4f}, SHD={best_row['shd']:.0f})", flush=True)

    print("\n=== Stage 2: Extended cosine schedule (steps=800, warmup=160) on Stage 1 winner ===", flush=True)
    kw_800 = dict(best_row["cfg"])
    kw_800["steps"] = 800
    kw_800["warmup_steps"] = 160
    row_800, model_800 = run_cfg(f"{best_row['label']}_st800", x, w_mec, BCNConfig(**kw_800), c_mask=best_mask)
    report["runs"].append(row_800)
    if (row_800["f1"], -row_800["shd"]) > (best_row["f1"], -best_row["shd"]):
        best_row = row_800
        best_model = model_800

    print(f"\nOverall Round 4 winner: {best_row['label']} (F1={best_row['f1']:.4f}, SHD={best_row['shd']:.0f})", flush=True)

    # Error anatomy on overall winner
    anatomy = analyze_errors(best_model.graph, w_dag, w_mec, best_mask, best_model)
    report["error_anatomy"] = anatomy
    print("Error anatomy of Round 4 winner:", json.dumps(anatomy, indent=2), flush=True)

    print("\n=== Stage 3: Kappa threshold check on Round 4 winner ===", flush=True)
    rho_t = torch.as_tensor(best_model.rho, dtype=torch.float64)
    beta_t = torch.as_tensor(best_model.beta, dtype=torch.float64)
    best_kappa = 0.5
    best_adaptive = False
    best_k_score = (-1.0, -9999.0)
    for kappa in (0.3, 0.4, 0.5, 0.6, 0.7, 0.8):
        g = extract_graph(rho_t, beta_t, best_mask, best_model.edges, kappa, 0, False)
        r = eval_full(g, w_mec)
        r["kappa"] = kappa
        report["kappa_sweep"].append(r)
        print(f"  kappa={kappa:<4} F1={r['f1']:.4f} P={r['prec']:.4f} R={r['rec']:.4f} "
              f"SHD={r['shd']:3.0f} dir={r['dir_err']:2.0f} "
              f"(miss={r['missing']:2d} ext={r['extra']:2d} rev={r['reversed']:2d}) edges={int(r['n_edges_est'])}",
              flush=True)
        if (r["f1"], -r["shd"]) > best_k_score:
            best_k_score = (r["f1"], -r["shd"])
            best_kappa = kappa
            best_adaptive = False

    g_adp = extract_graph(rho_t, beta_t, best_mask, best_model.edges, 0.5, 0, True, forward_only=True)
    r_adp = eval_full(g_adp, w_mec)
    r_adp["kappa"] = "adaptive_fwd"
    report["kappa_sweep"].append(r_adp)
    print(f"  adaptive_fwd F1={r_adp['f1']:.4f} P={r_adp['prec']:.4f} R={r_adp['rec']:.4f} "
          f"SHD={r_adp['shd']:3.0f} dir={r_adp['dir_err']:2.0f} edges={int(r_adp['n_edges_est'])}",
          flush=True)

    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    prev_f1 = 0.7826
    if best_k_score[0] > prev_f1:
        final_cfg = dict(best_row["cfg"])
        final_cfg["kappa"] = best_kappa
        final_cfg["adaptive_threshold"] = best_adaptive
        save_keys = [
            "lam_g", "gamma", "screen_fc2_l2", "screen_proximal",
            "screen_cosine_lr", "screen_skip", "screen_hidden", "hidden", "use_skip",
            "screen_steps", "screen_lr", "n_components", "lam_s", "lam_c",
            "hsic_ref", "n_samples", "batch_size", "steps", "warmup_steps",
            "cosine_lr", "lr_cpd", "lr_struct", "kappa", "init_prob",
            "adaptive_threshold", "calib_steps", "lr_calib", "order_loss",
            "order_loss_weight", "node_level_rloo", "local_order_rloo",
            "symmetric_beta", "per_node_hsic_bw", "unbiased_hsic",
            "val_split", "cpd_weight_decay", "active_order_thr",
            "forward_only_threshold", "sparse_on_expectation",
        ]
        tuned_out = {k: final_cfg[k] for k in save_keys if k in final_cfg}
        with open(TUNED_JSON, "w", encoding="utf-8") as f:
            json.dump(tuned_out, f, ensure_ascii=False, indent=2)
        print(f"\nUPDATED {TUNED_JSON} (F1={best_k_score[0]:.4f} > {prev_f1}):", flush=True)
        print(json.dumps(tuned_out, ensure_ascii=False, indent=2), flush=True)
    else:
        print(f"\nKept Round 2 configs/tuned.json (Round 4 best {best_k_score[0]:.4f} <= {prev_f1})", flush=True)


if __name__ == "__main__":
    main()
