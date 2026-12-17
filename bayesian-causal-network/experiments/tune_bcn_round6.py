"""Round 6 BCN optimization on independent tuning set (ECOLI70 seed=2).

Tests two direct mathematical findings from Round 5 (which reached F1=0.7857):
  1. Remove local_order_rloo (which cost -3.44% F1 in R5_1 vs R2) while keeping
     Round 5's +2.66% anti-co-adaptation win (cpd_group_l1=0.015, cpd_fc2_l2=0.05)
     and Mask B (C=206, keep=63/70).
  2. Plackett-Luce temperature annealing (pl_tau_end = 0.20 / 0.10): solves the
     mathematical shortcut/sibling trap where random ordering flips at tau=1
     temporarily drop true parents and reward shortcuts/siblings as proxies.
  3. Diagnostic check (read-only) of Step 9 Eq.(14) calibrated leave-one-parent-out
     NLL pruning on the extracted DAG G* to measure how many remaining shortcuts
     and siblings violate Eq.(14) once G* is fixed and calibrated.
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
OUT_JSON = os.path.join(OUT_DIR, "ecoli70_seed2_round6.json")
TUNED_JSON = os.path.join(ROOT, "configs", "tuned.json")


def eval_full(graph: np.ndarray, truth: np.ndarray) -> dict:
    m = evaluate(graph, truth)
    b = error_breakdown(graph, truth)
    return {**m, **b}


def analyze_errors(est: np.ndarray, w_dag: np.ndarray, w_mec: np.ndarray,
                   c_mask: np.ndarray, model) -> dict:
    d = w_dag.shape[0]
    se = to_skeleton(est)
    st = to_skeleton(w_dag)

    reach = (w_dag > 0).astype(int).copy()
    for _ in range(d):
        reach = ((reach + reach @ reach) > 0).astype(int)

    moral = ((w_dag @ w_dag.T) > 0).astype(int)
    np.fill_diagonal(moral, 0)

    sibling = ((w_dag.T @ w_dag) > 0).astype(int)
    np.fill_diagonal(sibling, 0)

    miss_screen = miss_stage2 = 0
    ext_shortcut = ext_spouse = ext_sibling = ext_unrelated = 0

    for i in range(d):
        for j in range(i + 1, d):
            if st[i, j] and not se[i, j]:
                if c_mask[i, j] == 0:
                    miss_screen += 1
                else:
                    miss_stage2 += 1
            elif se[i, j] and not st[i, j]:
                if reach[i, j] or reach[j, i]:
                    ext_shortcut += 1
                elif sibling[i, j]:
                    ext_sibling += 1
                elif moral[i, j]:
                    ext_spouse += 1
                else:
                    ext_unrelated += 1

    order = np.lexsort((np.arange(d), -model.rho))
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

    return {
        "miss_in_screen": miss_screen,
        "miss_in_stage2": miss_stage2,
        "ext_shortcut": ext_shortcut,
        "ext_sibling": ext_sibling,
        "ext_spouse": ext_spouse,
        "ext_unrelated": ext_unrelated,
        "p_true_fwd_median": round(float(np.median(p_true_fwd)), 4) if p_true_fwd else 0.0,
        "p_false_fwd_median": round(float(np.median(p_false_fwd)), 4) if p_false_fwd else 0.0,
        "p_true_above_05": sum(v > 0.5 for v in p_true_fwd),
        "p_false_above_05": sum(v > 0.5 for v in p_false_fwd),
    }


def eq14_calibrated_prune(x: np.ndarray, model, thr: float) -> np.ndarray:
    """Greedy leave-one-parent-out Eq.(14) check using the calibrated NeuralANM.

    For each node j, iteratively removes the parent i whose removal increases
    node j's calibrated NLL by the least amount, stopping when every remaining
    parent increases NLL by at least `thr`. Always preserves acyclicity.
    """
    x_t = torch.as_tensor(x, dtype=torch.float64)
    g = model.graph.copy()
    d = g.shape[0]
    with torch.no_grad():
        for j in range(d):
            while True:
                parents = np.nonzero(g[:, j] > 0)[0]
                if len(parents) == 0:
                    break
                g_t = torch.as_tensor(g, dtype=torch.float64)
                base_r = x_t[:, j] - model.anm.mlp.forward_node(x_t, g_t, j)
                # Evaluate node j's GMM NLL
                w = model.anm.gmm.weights()[j]
                mu = model.anm.gmm.means()[j]
                sig = model.anm.gmm.scales()[j]

                def node_nll(r: torch.Tensor) -> float:
                    diff = r.unsqueeze(-1) - mu.unsqueeze(0)
                    lp = -0.5 * (diff ** 2) / (sig ** 2) - torch.log(sig) - 0.5 * np.log(2.0 * np.pi)
                    return float(-torch.logsumexp(torch.log(w).unsqueeze(0) + lp, dim=-1).mean())

                base_nll = node_nll(base_r)
                worst_p = None
                worst_delta = float("inf")
                for i in parents:
                    g[i, j] = 0.0
                    g_t2 = torch.as_tensor(g, dtype=torch.float64)
                    r2 = x_t[:, j] - model.anm.mlp.forward_node(x_t, g_t2, j)
                    delta = node_nll(r2) - base_nll
                    g[i, j] = 1.0
                    if delta < worst_delta:
                        worst_delta = delta
                        worst_p = int(i)
                if worst_p is not None and worst_delta < thr:
                    g[worst_p, j] = 0.0
                else:
                    break
    return g


def run_cfg(label: str, x: np.ndarray, truth: np.ndarray, cfg: BCNConfig,
            c_mask: np.ndarray):
    t0 = time.time()
    model = train(x, cfg, c_mask=c_mask)
    dt = time.time() - t0
    res = eval_full(model.graph, truth)
    res["runtime"] = round(dt, 2)
    res["label"] = label
    res["cfg"] = asdict(cfg)

    # Read-only Eq.(14) calibrated consistency diagnostic at thr=lam_s
    g_pr = eq14_calibrated_prune(x, model, thr=cfg.lam_s)
    pr = eval_full(g_pr, truth)
    res["eq14_prune_at_lams"] = {
        "f1": pr["f1"], "prec": pr["prec"], "rec": pr["rec"],
        "shd": pr["shd"], "missing": pr["missing"], "extra": pr["extra"],
        "reversed": pr["reversed"], "n_edges_est": pr["n_edges_est"],
    }

    print(
        f"{label:<28} F1={res['f1']:.4f} P={res['prec']:.4f} R={res['rec']:.4f} "
        f"SHD={res['shd']:3.0f} skel={res['shd_skel']:3.0f} dir={res['dir_err']:2.0f} "
        f"(m={res['missing']:2d} e={res['extra']:2d} r={res['reversed']:2d}) {dt:5.1f}s "
        f"| eq14p F1={pr['f1']:.4f}(m={pr['missing']:2d},e={pr['extra']:2d},r={pr['reversed']:2d})",
        flush=True,
    )
    return res, model


def main() -> None:
    os.makedirs(OUT_DIR, exist_ok=True)
    x, w_dag, w_mec, _ = load_ecoli70(seed=TUNE_SEED)
    n_true = int(w_dag.sum())
    print(f"Round 6 tuning set: ECOLI70 seed={TUNE_SEED}, X={x.shape}, true DAG edges={n_true}", flush=True)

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
        "eq14_prune_sweep": [],
        "error_anatomy": {},
    }

    base_kw = dict(
        seed=TUNE_SEED,
        lam_g=0.015, gamma=0.06, screen_fc2_l2=0.05, screen_steps=300,
        screen_proximal=False, screen_cosine_lr=True, screen_skip=True,
        screen_hidden=32,
        hidden=32, use_skip=True,
        steps=600, warmup_steps=120, n_samples=8, batch_size=256,
        init_prob=0.5, lam_s=0.03, lam_c=0.05, hsic_ref=0.01,
        lr_cpd=0.01, lr_struct=0.05, order_loss="dense", order_loss_weight=2.0,
        node_level_rloo=True, local_order_rloo=False, symmetric_beta=False,
        per_node_hsic_bw=True, unbiased_hsic=True,
        cosine_lr=False, cpd_cosine_only=False, cpd_weight_decay=0.0,
        cpd_group_l1=0.015, cpd_fc2_l2=0.05, beta_clamp=0.0,
        pl_tau_end=1.0, active_order_thr=0.0,
        adaptive_threshold=False, kappa=0.5, forward_only_threshold=True,
        sparse_on_expectation=False,
    )

    mask_a_kw = dict(
        lam_g=0.01, gamma=0.08, screen_steps=200, screen_hidden=16,
        screen_cosine_lr=False, screen_skip=False,
        hidden=16, use_skip=False,
    )

    print("\n=== Stage 1: Global dense order + Anti-co-adaptation + PL tau annealing ===", flush=True)
    experiments = [
        ("R6_1_B_gl1_015_globOrd",      c_tight, {}),
        ("R6_2_A_h16_gl1_015_globOrd",  c_base,  {**mask_a_kw}),
        ("R6_3_B_gl1_015_tau20_glob",   c_tight, {"pl_tau_end": 0.20}),
        ("R6_4_B_gl1_015_tau20_loc",    c_tight, {"pl_tau_end": 0.20, "local_order_rloo": True}),
        ("R6_5_B_gl1_015_tau10_glob",   c_tight, {"pl_tau_end": 0.10}),
        ("R6_6_B_gl1_015_tau20_ls02",   c_tight, {"pl_tau_end": 0.20, "lam_s": 0.02}),
        ("R6_7_B_gl1_020_tau20_ls025",  c_tight, {"pl_tau_end": 0.20, "cpd_group_l1": 0.020, "lam_s": 0.025}),
        ("R6_8_B_gl1_015_tau20_R12",    c_tight, {"pl_tau_end": 0.20, "n_samples": 12}),
        ("R6_9_B_gl1_015_tau20_st800",  c_tight, {"pl_tau_end": 0.20, "steps": 800, "warmup_steps": 160}),
    ]

    best_row = None
    best_model = None
    best_mask = c_tight
    for label, mask, delta in experiments:
        kw = dict(base_kw)
        kw.update(delta)
        row, model = run_cfg(label, x, w_mec, BCNConfig(**kw), c_mask=mask)
        report["runs"].append(row)
        if best_row is None or (row["f1"], -row["shd"]) > (best_row["f1"], -best_row["shd"]):
            best_row = row
            best_model = model
            best_mask = mask

    print(f"\nOverall Round 6 raw winner: {best_row['label']} (F1={best_row['f1']:.4f}, SHD={best_row['shd']:.0f})", flush=True)

    anatomy = analyze_errors(best_model.graph, w_dag, w_mec, best_mask, best_model)
    report["error_anatomy"] = anatomy
    print("Error anatomy of Round 6 raw winner:", json.dumps(anatomy, indent=2), flush=True)

    print("\n=== Stage 2: Kappa threshold check on Round 6 raw winner ===", flush=True)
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

    print("\n=== Stage 3 (Diagnostic): Step-9 Eq.(14) calibrated NLL pruning sweep ===", flush=True)
    for thr in (0.005, 0.01, 0.015, 0.02, 0.03, 0.04, 0.05):
        gp = eq14_calibrated_prune(x, best_model, thr=thr)
        rp = eval_full(gp, w_mec)
        rp["thr"] = thr
        report["eq14_prune_sweep"].append(rp)
        print(f"  thr={thr:<5} F1={rp['f1']:.4f} P={rp['prec']:.4f} R={rp['rec']:.4f} "
              f"SHD={rp['shd']:3.0f} dir={rp['dir_err']:2.0f} "
              f"(miss={rp['missing']:2d} ext={rp['extra']:2d} rev={rp['reversed']:2d}) edges={int(rp['n_edges_est'])}",
              flush=True)

    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    prev_f1 = 0.7857
    if best_k_score[0] > prev_f1:
        final_cfg = dict(best_row["cfg"])
        final_cfg["kappa"] = best_kappa
        final_cfg["adaptive_threshold"] = best_adaptive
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
            "beta_clamp", "pl_tau_end", "active_order_thr",
            "forward_only_threshold", "sparse_on_expectation",
        ]
        tuned_out = {k: final_cfg[k] for k in save_keys if k in final_cfg}
        with open(TUNED_JSON, "w", encoding="utf-8") as f:
            json.dump(tuned_out, f, ensure_ascii=False, indent=2)
        print(f"\nUPDATED {TUNED_JSON} (F1={best_k_score[0]:.4f} > {prev_f1}):", flush=True)
        print(json.dumps(tuned_out, ensure_ascii=False, indent=2), flush=True)
    else:
        print(f"\nKept Round 5 configs/tuned.json (Round 6 best raw {best_k_score[0]:.4f} <= {prev_f1})", flush=True)


if __name__ == "__main__":
    main()
