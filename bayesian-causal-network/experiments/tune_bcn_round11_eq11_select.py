"""Round 11 BCN tuning on independent tuning set (ECOLI70 seed=2):
Testing Eq.(11) Copula-TC + Sparsest-Permutation BIC sparsity inside the
unsupervised M=3 multi-particle selection score (strictly on ECOLI70 seed=2).
"""

from __future__ import annotations

import itertools
import json
import os
import statistics as st
import sys
import time

import numpy as np
from scipy.stats import norm
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from paths import PROJECT_ROOT

ROOT = PROJECT_ROOT
from bcn.pruning import (
    _cv_node_oof_eval,
    _make_folds,
    _unbiased_hsic_1d_vec,
    cv_backward_prune,
    cv_forward_recover,
    eq14_acyclic_orient,
)
from bcn.screening import screen
from bcn.train import BCNConfig, train
from datasets import evaluate
from datasets.ecoli70 import load_ecoli70
from utils.metrics import error_breakdown

DATA_SEED = 2
N_POOL = 6
OUT_DIR = os.path.join(ROOT, "results", "tuning")
OUT_JSON = os.path.join(OUT_DIR, "ecoli70_seed2_round11_eq11_select.json")


def eval_full(graph: np.ndarray, truth: np.ndarray) -> dict:
    m = evaluate(graph, truth)
    b = error_breakdown(graph, truth)
    return {**m, **b}


def copula_tc(residuals: np.ndarray) -> float:
    """Rank-Gaussian copula total correlation -0.5 * log det Corr(Z) in nats (Eq.11)."""
    n, d = residuals.shape
    z = np.empty_like(residuals, dtype=np.float64)
    for j in range(d):
        ranks = np.argsort(np.argsort(residuals[:, j])) + 1.0
        z[:, j] = norm.ppf(ranks / (n + 1.0))
    corr = np.corrcoef(z, rowvar=False)
    corr = 0.5 * (corr + corr.T)
    # Tiny ridge for numerical safety
    corr = corr + 1e-6 * np.eye(d)
    sign, logdet = np.linalg.slogdet(corr)
    if sign <= 0:
        return float("inf")
    return float(max(0.0, -0.5 * logdet))


def decompose_oof_terms(x: np.ndarray, graph: np.ndarray, folds, cache: dict,
                        hsic_idx: np.ndarray, seed: int = 0) -> dict:
    x_t = torch.as_tensor(x, dtype=torch.float64)
    n, d = x.shape
    nll_sum = 0.0
    hsic_sum = 0.0
    oof_res = np.zeros((n, d), dtype=np.float64)
    for j in range(d):
        pa = tuple(sorted(int(i) for i in np.nonzero(graph[:, j] > 0)[0]))
        key = (j, pa)
        if key not in cache:
            cache[key] = _cv_node_oof_eval(
                x_t, j, list(pa), folds,
                hidden=16, n_components=3, steps=120, use_gmm=True, seed=seed,
            )
        ll, res = cache[key]
        oof_res[:, j] = res
        nll_sum += float(-ll.mean())
        if pa:
            hsic_sum += _unbiased_hsic_1d_vec(res[hsic_idx], x[np.ix_(hsic_idx, list(pa))])
    tc = copula_tc(oof_res)
    n_edges = int((graph > 0).sum())
    return {"oof_nll": nll_sum, "tc_copula": tc, "hsic_sum": hsic_sum, "n_edges": n_edges}


def main() -> None:
    os.makedirs(OUT_DIR, exist_ok=True)
    x, w_dag, w_mec, _ = load_ecoli70(seed=DATA_SEED)
    n, d = x.shape
    print(f"Round 11 Eq.(11) + Sparsest-Permutation selection test: "
          f"ECOLI70 data_seed={DATA_SEED}, pool={N_POOL}", flush=True)

    base_kw = dict(
        lam_g=0.015, gamma=0.06, screen_fc2_l2=0.05, screen_steps=300,
        screen_proximal=False, screen_cosine_lr=True, screen_skip=True,
        screen_hidden=32,
        hidden=32, use_skip=True,
        steps=500, warmup_steps=100, n_samples=8, batch_size=256,
        init_prob=0.5, lam_s=0.02, lam_c=0.05, hsic_ref=0.01,
        lr_cpd=0.01, lr_struct=0.05, order_loss="dense", order_loss_weight=2.0,
        node_level_rloo=True, local_order_rloo=True, symmetric_beta=False,
        per_node_hsic_bw=True, unbiased_hsic=True,
        cosine_lr=False, cpd_cosine_only=False, cpd_weight_decay=0.0,
        cpd_group_l1=0.015, cpd_fc2_l2=0.05, beta_clamp=0.0,
        pl_tau_end=0.20, pl_tau_delay=0.0, active_order_thr=0.0,
        adaptive_threshold=False, kappa=0.25, forward_only_threshold=True,
        sparse_on_expectation=False,
        calib_prune_tstat=2.5, calib_prune_folds=5, calib_prune_steps=120,
        calib_orient=True, calib_orient_margin=0.005, calib_fwd_tstat=3.5,
        n_restarts=1,
    )

    folds = _make_folds(n, k_folds=5, seed=0)
    hsic_idx = np.arange(n) if n <= 512 else np.random.default_rng(1337).choice(n, size=512, replace=False)
    shared_cache: dict = {}

    pool = []
    for p_id in range(N_POOL):
        t0 = time.time()
        c_mask, _ = screen(
            x, lam_g=0.015, gamma=0.06, hidden=32, steps=300, lr=0.01,
            seed=p_id, fc2_l2=0.05, cosine_lr=True, use_skip=True,
        )
        cfg = BCNConfig(**dict(base_kw, seed=p_id))
        model = train(x, cfg, c_mask=c_mask)
        dt = time.time() - t0
        m = eval_full(model.graph, w_mec)
        terms = decompose_oof_terms(x, model.graph, folds, shared_cache, hsic_idx, seed=0)
        rec = {"particle": p_id, "runtime": round(dt, 1), **m, **terms}
        pool.append(rec)
        print(
            f"  p={p_id} F1={m['f1']:.4f} P={m['prec']:.4f} R={m['rec']:.4f} "
            f"SHD={m['shd']:2.0f}(m={m['missing']:2d} e={m['extra']:2d} r={m['reversed']:2d}) | "
            f"edges={terms['n_edges']:2d} nll={terms['oof_nll']:.3f} "
            f"tc={terms['tc_copula']:.3f} hsic={terms['hsic_sum']:.5f} ({dt:.1f}s)",
            flush=True,
        )

    f1_1 = [r["f1"] for r in pool]
    shd_1 = [r["shd"] for r in pool]
    print(f"\nM=1 baseline (6 particles): F1={st.mean(f1_1):.4f}+/-{st.stdev(f1_1):.4f}, "
          f"SHD={st.mean(shd_1):.2f}+/-{st.stdev(shd_1):.2f}", flush=True)

    # Compare candidate unsupervised selection scores across all 20 triples
    scorers = {
        "old_eq14_ls002":     lambda r: r["oof_nll"] + 0.02 * r["n_edges"] + 5.0 * r["hsic_sum"],
        "eq14_ls010":         lambda r: r["oof_nll"] + 0.10 * r["n_edges"] + 5.0 * r["hsic_sum"],
        "eq14_ls015":         lambda r: r["oof_nll"] + 0.15 * r["n_edges"] + 5.0 * r["hsic_sum"],
        "eq14_ls025":         lambda r: r["oof_nll"] + 0.25 * r["n_edges"] + 5.0 * r["hsic_sum"],
        "eq11_tc_ls002":      lambda r: r["oof_nll"] + r["tc_copula"] + 0.02 * r["n_edges"] + 5.0 * r["hsic_sum"],
        "eq11_tc_ls010":      lambda r: r["oof_nll"] + r["tc_copula"] + 0.10 * r["n_edges"] + 5.0 * r["hsic_sum"],
        "eq11_tc_ls015":      lambda r: r["oof_nll"] + r["tc_copula"] + 0.15 * r["n_edges"] + 5.0 * r["hsic_sum"],
        "eq11_tc_ls025":      lambda r: r["oof_nll"] + r["tc_copula"] + 0.25 * r["n_edges"] + 5.0 * r["hsic_sum"],
        "eq11_tc_ls020_h20":  lambda r: r["oof_nll"] + r["tc_copula"] + 0.20 * r["n_edges"] + 20.0 * r["hsic_sum"],
        "sparsest_only":      lambda r: float(r["n_edges"]) + 0.01 * r["oof_nll"],
        "tc_plus_sparsest":   lambda r: r["tc_copula"] + 0.20 * r["n_edges"] + 10.0 * r["hsic_sum"],
    }

    print("\n================ SELECTION CRITERION COMPARISON (M=3, 20 triples) ================", flush=True)
    summary = {}
    for name, fn in scorers.items():
        vals = [fn(r) for r in pool]
        corr = float(np.corrcoef(vals, f1_1)[0, 1])
        picks = [min((pool[i] for i in tri), key=fn) for tri in itertools.combinations(range(N_POOL), 3)]
        disj = [min((pool[i] for i in tri), key=fn)["f1"] for tri in ((0, 1, 2), (3, 4, 5))]
        f1s = [r["f1"] for r in picks]
        shds = [r["shd"] for r in picks]
        revs = [r["reversed"] for r in picks]
        summary[name] = {
            "corr_f1": round(corr, 4),
            "f1_mean": round(st.mean(f1s), 4),
            "f1_std": round(st.stdev(f1s), 4),
            "f1_min": round(min(f1s), 4),
            "shd_mean": round(st.mean(shds), 2),
            "rev_mean": round(st.mean(revs), 2),
            "disjoint": [round(v, 4) for v in disj],
        }
        s = summary[name]
        print(
            f"  {name:<19} corr={s['corr_f1']:+.3f} | F1={s['f1_mean']:.4f}+/-{s['f1_std']:.4f} "
            f"(min={s['f1_min']:.4f}) SHD={s['shd_mean']:5.2f} rev={s['rev_mean']:4.2f} disj={s['disjoint']}",
            flush=True,
        )

    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump({"data_seed": DATA_SEED, "pool": pool, "summary": summary}, f, ensure_ascii=False, indent=2)
    print(f"\nWrote {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
