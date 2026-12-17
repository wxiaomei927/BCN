"""Round 7 BCN optimization on independent tuning set (ECOLI70 seed=2).

1. Runs 5 targeted joint-training configs (~25 min total) combining Round 6's
   two breakthroughs:
     - R6_4: local_order_rloo=True + pl_tau_end=0.20 + cpd_group_l1=0.015
       (which jumped +3.56% over global order after pruning -> 0.8060!)
     - R6_6: lam_s=0.02 (which reached 58/70 = 82.86% recall, 92.1% of Mask B!)
2. Evaluates Step-9 Calibration-Stage Refitted K-Fold Cross-Validated Neural ANM
   Vuong / Paired-t Pruning (batched across all K=5 folds in ~1s per graph!)
   using BCN's exact Eq.(8)-(10) Neural ANM + GMM model, eliminating co-adapted
   topological shortcuts and confounded siblings while preserving Theorem 1.
"""

from __future__ import annotations

import json
import os
import sys
import time
from dataclasses import asdict

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from paths import PROJECT_ROOT

ROOT = PROJECT_ROOT
from bcn.screening import screen
from bcn.train import BCNConfig, train
from datasets import evaluate
from datasets.ecoli70 import load_ecoli70
from utils.metrics import error_breakdown, to_skeleton

TUNE_SEED = 2
OUT_DIR = os.path.join(ROOT, "results", "tuning")
OUT_JSON = os.path.join(OUT_DIR, "ecoli70_seed2_round7.json")
TUNED_JSON = os.path.join(ROOT, "configs", "tuned.json")


def eval_full(graph: np.ndarray, truth: np.ndarray) -> dict:
    m = evaluate(graph, truth)
    b = error_breakdown(graph, truth)
    return {**m, **b}


def analyze_errors(est: np.ndarray, w_dag: np.ndarray, c_mask: np.ndarray) -> dict:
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
    ext_shortcut = ext_sibling = ext_spouse = ext_unrelated = 0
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
    return {
        "miss_in_screen": miss_screen,
        "miss_in_stage2": miss_stage2,
        "ext_shortcut": ext_shortcut,
        "ext_sibling": ext_sibling,
        "ext_spouse": ext_spouse,
        "ext_unrelated": ext_unrelated,
    }


def _cv_node_oof_loglik(
    x_t: torch.Tensor,
    target: int,
    parents: list[int],
    folds: list[tuple[torch.Tensor, torch.Tensor]],
    hidden: int = 16,
    n_components: int = 3,
    steps: int = 120,
    lr: float = 0.02,
    weight_decay: float = 1e-3,
    use_gmm: bool = True,
    seed: int = 0,
) -> np.ndarray:
    """Out-of-fold per-sample Eq.(10) log-likelihood for node `target` given `parents`.

    Batches all K folds simultaneously for fast CPU execution (~6ms per call).
    """
    n = x_t.shape[0]
    k_folds = len(folds)
    p = len(parents)
    y = x_t[:, target]

    oof_ll = np.zeros(n, dtype=np.float64)
    if p == 0:
        # Root node: fit constant mean + GMM (or Gaussian) per fold
        for tr_idx, va_idx in folds:
            y_tr = y[tr_idx]
            y_va = y[va_idx]
            mu0 = y_tr.mean()
            r_tr = y_tr - mu0
            r_va = y_va - mu0
            if not use_gmm:
                var = r_tr.var(unbiased=False).clamp_min(1e-6)
                ll = -0.5 * (torch.log(2.0 * np.pi * var) + (r_va ** 2) / var)
                oof_ll[va_idx.numpy()] = ll.numpy()
            else:
                gen = torch.Generator().manual_seed(seed + target)
                rw = torch.zeros(n_components, dtype=torch.float64, requires_grad=True)
                rs = torch.zeros(n_components, dtype=torch.float64, requires_grad=True)
                rm = torch.empty(n_components, dtype=torch.float64)
                with torch.no_grad():
                    rm.uniform_(-0.2, 0.2, generator=gen)
                rm.requires_grad_(True)
                opt = torch.optim.Adam([rw, rs, rm], lr=0.05)
                for _ in range(80):
                    opt.zero_grad(set_to_none=True)
                    w = torch.softmax(rw, dim=-1)
                    sig = 1e-3 + F.softplus(rs)
                    mu = rm - (w * rm).sum()
                    diff = r_tr.unsqueeze(-1) - mu.unsqueeze(0)
                    lp = -0.5 * (diff ** 2) / (sig ** 2) - torch.log(sig) - 0.5 * np.log(2.0 * np.pi)
                    nll = -torch.logsumexp(torch.log(w).unsqueeze(0) + lp, dim=-1).mean()
                    nll.backward()
                    opt.step()
                with torch.no_grad():
                    w = torch.softmax(rw, dim=-1)
                    sig = 1e-3 + F.softplus(rs)
                    mu = rm - (w * rm).sum()
                    diff = r_va.unsqueeze(-1) - mu.unsqueeze(0)
                    lp = -0.5 * (diff ** 2) / (sig ** 2) - torch.log(sig) - 0.5 * np.log(2.0 * np.pi)
                    ll = torch.logsumexp(torch.log(w).unsqueeze(0) + lp, dim=-1)
                    oof_ll[va_idx.numpy()] = ll.numpy()
        return oof_ll

    # Stack K equal-sized (or padded) folds: here n=1000 divides evenly by K=5
    m_tr = min(len(tr) for tr, _ in folds)
    x_pa = x_t[:, parents]  # (n, p)
    x_tr_k = torch.stack([x_pa[tr[:m_tr]] for tr, _ in folds], dim=0)  # (K, m_tr, p)
    y_tr_k = torch.stack([y[tr[:m_tr]] for tr, _ in folds], dim=0)     # (K, m_tr)

    gen = torch.Generator().manual_seed(seed + target * 37 + p)
    b1_lim = 1.0 / np.sqrt(max(p, 1))
    b2_lim = 1.0 / np.sqrt(hidden)
    w1 = torch.empty((k_folds, p, hidden), dtype=torch.float64)
    b1 = torch.empty((k_folds, 1, hidden), dtype=torch.float64)
    w2 = torch.empty((k_folds, hidden, 1), dtype=torch.float64)
    b2 = torch.empty((k_folds, 1), dtype=torch.float64)
    w_lin = torch.empty((k_folds, p, 1), dtype=torch.float64)
    with torch.no_grad():
        w1.uniform_(-b1_lim, b1_lim, generator=gen)
        b1.uniform_(-b1_lim, b1_lim, generator=gen)
        w2.uniform_(-b2_lim, b2_lim, generator=gen)
        b2.uniform_(-b2_lim, b2_lim, generator=gen)
        w_lin.uniform_(-b1_lim, b1_lim, generator=gen)
    for t_p in (w1, b1, w2, b2, w_lin):
        t_p.requires_grad_(True)

    if use_gmm:
        rw = torch.zeros((k_folds, n_components), dtype=torch.float64, requires_grad=True)
        rs = torch.zeros((k_folds, n_components), dtype=torch.float64, requires_grad=True)
        rm = torch.empty((k_folds, n_components), dtype=torch.float64)
        with torch.no_grad():
            rm.uniform_(-0.1, 0.1, generator=gen)
        rm.requires_grad_(True)
        opt = torch.optim.Adam([
            {"params": [w1, b1, w2, b2, w_lin], "weight_decay": weight_decay},
            {"params": [rw, rs, rm], "weight_decay": 0.0},
        ], lr=lr)
    else:
        opt = torch.optim.Adam([w1, b1, w2, b2, w_lin], lr=lr, weight_decay=weight_decay)

    for _ in range(steps):
        opt.zero_grad(set_to_none=True)
        pre = torch.tanh(torch.bmm(x_tr_k, w1) + b1)
        pred = torch.bmm(pre, w2).squeeze(-1) + b2 + torch.bmm(x_tr_k, w_lin).squeeze(-1)
        r = y_tr_k - pred  # (K, m_tr)
        if use_gmm:
            w = torch.softmax(rw, dim=-1)  # (K, C)
            sig = 1e-3 + F.softplus(rs)    # (K, C)
            mu = rm - (w * rm).sum(dim=-1, keepdim=True)  # (K, C)
            diff = r.unsqueeze(-1) - mu.unsqueeze(1)      # (K, m_tr, C)
            lp = (-0.5 * (diff ** 2) / (sig.unsqueeze(1) ** 2)
                  - torch.log(sig).unsqueeze(1)
                  - 0.5 * np.log(2.0 * np.pi))
            nll = -torch.logsumexp(torch.log(w).unsqueeze(1) + lp, dim=-1).mean()
        else:
            var = r.var(dim=1, unbiased=False).clamp_min(1e-6)
            nll = 0.5 * (torch.log(2.0 * np.pi * var) + (r ** 2).mean(dim=1) / var).mean()
        nll.backward()
        opt.step()

    with torch.no_grad():
        if use_gmm:
            w = torch.softmax(rw, dim=-1)
            sig = 1e-3 + F.softplus(rs)
            mu = rm - (w * rm).sum(dim=-1, keepdim=True)
        else:
            pre_tr = torch.tanh(torch.bmm(x_tr_k, w1) + b1)
            pred_tr = torch.bmm(pre_tr, w2).squeeze(-1) + b2 + torch.bmm(x_tr_k, w_lin).squeeze(-1)
            var_tr = (y_tr_k - pred_tr).var(dim=1, unbiased=False).clamp_min(1e-6)

        for fi, (_, va_idx) in enumerate(folds):
            x_v = x_pa[va_idx]  # (m_va, p)
            y_v = y[va_idx]
            pre_v = torch.tanh(x_v @ w1[fi] + b1[fi])
            pred_v = (pre_v @ w2[fi]).squeeze(-1) + b2[fi] + (x_v @ w_lin[fi]).squeeze(-1)
            r_v = y_v - pred_v
            if use_gmm:
                diff = r_v.unsqueeze(-1) - mu[fi].unsqueeze(0)
                lp = (-0.5 * (diff ** 2) / (sig[fi] ** 2)
                      - torch.log(sig[fi])
                      - 0.5 * np.log(2.0 * np.pi))
                ll = torch.logsumexp(torch.log(w[fi]).unsqueeze(0) + lp, dim=-1)
            else:
                v_f = var_tr[fi]
                ll = -0.5 * (torch.log(2.0 * np.pi * v_f) + (r_v ** 2) / v_f)
            oof_ll[va_idx.numpy()] = ll.numpy()
    return oof_ll


def cv_backward_prune(
    x: np.ndarray,
    graph: np.ndarray,
    k_folds: int = 5,
    mode: str = "tstat",
    threshold: float = 2.0,
    use_gmm: bool = True,
    seed: int = 0,
    cache: dict | None = None,
) -> np.ndarray:
    """Backward parent pruning on fixed DAG using K-fold OOF Eq.(10) log-likelihood.

    mode="tstat": Vuong paired t-statistic t = sqrt(n) * mean(d) / std(d) < threshold
    mode="delta": mean OOF NLL reduction mean(d) < threshold
    """
    n, d = x.shape
    x_t = torch.as_tensor(x, dtype=torch.float64)
    rng = np.random.default_rng(seed + 999)
    perm = rng.permutation(n)
    fold_bins = np.array_split(perm, k_folds)
    folds = []
    for fi in range(k_folds):
        va = torch.as_tensor(fold_bins[fi], dtype=torch.long)
        tr = torch.as_tensor(np.concatenate([fold_bins[k] for k in range(k_folds) if k != fi]),
                             dtype=torch.long)
        folds.append((tr, va))

    if cache is None:
        cache = {}

    def get_ll(target: int, pa_list: list[int]) -> np.ndarray:
        key = (target, tuple(pa_list), use_gmm)
        if key not in cache:
            cache[key] = _cv_node_oof_loglik(
                x_t, target, pa_list, folds, use_gmm=use_gmm, seed=seed
            )
        return cache[key]

    g = graph.copy()
    for j in range(d):
        parents = [int(i) for i in np.nonzero(g[:, j] > 0)[0]]
        if not parents:
            continue
        base_ll = get_ll(j, parents)
        while parents:
            worst_idx = None
            worst_score = float("inf")
            worst_ll = None
            for idx_p, cand in enumerate(parents):
                sub = [p for p in parents if p != cand]
                sub_ll = get_ll(j, sub)
                diff = base_ll - sub_ll  # positive => cand helps OOF log-likelihood
                mean_d = float(diff.mean())
                if mode == "tstat":
                    se_d = float(diff.std(ddof=1) / np.sqrt(n)) + 1e-12
                    score = mean_d / se_d
                else:
                    score = mean_d
                if score < worst_score:
                    worst_score = score
                    worst_idx = idx_p
                    worst_ll = sub_ll
            if worst_idx is not None and worst_score < threshold:
                dropped = parents.pop(worst_idx)
                g[dropped, j] = 0.0
                base_ll = worst_ll
            else:
                break
    return g


def main() -> None:
    os.makedirs(OUT_DIR, exist_ok=True)
    x, w_dag, w_mec, _ = load_ecoli70(seed=TUNE_SEED)
    n_true = int(w_dag.sum())
    print(f"Round 7 tuning set: ECOLI70 seed={TUNE_SEED}, X={x.shape}, true DAG edges={n_true}", flush=True)

    t0 = time.time()
    c_tight, _ = screen(x, lam_g=0.015, gamma=0.06, hidden=32, steps=300,
                        lr=0.01, seed=TUNE_SEED, fc2_l2=0.05,
                        cosine_lr=True, use_skip=True)
    keep_tight = sum(1 for i, j in np.argwhere(w_dag > 0) if c_tight[i, j] > 0)
    print(f"Mask B (cosLR+skip): C={int(c_tight.sum()):3d}, keep={keep_tight}/{n_true} ({100*keep_tight/n_true:.1f}%), {time.time()-t0:.1f}s", flush=True)

    base_kw = dict(
        seed=TUNE_SEED,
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
        pl_tau_end=0.20, active_order_thr=0.0,
        adaptive_threshold=False, kappa=0.5, forward_only_threshold=True,
        sparse_on_expectation=False,
    )

    experiments = [
        ("R7_1_loc_tau20_ls02",   {}),
        ("R7_2_loc_tau20_ls015",  {"lam_s": 0.015}),
        ("R7_3_loc_tau20_ls025",  {"lam_s": 0.025}),
        ("R7_4_glob_tau20_ls015", {"local_order_rloo": False, "lam_s": 0.015}),
        ("R7_5_loc_tau10_ls02",   {"pl_tau_end": 0.10}),
    ]

    report = {"dataset": "ecoli70_seed2", "runs": [], "prune_sweeps": {}}
    best_pruned = None
    best_raw = None

    print("\n=== Stage 1: Joint Training + Step-9 K-Fold CV Vuong Pruning ===", flush=True)
    for label, delta in experiments:
        kw = dict(base_kw)
        kw.update(delta)
        cfg = BCNConfig(**kw)
        t0 = time.time()
        model = train(x, cfg, c_mask=c_tight)
        dt = time.time() - t0
        raw_res = eval_full(model.graph, w_mec)
        raw_res["runtime"] = round(dt, 2)
        raw_res["label"] = label
        raw_res["cfg"] = asdict(cfg)
        raw_res["raw_anatomy"] = analyze_errors(model.graph, w_dag, c_tight)

        print(
            f"\n{label:<24} RAW  F1={raw_res['f1']:.4f} P={raw_res['prec']:.4f} R={raw_res['rec']:.4f} "
            f"SHD={raw_res['shd']:3.0f} skel={raw_res['shd_skel']:2.0f} dir={raw_res['dir_err']:2.0f} "
            f"(m={raw_res['missing']:2d} e={raw_res['extra']:2d} r={raw_res['reversed']:2d}) {dt:5.1f}s",
            flush=True,
        )

        # Evaluate K-fold CV Neural-ANM backward pruning (Vuong t-stat & OOF delta NLL)
        sweeps = []
        cv_cache: dict = {}
        for mode, thr, use_gmm in [
            ("tstat", 2.0, True),
            ("tstat", 2.5, True),
            ("tstat", 3.0, True),
            ("tstat", 3.5, True),
            ("tstat", 2.5, False),
            ("tstat", 3.0, False),
            ("delta", 0.01, True),
            ("delta", 0.02, True),
            ("delta", 0.03, True),
        ]:
            tp0 = time.time()
            gp = cv_backward_prune(x, model.graph, k_folds=5, mode=mode,
                                   threshold=thr, use_gmm=use_gmm, seed=TUNE_SEED,
                                   cache=cv_cache)
            dtp = time.time() - tp0
            rp = eval_full(gp, w_mec)
            rp["mode"] = mode
            rp["thr"] = thr
            rp["use_gmm"] = use_gmm
            rp["prune_sec"] = round(dtp, 2)
            rp["anatomy"] = analyze_errors(gp, w_dag, c_tight)
            sweeps.append(rp)
            tag = f"{mode}={thr}({'GMM' if use_gmm else 'Gau'})"
            print(
                f"  -> {tag:<20} F1={rp['f1']:.4f} P={rp['prec']:.4f} R={rp['rec']:.4f} "
                f"SHD={rp['shd']:3.0f} skel={rp['shd_skel']:2.0f} dir={rp['dir_err']:2.0f} "
                f"(m={rp['missing']:2d} e={rp['extra']:2d} r={rp['reversed']:2d}) "
                f"edges={int(rp['n_edges_est']):2d} ({dtp:.1f}s)",
                flush=True,
            )
            if best_pruned is None or (rp["f1"], -rp["shd"]) > (best_pruned[0]["f1"], -best_pruned[0]["shd"]):
                best_pruned = (rp, label, kw)

        report["runs"].append(raw_res)
        report["prune_sweeps"][label] = sweeps
        if best_raw is None or (raw_res["f1"], -raw_res["shd"]) > (best_raw["f1"], -best_raw["shd"]):
            best_raw = raw_res

    print("\n=== Round 7 Summary ===", flush=True)
    print(f"Best RAW:    {best_raw['label']} F1={best_raw['f1']:.4f} SHD={best_raw['shd']:.0f}", flush=True)
    if best_pruned is not None:
        bp, blab, _ = best_pruned
        print(f"Best PRUNED: {blab} [{bp['mode']}={bp['thr']} gmm={bp['use_gmm']}] "
              f"F1={bp['f1']:.4f} P={bp['prec']:.4f} R={bp['rec']:.4f} SHD={bp['shd']:.0f} "
              f"(m={bp['missing']} e={bp['extra']} r={bp['reversed']}) anatomy={bp['anatomy']}",
              flush=True)

    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    print(f"Wrote {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
