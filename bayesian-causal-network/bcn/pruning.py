r"""Stage-3 calibration-consistent DAG refinement for BCN v2: Eq.(18)-(20).

Uses batched float32 K-fold direct Eq.(10) GMM-NLL cross-validation (shared
fold initialisation across parent subsets to eliminate random-init jitter) and
smooth Empirical-Bayes regularised 1D EM-GMM scoring for:
  1. Backward Vuong likelihood-ratio pruning (t < t_prune) eliminating
     conditionally redundant topological shortcuts and confounded siblings.
  2. Acyclicity-preserving two-endpoint Eq.(14) orientation refinement using
     out-of-fold NLL + unbiased local HSIC_u.

Both operations strictly preserve acyclicity (Theorem 1).
"""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from .hsic import unbiased_hsic_1d_vec
from .structure import has_directed_path, is_acyclic


def fit_1d_gmm_eb_em(
    r_tr: np.ndarray,
    r_va: np.ndarray,
    k_comp: int = 3,
    sigma_min: float = 0.05,
    n_iter: int = 12,
) -> np.ndarray:
    """Smooth Empirical-Bayes regularised 1D EM-GMM returning OOF log-densities.

    Fixed K components with conjugate Dirichlet weight shrinkage and inverse-
    gamma variance shrinkage toward the empirical residual variance avoids the
    discontinuous K=1/K=3 switching noise of hard BIC selection while remaining
    well-behaved on both near-Gaussian and skewed/multimodal residuals.
    """
    n_tr = r_tr.shape[0]
    mu1 = float(r_tr.mean())
    var1 = max(float(np.mean((r_tr - mu1) ** 2)), sigma_min ** 2)

    if k_comp <= 1 or n_tr < 25:
        return -0.5 * (math.log(2.0 * math.pi * var1) + ((r_va - mu1) ** 2) / var1)

    K = k_comp
    qs = np.linspace(0.18, 0.82, K)
    mus = np.quantile(r_tr, qs).astype(np.float64)
    if np.std(mus) < 1e-4:
        return -0.5 * (math.log(2.0 * math.pi * var1) + ((r_va - mu1) ** 2) / var1)

    sig2 = np.full(K, max(var1 * 0.6, sigma_min ** 2), dtype=np.float64)
    ws = np.full(K, 1.0 / K, dtype=np.float64)

    prior_cnt = max(6.0, 0.02 * n_tr)
    prior_var = max(var1 * 0.5, sigma_min ** 2)
    alpha_dir = 2.0

    for _ in range(n_iter):
        diff = r_tr[:, None] - mus[None, :]
        log_p = np.log(ws[None, :] + 1e-12) - 0.5 * (
            np.log(2.0 * math.pi * sig2[None, :]) + (diff ** 2) / sig2[None, :]
        )
        lse = np.max(log_p, axis=1, keepdims=True)
        log_sum = lse + np.log(np.sum(np.exp(log_p - lse), axis=1, keepdims=True))
        resp = np.exp(log_p - log_sum)
        nk = resp.sum(axis=0) + 1e-8
        ws = (nk + alpha_dir) / (n_tr + K * alpha_dir)
        mus = ((resp * r_tr[:, None]).sum(axis=0) + 1.0 * mu1) / (nk + 1.0)
        var_k = (resp * ((r_tr[:, None] - mus[None, :]) ** 2)).sum(axis=0)
        sig2 = np.maximum(
            (var_k + prior_cnt * prior_var) / (nk + prior_cnt), sigma_min ** 2
        )

    diff_va = r_va[:, None] - mus[None, :]
    log_p_va = np.log(ws[None, :] + 1e-12) - 0.5 * (
        np.log(2.0 * math.pi * sig2[None, :]) + (diff_va ** 2) / sig2[None, :]
    )
    lse_va = np.max(log_p_va, axis=1)
    return lse_va + np.log(np.sum(np.exp(log_p_va - lse_va[:, None]), axis=1))


def _make_folds(
    n: int, k_folds: int, seed: int
) -> List[Tuple[torch.Tensor, torch.Tensor]]:
    rng = np.random.default_rng(seed + 999)
    bins = np.array_split(rng.permutation(n), k_folds)
    return [
        (
            torch.as_tensor(
                np.concatenate([bins[k] for k in range(k_folds) if k != fi]),
                dtype=torch.long,
            ),
            torch.as_tensor(bins[fi], dtype=torch.long),
        )
        for fi in range(k_folds)
    ]


def batched_cv_gmm_eval(
    x_t: torch.Tensor,
    target: int,
    full_parents: List[int],
    subset_masks: List[List[int]],
    folds: List[Tuple[torch.Tensor, torch.Tensor]],
    hidden: int = 16,
    steps: int = 150,
    lr: float = 0.025,
    weight_decay: float = 5e-4,
    k_comp: int = 3,
    use_gmm: bool = True,
    seed: int = 0,
) -> List[Tuple[np.ndarray, np.ndarray]]:
    """Batched B = S * K_folds float32 direct Eq.(10) GMM-NLL CV + EB 1D EM-GMM."""
    n = x_t.shape[0]
    k_folds = len(folds)
    p = len(full_parents)
    s_cnt = len(subset_masks)
    y = x_t[:, target]

    if p == 0:
        y_np = y.numpy().astype(np.float64)
        oof_ll = np.zeros(n, dtype=np.float64)
        oof_res = np.zeros(n, dtype=np.float64)
        for tr_idx, va_idx in folds:
            tr_i, va_i = tr_idx.numpy(), va_idx.numpy()
            mu0 = float(y_np[tr_i].mean())
            r_tr, r_va = y_np[tr_i] - mu0, y_np[va_i] - mu0
            oof_res[va_i] = r_va
            oof_ll[va_i] = fit_1d_gmm_eb_em(
                r_tr, r_va, k_comp=k_comp if use_gmm else 1
            )
        return [(oof_ll, oof_res) for _ in range(s_cnt)]

    m_tr = min(len(tr) for tr, _ in folds)
    x_pa = x_t[:, full_parents]
    x_tr_k = torch.stack([x_pa[tr[:m_tr]] for tr, _ in folds], dim=0)
    y_tr_k = torch.stack([y[tr[:m_tr]] for tr, _ in folds], dim=0)

    b_sz = s_cnt * k_folds
    mask_t = torch.tensor(subset_masks, dtype=torch.float32)
    x_tr_b = (x_tr_k.unsqueeze(0) * mask_t.view(s_cnt, 1, 1, p)).reshape(b_sz, m_tr, p)
    y_tr_b = y_tr_k.unsqueeze(0).expand(s_cnt, k_folds, m_tr).reshape(b_sz, m_tr)
    mask_b = mask_t.unsqueeze(1).expand(s_cnt, k_folds, p).reshape(b_sz, p)

    # Identical initial weights across all S subsets per fold -> zero init noise!
    gen = torch.Generator().manual_seed(seed + target * 97)
    b1_lim = 1.0 / math.sqrt(max(p, 1))
    b2_lim = 1.0 / math.sqrt(hidden)
    w1_0 = torch.empty((1, k_folds, p, hidden), dtype=torch.float32).uniform_(
        -b1_lim, b1_lim, generator=gen
    )
    w2_0 = torch.empty((1, k_folds, hidden, 1), dtype=torch.float32).uniform_(
        -b2_lim, b2_lim, generator=gen
    )
    wl_0 = torch.empty((1, k_folds, p, 1), dtype=torch.float32).uniform_(
        -b1_lim, b1_lim, generator=gen
    )

    b1_0 = torch.empty((1, k_folds, 1, hidden), dtype=torch.float32).uniform_(
        -b1_lim, b1_lim, generator=gen
    )
    w1 = w1_0.expand(s_cnt, k_folds, p, hidden).reshape(b_sz, p, hidden).clone().requires_grad_(True)
    b1 = b1_0.expand(s_cnt, k_folds, 1, hidden).reshape(b_sz, 1, hidden).clone().requires_grad_(True)
    w2 = w2_0.expand(s_cnt, k_folds, hidden, 1).reshape(b_sz, hidden, 1).clone().requires_grad_(True)
    b2 = torch.zeros((b_sz, 1), dtype=torch.float32, requires_grad=True)
    w_lin = wl_0.expand(s_cnt, k_folds, p, 1).reshape(b_sz, p, 1).clone().requires_grad_(True)

    if use_gmm:
        rm_0 = torch.empty((1, k_folds, k_comp), dtype=torch.float32).uniform_(
            -0.1, 0.1, generator=gen
        )
        rw = torch.zeros((b_sz, k_comp), dtype=torch.float32, requires_grad=True)
        rs = torch.zeros((b_sz, k_comp), dtype=torch.float32, requires_grad=True)
        rm = rm_0.expand(s_cnt, k_folds, k_comp).reshape(b_sz, k_comp).clone().requires_grad_(True)
        opt = torch.optim.Adam(
            [
                {"params": [w1, b1, w2, b2, w_lin], "weight_decay": weight_decay},
                {"params": [rw, rs, rm], "weight_decay": 0.0},
            ],
            lr=lr,
        )
    else:
        opt = torch.optim.Adam(
            [w1, b1, w2, b2, w_lin], lr=lr, weight_decay=weight_decay
        )

    mask_w1 = mask_b.unsqueeze(-1)
    for _ in range(steps):
        opt.zero_grad(set_to_none=True)
        pre = torch.tanh(torch.bmm(x_tr_b, w1 * mask_w1) + b1)
        pred = (
            torch.bmm(pre, w2).squeeze(-1)
            + b2
            + torch.bmm(x_tr_b, w_lin * mask_w1).squeeze(-1)
        )
        r = y_tr_b - pred
        if use_gmm:
            w = torch.softmax(rw, dim=-1)
            sig = 0.05 + F.softplus(rs)
            mu = rm - (w * rm).sum(dim=-1, keepdim=True)
            diff = r.unsqueeze(-1) - mu.unsqueeze(1)
            lp = (
                -0.5 * (diff ** 2) / (sig.unsqueeze(1) ** 2)
                - torch.log(sig).unsqueeze(1)
                - 0.5 * math.log(2.0 * math.pi)
            )
            loss = -torch.logsumexp(torch.log(w).unsqueeze(1) + lp, dim=-1).mean(dim=1).sum()
        else:
            var = r.var(dim=1, unbiased=False).clamp_min(0.05 ** 2)
            loss = (0.5 * (torch.log(2.0 * math.pi * var) + (r ** 2).mean(dim=1) / var)).sum()
        loss.backward()
        opt.step()

    results: List[Tuple[np.ndarray, np.ndarray]] = []
    with torch.no_grad():
        pre_tr = torch.tanh(torch.bmm(x_tr_b, w1 * mask_w1) + b1)
        pred_tr = (
            torch.bmm(pre_tr, w2).squeeze(-1)
            + b2
            + torch.bmm(x_tr_b, w_lin * mask_w1).squeeze(-1)
        )
        r_tr_all = (y_tr_b - pred_tr).view(s_cnt, k_folds, m_tr).numpy().astype(np.float64)

        w1_s = (w1 * mask_w1).view(s_cnt, k_folds, p, hidden)
        b1_s = b1.view(s_cnt, k_folds, 1, hidden)
        w2_s = w2.view(s_cnt, k_folds, hidden, 1)
        b2_s = b2.view(s_cnt, k_folds, 1)
        wl_s = (w_lin * mask_w1).view(s_cnt, k_folds, p, 1)

        for si in range(s_cnt):
            oof_ll = np.zeros(n, dtype=np.float64)
            oof_res = np.zeros(n, dtype=np.float64)
            for fi, (_, va_idx) in enumerate(folds):
                x_v = x_pa[va_idx]
                y_v = y[va_idx]
                pre_v = torch.tanh(x_v @ w1_s[si, fi] + b1_s[si, fi])
                pred_v = (
                    (pre_v @ w2_s[si, fi]).squeeze(-1)
                    + b2_s[si, fi]
                    + (x_v @ wl_s[si, fi]).squeeze(-1)
                )
                r_va = (y_v - pred_v).numpy().astype(np.float64)
                va_i = va_idx.numpy()
                oof_res[va_i] = r_va
                oof_ll[va_i] = fit_1d_gmm_eb_em(
                    r_tr_all[si, fi], r_va, k_comp=k_comp if use_gmm else 1
                )
            results.append((oof_ll, oof_res))
    return results


class _CVCacheEvaluator:
    """Cached batched K-fold OOF evaluator shared across Stage-3 passes."""

    def __init__(
        self,
        x_np: np.ndarray,
        k_folds: int = 5,
        hidden: int = 16,
        steps: int = 150,
        k_comp: int = 3,
        use_gmm: bool = True,
        seed: int = 0,
        cache: Optional[Dict[Tuple[int, Tuple[int, ...]], Tuple[np.ndarray, np.ndarray]]] = None,
    ) -> None:
        self.x_np = np.asarray(x_np, dtype=np.float64)
        self.n, self.d = self.x_np.shape
        self.x_t = torch.as_tensor(self.x_np, dtype=torch.float32)
        self.folds = _make_folds(self.n, k_folds, seed)
        self.hidden = hidden
        self.steps = steps
        self.k_comp = k_comp
        self.use_gmm = use_gmm
        self.seed = seed
        self.cache = cache if cache is not None else {}
        self.hsic_idx = np.random.default_rng(seed + 1337).choice(
            self.n, size=min(self.n, 512), replace=False
        )

    def eval_batch(
        self, target: int, parent_lists: List[List[int]]
    ) -> List[Tuple[np.ndarray, np.ndarray]]:
        keys = [(target, tuple(sorted(pl))) for pl in parent_lists]
        uncached: List[Tuple[int, Tuple[int, ...]]] = []
        seen = set()
        for k in keys:
            if k not in self.cache and k not in seen:
                seen.add(k)
                uncached.append(k)
        if uncached:
            empty = [k for k in uncached if len(k[1]) == 0]
            non_empty = [k for k in uncached if len(k[1]) > 0]
            for k in empty:
                self.cache[k] = batched_cv_gmm_eval(
                    self.x_t, target, [], [[]], self.folds,
                    hidden=self.hidden, steps=self.steps,
                    k_comp=self.k_comp, use_gmm=self.use_gmm, seed=self.seed,
                )[0]
            if non_empty:
                union_pa = sorted({i for k in non_empty for i in k[1]})
                masks = [[1 if v in k[1] else 0 for v in union_pa] for k in non_empty]
                res_list = batched_cv_gmm_eval(
                    self.x_t, target, union_pa, masks, self.folds,
                    hidden=self.hidden, steps=self.steps,
                    k_comp=self.k_comp, use_gmm=self.use_gmm, seed=self.seed,
                )
                for k, res in zip(non_empty, res_list):
                    self.cache[k] = res
        return [self.cache[k] for k in keys]

    def node_eq14(
        self, target: int, pa: List[int], lam_c: float = 0.05, hsic_ref: float = 0.01
    ) -> float:
        ll, res = self.eval_batch(target, [pa])[0]
        sc = float(-ll.mean())
        if lam_c > 0.0 and pa:
            h = unbiased_hsic_1d_vec(
                res[self.hsic_idx], self.x_np[np.ix_(self.hsic_idx, sorted(pa))]
            )
            sc += (lam_c / max(hsic_ref, 1e-12)) * max(0.0, h)
        return sc


def _backward_prune_with_eval(
    g_in: np.ndarray, evaluator: _CVCacheEvaluator, threshold: float
) -> np.ndarray:
    g = np.asarray(g_in, dtype=np.float64).copy()
    n, d = evaluator.n, evaluator.d
    for j in range(d):
        pa = [int(i) for i in np.nonzero(g[:, j] > 0)[0]]
        if not pa:
            continue
        strong = set()
        while pa:
            test_cands = [i for i in pa if i not in strong]
            if not test_cands:
                break
            subsets = [pa] + [[p for p in pa if p != c] for c in test_cands]
            evals = evaluator.eval_batch(j, subsets)
            base_ll = evals[0][0]
            worst_c: Optional[int] = None
            worst_t = float("inf")
            for c, (sub_ll, _) in zip(test_cands, evals[1:]):
                diff = base_ll - sub_ll
                ts = float(diff.mean()) / (float(diff.std(ddof=1) / math.sqrt(n)) + 1e-12)
                if ts > threshold + 2.0:
                    strong.add(c)
                if ts < worst_t:
                    worst_t, worst_c = ts, c
            if worst_c is not None and worst_t < threshold:
                pa.remove(worst_c)
                g[worst_c, j] = 0.0
            else:
                break
    return g


def _orient_swap_with_eval(
    g_in: np.ndarray,
    evaluator: _CVCacheEvaluator,
    lam_c: float = 0.05,
    hsic_ref: float = 0.01,
    margin: float = 0.005,
    max_passes: int = 2,
) -> np.ndarray:
    g = np.asarray(g_in, dtype=np.float64).copy()
    d = evaluator.d
    for _ in range(max_passes):
        changed = False
        edges_now = [(int(i), int(j)) for i in range(d) for j in range(d) if g[i, j] > 0]
        for u, v in edges_now:
            if g[u, v] <= 0:
                continue
            g[u, v] = 0.0
            cyc = has_directed_path(g, u, v)
            g[u, v] = 1.0
            if cyc:
                continue
            pa_u = [int(i) for i in np.nonzero(g[:, u] > 0)[0]]
            pa_v = [int(i) for i in np.nonzero(g[:, v] > 0)[0]]
            evaluator.eval_batch(u, [pa_u, pa_u + [v]])
            evaluator.eval_batch(v, [pa_v, [p for p in pa_v if p != u]])
            cur_sc = (
                evaluator.node_eq14(u, pa_u, lam_c, hsic_ref)
                + evaluator.node_eq14(v, pa_v, lam_c, hsic_ref)
            )
            rev_sc = (
                evaluator.node_eq14(u, pa_u + [v], lam_c, hsic_ref)
                + evaluator.node_eq14(v, [p for p in pa_v if p != u], lam_c, hsic_ref)
            )
            if rev_sc < cur_sc - margin:
                g[u, v] = 0.0
                g[v, u] = 1.0
                changed = True
        if not changed:
            break
    return g


def cv_backward_prune(
    x: np.ndarray,
    graph: np.ndarray,
    k_folds: int = 5,
    threshold: float = 2.0,
    use_gmm: bool = True,
    hidden: int = 16,
    n_components: int = 3,
    steps: int = 150,
    seed: int = 0,
    cache: Optional[Dict[Tuple[int, Tuple[int, ...]], Tuple[np.ndarray, np.ndarray]]] = None,
) -> np.ndarray:
    """Prune conditionally redundant parents from a DAG via K-fold Vuong t-test."""
    if x.shape[0] < 2 * k_folds or threshold <= 0.0:
        return np.asarray(graph, dtype=np.float64).copy()
    ev = _CVCacheEvaluator(
        x, k_folds=k_folds, hidden=hidden, steps=steps,
        k_comp=n_components, use_gmm=use_gmm, seed=seed, cache=cache,
    )
    return _backward_prune_with_eval(graph, ev, threshold)


def eq14_acyclic_orient(
    x: np.ndarray,
    graph: np.ndarray,
    lam_c: float = 0.05,
    hsic_ref: float = 0.01,
    k_folds: int = 5,
    use_gmm: bool = True,
    hidden: int = 16,
    n_components: int = 3,
    steps: int = 150,
    margin: float = 0.005,
    max_passes: int = 2,
    seed: int = 0,
    cache: Optional[Dict[Tuple[int, Tuple[int, ...]], Tuple[np.ndarray, np.ndarray]]] = None,
) -> np.ndarray:
    """Refine locally reversed DAG edges via Eq.(14) two-endpoint OOF objective."""
    if x.shape[0] < 2 * k_folds:
        return np.asarray(graph, dtype=np.float64).copy()
    ev = _CVCacheEvaluator(
        x, k_folds=k_folds, hidden=hidden, steps=steps,
        k_comp=n_components, use_gmm=use_gmm, seed=seed, cache=cache,
    )
    return _orient_swap_with_eval(
        graph, ev, lam_c=lam_c, hsic_ref=hsic_ref, margin=margin, max_passes=max_passes
    )


def _topo_order(g: np.ndarray) -> List[int]:
    """Return a deterministic topological ordering of DAG g (Kahn's algorithm)."""
    d = g.shape[0]
    in_deg = (g > 0).sum(axis=0).astype(int)
    q = [i for i in range(d) if in_deg[i] == 0]
    order: List[int] = []
    while q:
        u = q.pop(0)
        order.append(u)
        for v in np.nonzero(g[u] > 0)[0]:
            vi = int(v)
            in_deg[vi] -= 1
            if in_deg[vi] == 0:
                q.append(vi)
    return order


def order_refine_skeleton(
    g_in: np.ndarray,
    evaluator: _CVCacheEvaluator,
    lam_c: float = 0.05,
    hsic_ref: float = 0.01,
    margin_per_flip: float = 0.03,
    max_affected: int = 8,
    max_moves: int = 30,
) -> np.ndarray:
    """Refine DAG orientation via conservative skeleton-preserving topological moves.

    Escapes cycle-locked multi-hop local optima (where single-edge reversals are
    blocked by intermediate paths u -> w -> v) by evaluating local shifts of node v
    immediately before parent u and node u immediately after child v in the current
    topological order. Only moves whose Eq.(14) out-of-fold gain exceeds
    margin_per_flip * n_flipped_edges are accepted; strict acyclicity (Theorem 1)
    and the undirected skeleton are preserved at every step.
    """
    g = np.asarray(g_in, dtype=np.float64).copy()
    d = evaluator.d
    order = _topo_order(g)
    if len(order) != d:
        return g

    for _ in range(max_moves):
        pa_map: List[List[int]] = [
            [int(i) for i in np.nonzero(g[:, node] > 0)[0]] for node in range(d)
        ]
        pos = {node: idx for idx, node in enumerate(order)}

        cands = []
        node_batches: Dict[int, List[List[int]]] = {}
        seen_moves = set()

        for idx in range(d):
            v = order[idx]
            parents = [u for u in order[:idx] if g[u, v] > 0]
            for u in parents:
                pos_u = pos[u]
                # Candidate 1: move v immediately before u
                if ("before", u, v) not in seen_moves:
                    seen_moves.add(("before", u, v))
                    flipped = [w for w in order[pos_u:idx] if g[w, v] > 0]
                    n_fl = len(flipped)
                    if 0 < n_fl and (1 + n_fl) <= max_affected:
                        fl_set = set(flipped)
                        changes = [(v, pa_map[v], [p for p in pa_map[v] if p not in fl_set])]
                        for w in flipped:
                            changes.append((w, pa_map[w], sorted(pa_map[w] + [v])))
                        cand_order = order[:pos_u] + [v] + order[pos_u:idx] + order[idx + 1:]
                        cands.append(("before", u, v, flipped, cand_order, changes, n_fl))
                        for node, pa_cur, pa_new in changes:
                            node_batches.setdefault(node, []).extend([pa_cur, pa_new])

                # Candidate 2: move u immediately after v
                if ("after", u, v) not in seen_moves:
                    seen_moves.add(("after", u, v))
                    flipped = [w for w in order[pos_u + 1:idx + 1] if g[u, w] > 0]
                    n_fl = len(flipped)
                    if 0 < n_fl and (1 + n_fl) <= max_affected:
                        changes = [(u, pa_map[u], sorted(pa_map[u] + flipped))]
                        for w in flipped:
                            changes.append((w, pa_map[w], [p for p in pa_map[w] if p != u]))
                        cand_order = order[:pos_u] + order[pos_u + 1:idx + 1] + [u] + order[idx + 1:]
                        cands.append(("after", u, v, flipped, cand_order, changes, n_fl))
                        for node, pa_cur, pa_new in changes:
                            node_batches.setdefault(node, []).extend([pa_cur, pa_new])

        for node, pls in node_batches.items():
            evaluator.eval_batch(node, pls)

        best_gain = 0.0
        best_move = None
        for move in cands:
            kind, u, v, flipped, cand_order, changes, n_fl = move
            cur_sc = 0.0
            new_sc = 0.0
            for node, pa_cur, pa_new in changes:
                cur_sc += evaluator.node_eq14(node, pa_cur, lam_c, hsic_ref)
                new_sc += evaluator.node_eq14(node, pa_new, lam_c, hsic_ref)
            gain = cur_sc - new_sc
            req = max(0.005, margin_per_flip * n_fl) if n_fl >= 2 else 0.005
            if gain > req and gain > best_gain:
                best_gain = gain
                best_move = move

        if best_move is None:
            break

        kind, u, v, flipped, cand_order, _, _ = best_move
        if kind == "before":
            for w in flipped:
                g[w, v] = 0.0
                g[v, w] = 1.0
        else:
            for w in flipped:
                g[u, w] = 0.0
                g[w, u] = 1.0
        order = cand_order

    assert is_acyclic(g)
    return g


def refine_dag_stage3(
    x: np.ndarray,
    g_init: np.ndarray,
    lam_c: float = 0.05,
    t_prune: float = 2.0,
    k_folds: int = 5,
    k_comp: int = 3,
    use_gmm: bool = True,
    do_prune: bool = True,
    do_orient: bool = True,
    seed: int = 0,
) -> np.ndarray:
    """Run unified Stage-3 consistency refinement (prune -> block/edge orient -> prune)."""
    if x.shape[0] < 2 * k_folds or (not do_prune and not do_orient):
        return np.asarray(g_init, dtype=np.float64).copy()
    ev = _CVCacheEvaluator(
        x, k_folds=k_folds, hidden=16, steps=150,
        k_comp=k_comp, use_gmm=use_gmm, seed=seed,
    )
    g = np.asarray(g_init, dtype=np.float64).copy()
    if do_prune and t_prune > 0.0:
        g = _backward_prune_with_eval(g, ev, t_prune)
    if do_orient:
        g = order_refine_skeleton(
            g, ev, lam_c=lam_c, hsic_ref=0.01, margin_per_flip=0.03,
            max_affected=8, max_moves=30,
        )
        g = _orient_swap_with_eval(g, ev, lam_c=lam_c, hsic_ref=0.01, margin=0.005, max_passes=2)
    if do_prune and t_prune > 0.0:
        g = _backward_prune_with_eval(g, ev, t_prune)
    return g
