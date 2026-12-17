r"""Stage-3 calibration-consistent backward pruning and acyclic orientation refinement for BCN.

After Eq.(20) extracts an initial acyclic graph G_0 from the converged structure
parameters (rho*, beta*), stochastic graph sampling q_psi(G|C) may leave:
  1. conditionally redundant topological shortcuts (A -> B -> C with A -> C) or
     confounded sibling edges (Z -> X_1, Z -> X_2 with X_1 -> X_2) whose
     marginal likelihood gain vanishes once parent sets are deterministically
     fixed;
  2. occasional locally reversed edges (u -> v instead of v -> u) trapped in a
     local optimum of the Plackett-Luce trajectory.

This module refines G_0 strictly within BCN's Eq.(8)-(14) model:
  - Backward parent elimination via K-fold out-of-fold Eq.(10) log-likelihood
    and the paired Vuong t-statistic:
        d_s = log p(x_{j,s} | x_{Pa(j), s}) - log p(x_{j,s} | x_{Pa(j)\{i}, s}),
        t_{i->j} = sqrt(n) * mean(d) / std(d).
  - Optional acyclic edge-orientation refinement via Eq.(14)'s two-endpoint
    out-of-fold objective (OOF-NLL + (lam_c / hsic_ref) * OOF-HSIC_u), flipping
    u -> v to v -> u only when acyclicity is strictly preserved and the Eq.(14)
    objective decreases by at least `margin`.

Both operations preserve Theorem 1's strict acyclicity guarantee.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F


def _unbiased_hsic_1d_vec(resid: np.ndarray, parents_x: np.ndarray) -> float:
    """Song et al. (2012) unbiased HSIC with O(m) variance-scaled bandwidths."""
    m = resid.shape[0]
    if m < 4 or parents_x.shape[1] == 0:
        return 0.0
    r = torch.as_tensor(resid, dtype=torch.float64)
    p = torch.as_tensor(parents_x, dtype=torch.float64)
    sq_r = (r.unsqueeze(1) - r.unsqueeze(0)) ** 2
    bw_r = (2.0 * r.var(unbiased=False)).clamp_min(1e-6)
    sq_p = torch.cdist(p, p) ** 2
    bw_p = (2.0 * p.var(dim=0, unbiased=False).sum()).clamp_min(1e-6)
    eye = torch.eye(m, dtype=torch.float64)
    kt = torch.exp(-sq_r / (2.0 * bw_r)) - eye
    lt = torch.exp(-sq_p / (2.0 * bw_p)) - eye
    kl = (kt * lt).sum()
    u = kt.sum(dim=1)
    s = lt.sum(dim=1)
    val = (kl + (u.sum() * s.sum()) / float((m - 1) * (m - 2))
           - 2.0 * (u * s).sum() / float(m - 2)) / float(m * (m - 3))
    return float(val.item())


def _has_directed_path(g: np.ndarray, src: int, dst: int) -> bool:
    """Return True iff there is a directed path src -> ... -> dst in adjacency g."""
    seen = {src}
    stack = [src]
    while stack:
        cur = stack.pop()
        for nxt in np.nonzero(g[cur] > 0)[0]:
            nxt_i = int(nxt)
            if nxt_i == dst:
                return True
            if nxt_i not in seen:
                seen.add(nxt_i)
                stack.append(nxt_i)
    return False


def _cv_node_oof_eval(
    x_t: torch.Tensor,
    target: int,
    parents: List[int],
    folds: List[Tuple[torch.Tensor, torch.Tensor]],
    hidden: int = 16,
    n_components: int = 3,
    steps: int = 120,
    lr: float = 0.02,
    weight_decay: float = 1e-3,
    use_gmm: bool = True,
    seed: int = 0,
) -> Tuple[np.ndarray, np.ndarray]:
    """Out-of-fold per-sample Eq.(10) log-likelihood and Eq.(8) residuals."""
    n = x_t.shape[0]
    k_folds = len(folds)
    p = len(parents)
    y = x_t[:, target]

    oof_ll = np.zeros(n, dtype=np.float64)
    oof_res = np.zeros(n, dtype=np.float64)
    if p == 0:
        for tr_idx, va_idx in folds:
            y_tr = y[tr_idx]
            y_va = y[va_idx]
            mu0 = y_tr.mean()
            r_tr = y_tr - mu0
            r_va = y_va - mu0
            oof_res[va_idx.numpy()] = r_va.numpy()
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
                    lp = (-0.5 * (diff ** 2) / (sig ** 2)
                          - torch.log(sig)
                          - 0.5 * np.log(2.0 * np.pi))
                    nll = -torch.logsumexp(torch.log(w).unsqueeze(0) + lp, dim=-1).mean()
                    nll.backward()
                    opt.step()
                with torch.no_grad():
                    w = torch.softmax(rw, dim=-1)
                    sig = 1e-3 + F.softplus(rs)
                    mu = rm - (w * rm).sum()
                    diff = r_va.unsqueeze(-1) - mu.unsqueeze(0)
                    lp = (-0.5 * (diff ** 2) / (sig ** 2)
                          - torch.log(sig)
                          - 0.5 * np.log(2.0 * np.pi))
                    ll = torch.logsumexp(torch.log(w).unsqueeze(0) + lp, dim=-1)
                    oof_ll[va_idx.numpy()] = ll.numpy()
        return oof_ll, oof_res

    m_tr = min(len(tr) for tr, _ in folds)
    x_pa = x_t[:, parents]
    x_tr_k = torch.stack([x_pa[tr[:m_tr]] for tr, _ in folds], dim=0)
    y_tr_k = torch.stack([y[tr[:m_tr]] for tr, _ in folds], dim=0)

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
    for param in (w1, b1, w2, b2, w_lin):
        param.requires_grad_(True)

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
        pred = (torch.bmm(pre, w2).squeeze(-1) + b2
                + torch.bmm(x_tr_k, w_lin).squeeze(-1))
        r = y_tr_k - pred
        if use_gmm:
            w = torch.softmax(rw, dim=-1)
            sig = 1e-3 + F.softplus(rs)
            mu = rm - (w * rm).sum(dim=-1, keepdim=True)
            diff = r.unsqueeze(-1) - mu.unsqueeze(1)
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
            pred_tr = (torch.bmm(pre_tr, w2).squeeze(-1) + b2
                       + torch.bmm(x_tr_k, w_lin).squeeze(-1))
            var_tr = (y_tr_k - pred_tr).var(dim=1, unbiased=False).clamp_min(1e-6)

        for fi, (_, va_idx) in enumerate(folds):
            x_v = x_pa[va_idx]
            y_v = y[va_idx]
            pre_v = torch.tanh(x_v @ w1[fi] + b1[fi])
            pred_v = (pre_v @ w2[fi]).squeeze(-1) + b2[fi] + (x_v @ w_lin[fi]).squeeze(-1)
            r_v = y_v - pred_v
            oof_res[va_idx.numpy()] = r_v.numpy()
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
    return oof_ll, oof_res


def _make_folds(n: int, k_folds: int, seed: int) -> List[Tuple[torch.Tensor, torch.Tensor]]:
    rng = np.random.default_rng(seed + 999)
    perm = rng.permutation(n)
    fold_bins = np.array_split(perm, k_folds)
    folds: List[Tuple[torch.Tensor, torch.Tensor]] = []
    for fi in range(k_folds):
        va = torch.as_tensor(fold_bins[fi], dtype=torch.long)
        tr = torch.as_tensor(
            np.concatenate([fold_bins[k] for k in range(k_folds) if k != fi]),
            dtype=torch.long,
        )
        folds.append((tr, va))
    return folds


def cv_backward_prune(
    x: np.ndarray,
    graph: np.ndarray,
    k_folds: int = 5,
    threshold: float = 2.5,
    use_gmm: bool = True,
    hidden: int = 16,
    n_components: int = 3,
    steps: int = 120,
    seed: int = 0,
    cache: Optional[Dict[Tuple[int, Tuple[int, ...]], Tuple[np.ndarray, np.ndarray]]] = None,
) -> np.ndarray:
    """Prune conditionally redundant parents from a DAG via K-fold Vuong t-test."""
    n, d = x.shape
    if n < 2 * k_folds or threshold <= 0.0:
        return np.asarray(graph, dtype=np.float64).copy()

    x_t = torch.as_tensor(np.asarray(x, dtype=np.float64), dtype=torch.float64)
    folds = _make_folds(n, k_folds, seed)
    if cache is None:
        cache = {}

    def get_eval(target: int, pa_list: List[int]) -> Tuple[np.ndarray, np.ndarray]:
        key = (target, tuple(sorted(pa_list)))
        if key not in cache:
            cache[key] = _cv_node_oof_eval(
                x_t, target, list(key[1]), folds,
                hidden=hidden, n_components=n_components,
                steps=steps, use_gmm=use_gmm, seed=seed,
            )
        return cache[key]

    g = np.asarray(graph, dtype=np.float64).copy()
    for j in range(d):
        parents = [int(i) for i in np.nonzero(g[:, j] > 0)[0]]
        if not parents:
            continue
        base_ll, _ = get_eval(j, parents)
        while parents:
            worst_idx: Optional[int] = None
            worst_score = float("inf")
            worst_ll: Optional[np.ndarray] = None
            for idx_p, cand in enumerate(parents):
                sub = [p for p in parents if p != cand]
                sub_ll, _ = get_eval(j, sub)
                diff = base_ll - sub_ll
                mean_d = float(diff.mean())
                se_d = float(diff.std(ddof=1) / np.sqrt(n)) + 1e-12
                score = mean_d / se_d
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


def eq14_acyclic_orient(
    x: np.ndarray,
    graph: np.ndarray,
    lam_c: float = 0.05,
    hsic_ref: float = 0.01,
    k_folds: int = 5,
    use_gmm: bool = True,
    hidden: int = 16,
    n_components: int = 3,
    steps: int = 120,
    margin: float = 0.005,
    max_passes: int = 2,
    seed: int = 0,
    cache: Optional[Dict[Tuple[int, Tuple[int, ...]], Tuple[np.ndarray, np.ndarray]]] = None,
) -> np.ndarray:
    """Refine locally reversed edges on a DAG using Eq.(14)'s OOF NLL + local HSIC.

    Reverses u -> v to v -> u only if acyclicity is strictly preserved and the
    two-endpoint Eq.(14) objective decreases by at least `margin`.
    """
    n, d = x.shape
    if n < 2 * k_folds:
        return np.asarray(graph, dtype=np.float64).copy()

    x_np = np.asarray(x, dtype=np.float64)
    x_t = torch.as_tensor(x_np, dtype=torch.float64)
    folds = _make_folds(n, k_folds, seed)
    if cache is None:
        cache = {}

    # Cap HSIC subsample to 512 rows for O(1) cost when n is large (e.g. 3000)
    if n > 512:
        hsic_idx = np.random.default_rng(seed + 1337).choice(n, size=512, replace=False)
    else:
        hsic_idx = np.arange(n)

    def node_score(target: int, pa_list: List[int]) -> float:
        key = (target, tuple(sorted(pa_list)))
        if key not in cache:
            cache[key] = _cv_node_oof_eval(
                x_t, target, list(key[1]), folds,
                hidden=hidden, n_components=n_components,
                steps=steps, use_gmm=use_gmm, seed=seed,
            )
        ll, res = cache[key]
        score = float(-ll.mean())
        if lam_c > 0.0 and key[1]:
            h_val = _unbiased_hsic_1d_vec(res[hsic_idx], x_np[np.ix_(hsic_idx, list(key[1]))])
            score += (lam_c / max(hsic_ref, 1e-12)) * h_val
        return score

    g = np.asarray(graph, dtype=np.float64).copy()
    for _ in range(max_passes):
        changed = False
        edges = [(int(u), int(v)) for u, v in np.argwhere(g > 0)]
        for u, v in edges:
            if g[u, v] <= 0:
                continue
            # Check acyclicity: reversing u -> v creates a cycle iff another path u ~> v exists
            g[u, v] = 0.0
            would_cycle = _has_directed_path(g, u, v)
            g[u, v] = 1.0
            if would_cycle:
                continue

            pa_u = [int(i) for i in np.nonzero(g[:, u] > 0)[0]]
            pa_v = [int(i) for i in np.nonzero(g[:, v] > 0)[0]]
            s_curr = node_score(u, pa_u) + node_score(v, pa_v)
            pa_u_flip = pa_u + [v]
            pa_v_flip = [i for i in pa_v if i != u]
            s_flip = node_score(u, pa_u_flip) + node_score(v, pa_v_flip)

            if s_curr - s_flip > margin:
                g[u, v] = 0.0
                g[v, u] = 1.0
                changed = True
        if not changed:
            break
    return g


def _topological_order_dag(g: np.ndarray) -> List[int]:
    """Kahn topological order of an acyclic adjacency matrix."""
    d = g.shape[0]
    indeg = (g > 0).sum(axis=0).astype(int)
    ready = [i for i in range(d) if indeg[i] == 0]
    order: List[int] = []
    while ready:
        cur = ready.pop(0)
        order.append(cur)
        for nxt in np.nonzero(g[cur] > 0)[0]:
            nxt_i = int(nxt)
            indeg[nxt_i] -= 1
            if indeg[nxt_i] == 0:
                ready.append(nxt_i)
    return order


def cv_forward_recover(
    x: np.ndarray,
    graph: np.ndarray,
    rho: Optional[np.ndarray] = None,
    c_mask: Optional[np.ndarray] = None,
    k_folds: int = 5,
    threshold: float = 3.5,
    top_k_pred: int = 5,
    max_add_per_node: int = 2,
    use_gmm: bool = True,
    hidden: int = 16,
    n_components: int = 3,
    steps: int = 120,
    seed: int = 0,
    cache: Optional[Dict[Tuple[int, Tuple[int, ...]], Tuple[np.ndarray, np.ndarray]]] = None,
) -> np.ndarray:
    """Forward-recover missed true parents strictly within a DAG topological order.

    For each node j, inspects the top-k predecessors (ordered before j in the
    current DAG/ordering, optionally restricted to c_mask) most correlated with
    node j's current OOF residual, adding a parent only if it passes a strict
    K-fold OOF Vuong t-test (>= threshold) and never introduces a cycle.
    """
    n, d = x.shape
    if n < 2 * k_folds or threshold <= 0.0:
        return np.asarray(graph, dtype=np.float64).copy()

    x_np = np.asarray(x, dtype=np.float64)
    x_t = torch.as_tensor(x_np, dtype=torch.float64)
    folds = _make_folds(n, k_folds, seed)
    if cache is None:
        cache = {}

    def get_eval(target: int, pa_list: List[int]) -> Tuple[np.ndarray, np.ndarray]:
        key = (target, tuple(sorted(pa_list)))
        if key not in cache:
            cache[key] = _cv_node_oof_eval(
                x_t, target, list(key[1]), folds,
                hidden=hidden, n_components=n_components,
                steps=steps, use_gmm=use_gmm, seed=seed,
            )
        return cache[key]

    g = np.asarray(graph, dtype=np.float64).copy()
    # Derive a valid topological order consistent with the current DAG g
    # (tie-breaking by descending rho if provided).
    indeg = (g > 0).sum(axis=0).astype(int)
    remaining = set(range(d))
    topo: List[int] = []
    while remaining:
        ready = [i for i in remaining if indeg[i] == 0]
        if not ready:
            break
        if rho is not None:
            ready.sort(key=lambda idx: (-float(rho[idx]), idx))
        else:
            ready.sort()
        pick = ready[0]
        topo.append(pick)
        remaining.discard(pick)
        for nxt in np.nonzero(g[pick] > 0)[0]:
            indeg[int(nxt)] -= 1
    if len(topo) != d:
        return g

    pos = np.empty(d, dtype=np.int64)
    for rank, node in enumerate(topo):
        pos[node] = rank

    # Pre-standardize columns for fast residual correlation ranking
    x_std = (x_np - x_np.mean(axis=0, keepdims=True)) / (x_np.std(axis=0, keepdims=True) + 1e-12)

    for j in topo:
        parents = [int(i) for i in np.nonzero(g[:, j] > 0)[0]]
        pa_set = set(parents)
        preds = [i for i in range(d) if pos[i] < pos[j] and i not in pa_set]
        if c_mask is not None:
            preds = [i for i in preds if c_mask[i, j] > 0]
        if not preds:
            continue

        base_ll, base_res = get_eval(j, parents)
        for _ in range(max_add_per_node):
            r_std = (base_res - base_res.mean()) / (base_res.std() + 1e-12)
            # Rank candidate predecessors by |Pearson| + |Pearson on squared| to catch nonlinear ties
            r2 = base_res ** 2
            r2_std = (r2 - r2.mean()) / (r2.std() + 1e-12)
            c1 = np.abs(x_std[:, preds].T @ r_std) / n
            c2 = np.abs(x_std[:, preds].T @ r2_std) / n
            scores_corr = np.maximum(c1, c2)
            top_idx = np.argsort(-scores_corr)[:min(top_k_pred, len(preds))]

            best_cand: Optional[int] = None
            best_t = threshold
            best_eval = None
            for idx_c in top_idx:
                cand = preds[int(idx_c)]
                new_pa = parents + [cand]
                cand_ll, cand_res = get_eval(j, new_pa)
                diff = cand_ll - base_ll
                mean_d = float(diff.mean())
                se_d = float(diff.std(ddof=1) / np.sqrt(n)) + 1e-12
                t_val = mean_d / se_d
                if t_val > best_t:
                    best_t = t_val
                    best_cand = cand
                    best_eval = (cand_ll, cand_res)

            if best_cand is not None and best_eval is not None:
                g[best_cand, j] = 1.0
                parents.append(best_cand)
                preds.remove(best_cand)
                base_ll, base_res = best_eval
                if not preds:
                    break
            else:
                break
    return g


def eq14_oof_graph_score(
    x: np.ndarray,
    graph: np.ndarray,
    lam_s: float = 0.02,
    lam_c: float = 0.05,
    hsic_ref: float = 0.01,
    k_folds: int = 5,
    use_gmm: bool = True,
    hidden: int = 16,
    n_components: int = 3,
    steps: int = 120,
    seed: int = 0,
    cache: Optional[Dict[Tuple[int, Tuple[int, ...]], Tuple[np.ndarray, np.ndarray]]] = None,
) -> float:
    """Unsupervised Eq.(14) out-of-fold objective sum_j [-OOF_LL_j + lam_s|Pa(j)| + lam_c HSIC_u]."""
    n, d = x.shape
    x_np = np.asarray(x, dtype=np.float64)
    x_t = torch.as_tensor(x_np, dtype=torch.float64)
    folds = _make_folds(n, k_folds, seed)
    if cache is None:
        cache = {}
    if n > 512:
        hsic_idx = np.random.default_rng(seed + 1337).choice(n, size=512, replace=False)
    else:
        hsic_idx = np.arange(n)

    total = 0.0
    for j in range(d):
        pa = tuple(sorted(int(i) for i in np.nonzero(graph[:, j] > 0)[0]))
        key = (j, pa)
        if key not in cache:
            cache[key] = _cv_node_oof_eval(
                x_t, j, list(pa), folds,
                hidden=hidden, n_components=n_components,
                steps=steps, use_gmm=use_gmm, seed=seed,
            )
        ll, res = cache[key]
        total += float(-ll.mean()) + lam_s * len(pa)
        if lam_c > 0.0 and pa:
            h_val = _unbiased_hsic_1d_vec(res[hsic_idx], x_np[np.ix_(hsic_idx, list(pa))])
            total += (lam_c / max(hsic_ref, 1e-12)) * h_val
    return float(total)
