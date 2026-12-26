r"""Sparse nonparametric screening for BCN v2: Eq.(2)-(3).

Trains a batched all-variable Group-Lasso MLP with parallel linear skip
connections under 2-fold cross-fitting, then evaluates scale- and
dimension-invariant held-out leave-one-input-out predictability gain:

    Delta R^2_{i -> j} = max(0, (MSE_{j, -i} - MSE_j) / Var(X_j))

across 100% of samples out-of-fold. Pairs exceeding threshold gamma in either
direction are retained symmetrically in the binary candidate mask C so causal
orientation is left intact for Stage 2 and Stage 3.
"""

from __future__ import annotations

import math
from typing import List, Tuple

import numpy as np
import torch


def compute_oof_delta_r2(
    x: np.ndarray,
    lam_g: float = 0.01,
    hidden: int = 32,
    steps: int = 250,
    lr: float = 0.02,
    seed: int = 0,
) -> np.ndarray:
    """Compute 2-fold cross-fitted out-of-fold Delta-R^2 matrix of shape (d, d).

    Entry [i, j] measures the held-out fraction of variance of X_j lost when
    input variable X_i is ablated from node j's Group-Lasso local regressor.
    Diagonal entries are strictly zero.
    """
    x_np = np.asarray(x, dtype=np.float32)
    n, d = x_np.shape
    if d < 2:
        return np.zeros((d, d), dtype=np.float64)

    rng = np.random.default_rng(seed + 123)
    perm = rng.permutation(n)
    half = max(1, n // 2)
    splits = [
        (perm[half:], perm[:half]),
        (perm[:half], perm[half:]),
    ]

    off = 1.0 - torch.eye(d, dtype=torch.float32)
    off3 = off.unsqueeze(-1)
    b1_lim = 1.0 / math.sqrt(max(d - 1, 1))
    b2_lim = 1.0 / math.sqrt(hidden)

    dr2_sum = np.zeros((d, d), dtype=np.float64)
    for fi, (tr_idx, va_idx) in enumerate(splits):
        x_tr = torch.as_tensor(x_np[tr_idx], dtype=torch.float32)
        x_va = torch.as_tensor(x_np[va_idx], dtype=torch.float32)
        gen = torch.Generator().manual_seed(seed + fi * 1009)

        w1 = torch.empty((d, d, hidden), dtype=torch.float32).uniform_(
            -b1_lim, b1_lim, generator=gen
        ).requires_grad_(True)
        b1 = torch.zeros((d, hidden), dtype=torch.float32, requires_grad=True)
        w2 = torch.empty((d, hidden), dtype=torch.float32).uniform_(
            -b2_lim, b2_lim, generator=gen
        ).requires_grad_(True)
        b2 = torch.zeros((d,), dtype=torch.float32, requires_grad=True)
        w_lin = torch.empty((d, d), dtype=torch.float32).uniform_(
            -b1_lim, b1_lim, generator=gen
        ).requires_grad_(True)

        opt = torch.optim.Adam([w1, b1, w2, b2, w_lin], lr=lr)
        for step in range(steps):
            cur_lr = lr * (
                0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * step / max(steps - 1, 1)))
            )
            for pg in opt.param_groups:
                pg["lr"] = cur_lr
            opt.zero_grad(set_to_none=True)
            w1_m = w1 * off3
            wlin_m = w_lin * off
            pre = torch.tanh(torch.einsum("ni,jih->njh", x_tr, w1_m) + b1)
            pred = torch.einsum("njh,jh->nj", pre, w2) + b2 + x_tr @ wlin_m.t()
            mse = ((pred - x_tr) ** 2).mean(dim=0).sum()
            g_norms = torch.sqrt((w1_m ** 2).sum(dim=-1) + wlin_m ** 2 + 1e-12)
            loss = mse + lam_g * g_norms.sum() + 0.05 * (w2 ** 2).sum()
            loss.backward()
            opt.step()

        with torch.no_grad():
            w1_m = w1 * off3
            wlin_m = w_lin * off
            lin_act = torch.einsum("ni,jih->njh", x_va, w1_m) + b1
            lin_skip = x_va @ wlin_m.t() + b2
            pred_full = torch.einsum("njh,jh->nj", torch.tanh(lin_act), w2) + lin_skip
            mse_full = ((pred_full - x_va) ** 2).mean(dim=0)
            var_x = x_va.var(dim=0, unbiased=False).clamp_min(1e-6)
            dr2 = torch.zeros((d, d), dtype=torch.float32)
            for i in range(d):
                xi = x_va[:, i : i + 1]
                sub_act = lin_act - xi.unsqueeze(-1) * w1_m[:, i, :].unsqueeze(0)
                sub_skip = lin_skip - xi * wlin_m[:, i].unsqueeze(0)
                pred_sub = torch.einsum("njh,jh->nj", torch.tanh(sub_act), w2) + sub_skip
                mse_sub = ((pred_sub - x_va) ** 2).mean(dim=0)
                dr2[i] = ((mse_sub - mse_full) / var_x).clamp_min(0.0)
            dr2.fill_diagonal_(0.0)
            dr2_sum += 0.5 * dr2.numpy().astype(np.float64)

    np.fill_diagonal(dr2_sum, 0.0)
    return dr2_sum


def screen(
    x: np.ndarray,
    lam_g: float = 0.01,
    gamma: float = 0.003,
    hidden: int = 32,
    steps: int = 250,
    lr: float = 0.02,
    seed: int = 0,
) -> Tuple[np.ndarray, np.ndarray]:
    """Run 2-fold OOF Group-Lasso Delta-R^2 screening and return symmetric mask (C, S).

    Args:
        x: observation matrix of shape (n, d).
        lam_g: Group-Lasso regularisation weight in Eq.(2).
        gamma: held-out Delta-R^2 screening threshold in Eq.(3).
        hidden: hidden width of the local screening MLP.
        steps: optimisation steps per fold.
        lr: initial learning rate (cosine-decayed to 0.05 * lr).
        seed: random seed.

    Returns:
        (C, S): binary symmetric candidate mask C and directional screen S, both (d, d).
    """
    dr2 = compute_oof_delta_r2(
        x, lam_g=lam_g, hidden=hidden, steps=steps, lr=lr, seed=seed
    )
    s = (dr2 > gamma).astype(np.float64)
    np.fill_diagonal(s, 0.0)
    c = np.maximum(s, s.T)
    np.fill_diagonal(c, 0.0)
    return c, s


def allowed_edges(c: np.ndarray) -> List[Tuple[int, int]]:
    """List the candidate directed edges admitted by mask C."""
    d = c.shape[0]
    return [(i, j) for i in range(d) for j in range(d) if c[i, j] > 0]
