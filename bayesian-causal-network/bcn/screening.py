"""Sparse screening for BCN: Eq.2 group-lasso local regression, Eq.3 symmetric mask C.

Each target variable X_j gets a single-hidden-layer MLP g_j regressing X_j on the
remaining variables. Group Lasso is applied to the first-layer input weight
groups, so variables that carry no predictive contribution are shrunk to zero as
a whole group. The resulting weight-group norms are thresholded at gamma to form
the initial screen S, which is then symmetrised into the sampling mask C.

The symmetrisation matters: local regression measures statistical predictability,
which may be asymmetric between a true direction and its reverse under noise or
strong nonlinearity. Symmetricising keeps both candidate directions alive and
leaves the orientation decision to the downstream causal constraint.
"""

from __future__ import annotations

from typing import List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn


class _GroupLassoMLP(nn.Module):
    """Single-hidden-layer regressor with a group-lasso penalty on first-layer input weights."""

    def __init__(self, d: int, hidden: int, seed: int, use_skip: bool = False) -> None:
        super().__init__()
        self.use_skip = use_skip
        gen = torch.Generator().manual_seed(seed)
        self.fc1 = nn.Linear(d, hidden, dtype=torch.float64)
        self.fc2 = nn.Linear(hidden, 1, dtype=torch.float64)
        if use_skip:
            self.skip = nn.Linear(d, 1, bias=False, dtype=torch.float64)
        else:
            self.skip = None
        with torch.no_grad():
            for layer in (self.fc1, self.fc2):
                bound = 1.0 / np.sqrt(layer.in_features)
                layer.weight.uniform_(-bound, bound, generator=gen)
                layer.bias.uniform_(-bound, bound, generator=gen)
            if self.skip is not None:
                bound = 1.0 / np.sqrt(d)
                self.skip.weight.uniform_(-bound, bound, generator=gen)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.fc2(torch.tanh(self.fc1(x))).squeeze(-1)
        if self.skip is not None:
            out = out + self.skip(x).squeeze(-1)
        return out

    def group_norms(self) -> torch.Tensor:
        """L2 norm of the first-layer weight group of each input variable.

        fc1.weight has shape (hidden, d_input), so the groups of one input
        variable are the rows across the hidden units and the norm runs over
        that axis. When a linear skip is enabled, its scalar weight joins the
        same variable's group vector.
        """
        if self.skip is None:
            return self.fc1.weight.norm(dim=0)
        sq = (self.fc1.weight ** 2).sum(dim=0) + self.skip.weight.squeeze(0) ** 2
        return torch.sqrt(sq + 1e-12)


def _fit_one_target(
    x: torch.Tensor,
    target: int,
    lam_g: float,
    hidden: int,
    steps: int,
    lr: float,
    seed: int,
    fc2_l2: float = 0.0,
    proximal: bool = False,
    cosine_lr: bool = False,
    use_skip: bool = False,
) -> Tuple[np.ndarray, float]:
    """Fit the local regressor for one target and return its weight-group norms.

    Eq.2: L_screen_j = (1/n) sum_s (x_js - g_j(x_-j)_s)^2 + lam_g sum_{i != j} ||w_ij||_2.
    The target column is masked out of the input so that g_j only sees X_-j.

    The regression term and the group penalty live on different scales, the
    former being a mean squared error and the latter a sum of group norms, so the
    gradient is clipped to keep the optimiser stable across the two parts.
    """
    n, d = x.shape
    keep = [i for i in range(d) if i != target]
    x_in = x[:, keep]
    y = x[:, target]

    model = _GroupLassoMLP(len(keep), hidden, seed + target, use_skip=use_skip)
    opt = torch.optim.Adam(model.parameters(), lr=lr)

    if proximal:
        for step in range(steps):
            # Cosine LR decay from lr to 0.1 * lr so proximal shrinkage settles crisply.
            cur_lr = lr * (0.1 + 0.9 * 0.5 * (1.0 + np.cos(np.pi * step / max(steps - 1, 1))))
            for pg in opt.param_groups:
                pg["lr"] = cur_lr
            opt.zero_grad(set_to_none=True)
            pred = model(x_in)
            sq_err = ((pred - y) ** 2).mean()
            loss = sq_err
            if fc2_l2 > 0.0:
                loss = loss + fc2_l2 * (model.fc2.weight ** 2).sum()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            opt.step()
            # Exact proximal group soft-thresholding on first-layer input groups.
            with torch.no_grad():
                norms = model.fc1.weight.norm(dim=0).clamp_min(1e-12)
                shrink = (1.0 - (cur_lr * lam_g) / norms).clamp_min(0.0)
                model.fc1.weight.mul_(shrink.unsqueeze(0))
    else:
        for step in range(steps):
            if cosine_lr:
                cur_lr = lr * (0.05 + 0.95 * 0.5 * (1.0 + np.cos(np.pi * step / max(steps - 1, 1))))
                for pg in opt.param_groups:
                    pg["lr"] = cur_lr
            opt.zero_grad(set_to_none=True)
            pred = model(x_in)
            sq_err = ((pred - y) ** 2).mean()
            penalty = model.group_norms().sum()
            loss = sq_err + lam_g * penalty
            if fc2_l2 > 0.0:
                loss = loss + fc2_l2 * (model.fc2.weight ** 2).sum()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            opt.step()

    with torch.no_grad():
        norms = model.group_norms().cpu().numpy()
    if norms.shape[0] != len(keep):
        raise RuntimeError(
            f"group norms must be indexed by input variable, got {norms.shape[0]} "
            f"entries for {len(keep)} inputs")
    return norms, float(sq_err.detach())


def screen(
    x: np.ndarray,
    lam_g: float,
    gamma: float,
    hidden: int = 16,
    steps: int = 200,
    lr: float = 0.01,
    seed: int = 0,
    device: Optional[str] = None,
    quantile: Optional[float] = None,
    fc2_l2: float = 0.0,
    proximal: bool = False,
    cosine_lr: bool = False,
    use_skip: bool = False,
) -> Tuple[np.ndarray, np.ndarray]:
    """Run the per-target group-lasso screening and build the symmetric mask C.

    Args:
        x: observation matrix of shape (n, d).
        lam_g: group-lasso strength in Eq.2.
        gamma: weight-group norm threshold in Eq.3.
        hidden: hidden width of the local regressor.
        steps: optimisation steps per target regressor.
        lr: learning rate for the screening regressors.
        seed: base seed, offset per target so targets differ but stay reproducible.
        device: torch device, defaults to cpu.
        quantile: when given, the threshold is the given quantile of the weight
            group norms instead of the absolute value gamma. The absolute size
            of the norms grows with the number of variables, so a fixed gamma
            keeps a smaller share of the pairs as the dimension grows, while a
            quantile keeps the same share and therefore transfers between data
            sets of different size.
        fc2_l2: optional L2 regularisation on the output layer weights to stop
            the second layer from rescaling away the first-layer group penalty.
        proximal: when True, applies exact proximal group soft-thresholding with
            cosine LR decay so irrelevant input groups collapse cleanly to zero.

    Returns:
        (C, S): the symmetric sampling mask of shape (d, d) and the raw screen S.
    """
    x_t = torch.as_tensor(np.asarray(x, dtype=np.float64), dtype=torch.float64)
    if device is not None:
        x_t = x_t.to(device)

    d = x_t.shape[1]
    s = np.zeros((d, d), dtype=np.float64)
    all_norms: List[np.ndarray] = []

    for j in range(d):
        norms, _ = _fit_one_target(x_t, j, lam_g, hidden, steps, lr, seed,
                                   fc2_l2=fc2_l2, proximal=proximal,
                                   cosine_lr=cosine_lr, use_skip=use_skip)
        # The regressor for target j sees X_-j, so the group norms are indexed by
        # the remaining variables in their original order.
        keep = [i for i in range(d) if i != j]
        all_norms.append(norms)
        for pos, i in enumerate(keep):
            s[i, j] = norms[pos]

    if quantile is None:
        threshold = gamma
    else:
        pooled = np.concatenate(all_norms)
        threshold = float(np.quantile(pooled, quantile))

    for j in range(d):
        keep = [i for i in range(d) if i != j]
        for pos, i in enumerate(keep):
            s[i, j] = 1.0 if s[i, j] > threshold else 0.0

    c = np.maximum(s, s.T)
    np.fill_diagonal(c, 0.0)
    return c, s


def allowed_edges(c: np.ndarray) -> List[Tuple[int, int]]:
    """List the candidate directed edges of the mask C."""
    d = c.shape[0]
    return [(i, j) for i in range(d) for j in range(d) if c[i, j] > 0]
