r"""Neural additive noise model for BCN: Eq.(8)-(10) residuals, GMM constraints, NLL.

Contains:
  * `ContinuousBCN`: float32 coupled continuous-weight Neural ANM + K-GMM used in
    Stage 2, where structural adjacency W_{ij}(theta) = C_{ij} sqrt(||w1_{j,i}||_2^2
    + w_lin_{j,i}^2) is induced directly by the first-layer and linear-skip weights.
  * `NeuralANM` (`BatchedMaskedMLP` + `GMMHead`): float64 fixed-graph Neural ANM
    used for Stage 3 residual-scale-matched warm-start calibration, shared CPD
    fitting (`bcn/cpd.py`), and do-intervention inference (`bcn/intervene.py`).
  * `MaskedMLP`: per-node reference module verified against `BatchedMaskedMLP`.
"""

from __future__ import annotations

import math
from typing import Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class MaskedMLP(nn.Module):
    """Single-hidden-layer regressor applied to masked inputs (reference module)."""

    def __init__(self, d: int, hidden: int, seed: int) -> None:
        super().__init__()
        gen = torch.Generator().manual_seed(seed)
        self.fc1 = nn.Linear(d, hidden, dtype=torch.float64)
        self.fc2 = nn.Linear(hidden, 1, dtype=torch.float64)
        with torch.no_grad():
            for layer in (self.fc1, self.fc2):
                bound = 1.0 / np.sqrt(layer.in_features)
                layer.weight.uniform_(-bound, bound, generator=gen)
                layer.bias.uniform_(-bound, bound, generator=gen)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(torch.tanh(self.fc1(x))).squeeze(-1)


class BatchedMaskedMLP(nn.Module):
    """All d node regressors held in one batched float64 module."""

    def __init__(self, d: int, hidden: int, seed: int, use_skip: bool = False) -> None:
        super().__init__()
        self.d = d
        self.hidden = hidden
        self.use_skip = use_skip
        gen = torch.Generator().manual_seed(seed)
        bound1 = 1.0 / np.sqrt(d)
        bound2 = 1.0 / np.sqrt(hidden)
        self.w1 = nn.Parameter(torch.empty(d, d, hidden, dtype=torch.float64))
        self.b1 = nn.Parameter(torch.empty(d, hidden, dtype=torch.float64))
        self.w2 = nn.Parameter(torch.empty(d, hidden, dtype=torch.float64))
        self.b2 = nn.Parameter(torch.empty(d, dtype=torch.float64))
        if use_skip:
            self.w_lin = nn.Parameter(torch.empty(d, d, dtype=torch.float64))
        else:
            self.register_parameter("w_lin", None)
        with torch.no_grad():
            self.w1.uniform_(-bound1, bound1, generator=gen)
            self.b1.uniform_(-bound1, bound1, generator=gen)
            self.w2.uniform_(-bound2, bound2, generator=gen)
            self.b2.uniform_(-bound2, bound2, generator=gen)
            if use_skip:
                self.w_lin.uniform_(-bound1, bound1, generator=gen)

    def forward(self, x: torch.Tensor, graph: torch.Tensor) -> torch.Tensor:
        w1 = self.w1 * graph.t().unsqueeze(-1)
        pre = torch.tanh(torch.einsum("mi,jih->mjh", x, w1) + self.b1)
        out = torch.einsum("mjh,jh->mj", pre, self.w2) + self.b2
        if self.w_lin is not None:
            w_lin = self.w_lin * graph.t()
            out = out + torch.einsum("mi,ji->mj", x, w_lin)
        return out

    def forward_node(self, x: torch.Tensor, graph: torch.Tensor, j: int) -> torch.Tensor:
        w1 = self.w1[j] * graph[:, j].unsqueeze(-1)
        pre = torch.tanh(x @ w1 + self.b1[j])
        out = pre @ self.w2[j] + self.b2[j]
        if self.w_lin is not None:
            out = out + x @ (self.w_lin[j] * graph[:, j])
        return out

    def parent_group_norms(self, mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        sq = (self.w1 ** 2).sum(dim=-1)
        if self.w_lin is not None:
            sq = sq + self.w_lin ** 2
        norms = torch.sqrt(sq + 1e-12)
        if mask is not None:
            norms = norms * mask.t()
        return norms


class GMMHead(nn.Module):
    """K-component 1D Gaussian mixture over node residuals (Eq. 9-10)."""

    def __init__(self, d: int, n_components: int, sigma_min: float, seed: int) -> None:
        super().__init__()
        gen = torch.Generator().manual_seed(seed)
        self.d = d
        self.k = n_components
        self.sigma_min = sigma_min
        self.raw_weight = nn.Parameter(torch.zeros(d, n_components, dtype=torch.float64))
        self.raw_scale = nn.Parameter(torch.zeros(d, n_components, dtype=torch.float64))
        self.raw_mean = nn.Parameter(torch.zeros(d, n_components, dtype=torch.float64))
        with torch.no_grad():
            self.raw_weight.uniform_(-0.1, 0.1, generator=gen)
            self.raw_mean.uniform_(-0.1, 0.1, generator=gen)

    def weights(self) -> torch.Tensor:
        return torch.softmax(self.raw_weight, dim=-1)

    def scales(self) -> torch.Tensor:
        return self.sigma_min + F.softplus(self.raw_scale)

    def means(self) -> torch.Tensor:
        w = self.weights()
        mu = self.raw_mean
        return mu - (w * mu).sum(dim=-1, keepdim=True)

    def log_prob(self, residuals: torch.Tensor) -> torch.Tensor:
        w = self.weights()
        mu = self.means()
        sigma = self.scales()
        diff = residuals.unsqueeze(-1) - mu.unsqueeze(0)
        var = (sigma ** 2).unsqueeze(0)
        log_comp = (
            -0.5 * (diff ** 2) / var
            - torch.log(sigma).unsqueeze(0)
            - 0.5 * math.log(2.0 * math.pi)
        )
        log_mix = torch.log(w).unsqueeze(0) + log_comp
        return torch.logsumexp(log_mix, dim=-1)

    def nll(self, residuals: torch.Tensor) -> torch.Tensor:
        return -self.log_prob(residuals).mean(dim=0)


class NeuralANM(nn.Module):
    """Fixed-graph Neural ANM + K-GMM (float64) for calibration & intervention."""

    def __init__(
        self,
        d: int,
        hidden: int = 32,
        n_components: int = 3,
        sigma_min: float = 1e-3,
        seed: int = 0,
        use_skip: bool = False,
    ) -> None:
        super().__init__()
        self.d = d
        self.hidden = hidden
        self.use_skip = use_skip
        self.mlp = BatchedMaskedMLP(d, hidden, seed + 1000, use_skip=use_skip)
        self.gmm = GMMHead(d, n_components, sigma_min, seed + 7919)

    def predictions(self, x: torch.Tensor, graph: torch.Tensor) -> torch.Tensor:
        return self.mlp(x, graph)

    def residuals(self, x: torch.Tensor, graph: torch.Tensor) -> torch.Tensor:
        return x - self.predictions(x, graph)

    def nll(self, x: torch.Tensor, graph: torch.Tensor) -> torch.Tensor:
        return self.gmm.nll(self.residuals(x, graph))

    def total_nll(self, x: torch.Tensor, graph: torch.Tensor) -> torch.Tensor:
        return self.nll(x, graph).sum()

    def nll_from_residuals(self, residuals: torch.Tensor) -> torch.Tensor:
        return self.gmm.nll(residuals)


class ContinuousBCN(nn.Module):
    """Stage-2 coupled continuous-weight Neural ANM + K-GMM (float32).

    The weighted adjacency matrix is induced directly from the parent-input
    weight groups masked by the Stage-1 symmetric candidate matrix C:

        W_{ij}(theta) = C_{ij} * sqrt(||w1_{j, i}||_2^2 + w_lin_{j, i}^2 + eps)

    enabling end-to-end exact gradient flow through the M-matrix log-det
    acyclicity barrier, GMM negative log-likelihood, and pairwise gated HSIC_u.
    """

    def __init__(
        self,
        d: int,
        c_mask: np.ndarray,
        hidden: int = 32,
        n_components: int = 3,
        sigma_min: float = 0.05,
        seed: int = 0,
    ) -> None:
        super().__init__()
        self.d = d
        self.hidden = hidden
        self.k = n_components
        self.sigma_min = sigma_min
        self.register_buffer("c_mask", torch.as_tensor(c_mask, dtype=torch.float32))

        gen = torch.Generator().manual_seed(seed)
        b2_lim = 1.0 / math.sqrt(hidden)
        self.w1 = nn.Parameter(
            torch.empty(d, d, hidden, dtype=torch.float32).uniform_(-0.02, 0.02, generator=gen)
        )
        self.b1 = nn.Parameter(torch.zeros(d, hidden, dtype=torch.float32))
        self.w2 = nn.Parameter(
            torch.empty(d, hidden, dtype=torch.float32).uniform_(-b2_lim, b2_lim, generator=gen)
        )
        self.b2 = nn.Parameter(torch.zeros(d, dtype=torch.float32))
        self.w_lin = nn.Parameter(
            torch.empty(d, d, dtype=torch.float32).uniform_(-0.02, 0.02, generator=gen)
        )

        self.raw_w = nn.Parameter(torch.zeros(d, n_components, dtype=torch.float32))
        self.raw_s = nn.Parameter(torch.zeros(d, n_components, dtype=torch.float32))
        self.raw_m = nn.Parameter(
            torch.empty(d, n_components, dtype=torch.float32).uniform_(-0.1, 0.1, generator=gen)
        )

    def adjacency(self) -> torch.Tensor:
        """Continuous weighted adjacency W(theta) of shape (d, d) supported on C."""
        w1_m = self.w1 * self.c_mask.t().unsqueeze(-1)
        wlin_m = self.w_lin * self.c_mask.t()
        sq = (w1_m ** 2).sum(dim=-1) + (wlin_m ** 2)
        return torch.sqrt(sq + 1e-12).t() * self.c_mask

    def residuals(self, x: torch.Tensor) -> torch.Tensor:
        """Residuals eps = x - f_theta(x) masked by C."""
        w1_m = self.w1 * self.c_mask.t().unsqueeze(-1)
        wlin_m = self.w_lin * self.c_mask.t()
        pre = torch.tanh(torch.einsum("ni,jih->njh", x, w1_m) + self.b1)
        pred = torch.einsum("njh,jh->nj", pre, self.w2) + self.b2 + x @ wlin_m.t()
        return x - pred

    def gmm_nll(self, resid: torch.Tensor) -> torch.Tensor:
        """Per-node K-GMM negative log-likelihood (Eq. 10), shape (d,)."""
        w = torch.softmax(self.raw_w, dim=-1)
        sig = self.sigma_min + F.softplus(self.raw_s)
        mu = self.raw_m - (w * self.raw_m).sum(dim=-1, keepdim=True)
        diff = resid.unsqueeze(-1) - mu.unsqueeze(0)
        lp = (
            -0.5 * (diff ** 2) / (sig.unsqueeze(0) ** 2)
            - torch.log(sig).unsqueeze(0)
            - 0.5 * math.log(2.0 * math.pi)
        )
        return -torch.logsumexp(torch.log(w).unsqueeze(0) + lp, dim=-1).mean(dim=0)

    def gauss_nll(self, resid: torch.Tensor) -> torch.Tensor:
        """Per-node Gaussian MLE NLL proxy (for BCN-Gauss ablation), shape (d,)."""
        var = resid.var(dim=0, unbiased=False).clamp_min(self.sigma_min ** 2)
        return 0.5 * (torch.log(2.0 * math.pi * var) + (resid ** 2).mean(dim=0) / var)

    def to_neural_anm(
        self,
        graph_star: np.ndarray,
        w_stage2: np.ndarray,
        x_fit: np.ndarray,
        sigma_min: float = 1e-3,
        seed: int = 0,
    ) -> NeuralANM:
        """Transfer Stage-2 mechanisms into float64 NeuralANM with residual-scale-matched GMM.

        Edges already active in Stage 2 inherit their jointly learned MLP and
        linear-skip weights; any edge newly oriented during Stage 3 keeps fresh
        initialisation, and GMM scales are matched to initial residual std under
        graph_star to prevent step-1 Adam variance spikes.
        """
        anm = NeuralANM(
            d=self.d,
            hidden=self.hidden,
            n_components=self.k,
            sigma_min=sigma_min,
            seed=seed,
            use_skip=True,
        )
        x_64 = torch.as_tensor(np.asarray(x_fit, dtype=np.float64), dtype=torch.float64)
        g_64 = torch.as_tensor(np.asarray(graph_star, dtype=np.float64), dtype=torch.float64)
        with torch.no_grad():
            active = torch.as_tensor((w_stage2 > 0.05) & (graph_star > 0), dtype=torch.bool)
            anm.mlp.w1.copy_(
                torch.where(active.t().unsqueeze(-1), self.w1.detach().to(torch.float64), anm.mlp.w1)
            )
            anm.mlp.w_lin.copy_(
                torch.where(active.t(), self.w_lin.detach().to(torch.float64), anm.mlp.w_lin)
            )
            anm.mlp.b1.copy_(self.b1.detach().to(torch.float64))
            anm.mlp.w2.copy_(self.w2.detach().to(torch.float64))
            anm.mlp.b2.copy_(self.b2.detach().to(torch.float64))
            anm.gmm.raw_weight.copy_(self.raw_w.detach().to(torch.float64))
            anm.gmm.raw_mean.copy_(self.raw_m.detach().to(torch.float64))

            r0 = anm.residuals(x_64, g_64)
            r_std = r0.std(dim=0, unbiased=False).clamp(min=0.05, max=2.0)
            raw_s0 = torch.log(torch.expm1((r_std - sigma_min).clamp_min(1e-3)))
            anm.gmm.raw_scale.copy_(raw_s0.unsqueeze(1).expand(-1, self.k))
        return anm


def gaussian_mle_nll_per_node(residuals: torch.Tensor) -> torch.Tensor:
    """Per-node Gaussian MLE NLL from precomputed residuals, shape (d,)."""
    var = residuals.var(dim=0, unbiased=False).clamp_min(1e-12)
    return 0.5 * (torch.log(2.0 * np.pi * var) + residuals.pow(2).mean(dim=0) / var)


def gaussian_mle_nll(x: torch.Tensor, graph: torch.Tensor, anm: NeuralANM) -> torch.Tensor:
    """Scalar Gaussian MLE NLL summed over nodes."""
    return gaussian_mle_nll_per_node(anm.residuals(x, graph)).sum()
