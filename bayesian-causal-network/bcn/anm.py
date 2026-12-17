"""Neural additive noise model for BCN: Eq.8 residuals, Eq.9 GMM constraints, Eq.10 NLL.

Each node owns a single-hidden-layer MLP that predicts the node from its parents,
with the parent set supplied by a graph mask. The residual is then modelled by a
K-component one-dimensional Gaussian mixture, which lets the noise be skewed,
heavy-tailed or multi-modal instead of forcing a Gaussian assumption.

Eq.9 imposes three normalisations that keep the density well behaved: the mixture
weights are a softmax, the standard deviations have a positive floor, and the
mixture mean is re-centred to zero so that the MLP keeps the intercept and the
GMM does not compete with it.
"""

from __future__ import annotations

from typing import Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class MaskedMLP(nn.Module):
    """Single-hidden-layer regressor applied to masked inputs.

    The mask selects the parent columns of the target node, so the same module
    shape serves every node of a candidate graph. This class is the reference
    implementation; NeuralANM holds all nodes in one batched module instead,
    and the two are checked against each other in the unit tests.
    """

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
    """The regressors of all nodes held in one batched module.

    Node j predicts its value from the masked parent columns. All d nodes are
    evaluated in a single set of matrix products, which removes the per-node
    Python overhead that dominates the runtime once d grows past a few tens.

    The weights are stored as w1[j, i, h], the first-layer weight of node j for
    input variable i, so the layout matches the per-node reference module.
    """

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
        """Predict every node from its parents.

        Args:
            x: observations of shape (m, d).
            graph: adjacency of shape (d, d) with graph[i, j] = 1 meaning i -> j.

        Returns:
            tensor of shape (m, d) with the prediction of every node.
        """
        # The parent mask zeroes the first-layer weights of the non-parents,
        # which is equivalent to zeroing the corresponding input columns.
        w1 = self.w1 * graph.t().unsqueeze(-1)
        pre = torch.tanh(torch.einsum("mi,jih->mjh", x, w1) + self.b1)
        out = torch.einsum("mjh,jh->mj", pre, self.w2) + self.b2
        if self.w_lin is not None:
            w_lin = self.w_lin * graph.t()
            out = out + torch.einsum("mi,ji->mj", x, w_lin)
        return out

    def forward_node(self, x: torch.Tensor, graph: torch.Tensor, j: int) -> torch.Tensor:
        """Predict a single node from its parents.

        Used where the nodes have to be evaluated one at a time, for instance
        when sampling an interventional distribution along a topological order.

        Args:
            x: observations of shape (m, d).
            graph: adjacency of shape (d, d) with graph[i, j] = 1 meaning i -> j.
            j: index of the node to predict.

        Returns:
            tensor of shape (m,).
        """
        w1 = self.w1[j] * graph[:, j].unsqueeze(-1)
        pre = torch.tanh(x @ w1 + self.b1[j])
        out = pre @ self.w2[j] + self.b2[j]
        if self.w_lin is not None:
            out = out + x @ (self.w_lin[j] * graph[:, j])
        return out

    def parent_group_norms(self, mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """L2 norm of each (parent i -> target j) input weight group, shape (d, d).

        Entry [j, i] is the group norm of parent i inside node j's regressor.
        When mask (adjacency shape (d, d) with mask[i, j] = 1 for i -> j) is
        provided, non-candidate entries are zeroed out.
        """
        sq = (self.w1 ** 2).sum(dim=-1)
        if self.w_lin is not None:
            sq = sq + self.w_lin ** 2
        norms = torch.sqrt(sq + 1e-12)
        if mask is not None:
            norms = norms * mask.t()
        return norms


class GMMHead(nn.Module):
    """K-component one-dimensional Gaussian mixture over the residuals.

    Eq.9: w = softmax(a), sigma = sigma_min + softplus(s), and the mixture mean
    is shifted so that sum_k w_k mu_k = 0.
    """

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
        """Normalised mixture weights, one row per node."""
        return torch.softmax(self.raw_weight, dim=-1)

    def scales(self) -> torch.Tensor:
        """Standard deviations with the positive floor of Eq.9."""
        return self.sigma_min + F.softplus(self.raw_scale)

    def means(self) -> torch.Tensor:
        """Mixture means re-centred to zero mean under the mixture weights."""
        w = self.weights()
        mu = self.raw_mean
        centre = (w * mu).sum(dim=-1, keepdim=True)
        return mu - centre

    def log_prob(self, residuals: torch.Tensor) -> torch.Tensor:
        """Log density of each residual under its mixture.

        Args:
            residuals: tensor of shape (m, d) holding the residual of every node.

        Returns:
            tensor of shape (m, d) with the log density per sample and node.
        """
        w = self.weights()
        mu = self.means()
        sigma = self.scales()

        # residuals: (m, d) -> (m, d, 1) against component params (d, k)
        diff = residuals.unsqueeze(-1) - mu.unsqueeze(0)
        var = (sigma ** 2).unsqueeze(0)
        log_comp = -0.5 * (diff ** 2) / var - torch.log(sigma).unsqueeze(0) \
            - 0.5 * np.log(2.0 * np.pi)
        log_mix = torch.log(w).unsqueeze(0) + log_comp
        return torch.logsumexp(log_mix, dim=-1)

    def nll(self, residuals: torch.Tensor) -> torch.Tensor:
        """Mean negative log density per node, as in Eq.10."""
        return -self.log_prob(residuals).mean(dim=0)


class NeuralANM(nn.Module):
    """The CPD parameters of BCN: one masked MLP and one GMM per node.

    The regressors are held in a single batched module, so all nodes are
    evaluated at once; the GMM head is already batched over the nodes.
    """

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
        """Regression predictions f_theta_j of every node, shape (m, d)."""
        return self.mlp(x, graph)

    def residuals(self, x: torch.Tensor, graph: torch.Tensor) -> torch.Tensor:
        """Residuals of Eq.8: eps_j = x_j - f_theta_j(G_:j * x).

        Args:
            x: observations of shape (m, d).
            graph: adjacency of shape (d, d) with graph[i, j] = 1 meaning i -> j.

        Returns:
            residuals of shape (m, d).
        """
        return x - self.predictions(x, graph)

    def nll(self, x: torch.Tensor, graph: torch.Tensor) -> torch.Tensor:
        """Per-node negative log likelihood of Eq.10."""
        return self.gmm.nll(self.residuals(x, graph))

    def total_nll(self, x: torch.Tensor, graph: torch.Tensor) -> torch.Tensor:
        """Scalar negative log likelihood summed over nodes."""
        return self.nll(x, graph).sum()

    def nll_from_residuals(self, residuals: torch.Tensor) -> torch.Tensor:
        """Per-node negative log likelihood from already computed residuals."""
        return self.gmm.nll(residuals)


def gaussian_mle_nll_per_node(residuals: torch.Tensor) -> torch.Tensor:
    """Per-node Gaussian MLE NLL from precomputed residuals, shape (d,)."""
    var = residuals.var(dim=0, unbiased=False).clamp_min(1e-12)
    return 0.5 * (torch.log(2.0 * np.pi * var) + residuals.pow(2).mean(dim=0) / var)


def gaussian_mle_nll(x: torch.Tensor, graph: torch.Tensor, anm: NeuralANM) -> torch.Tensor:
    """Gaussian MLE proxy for Eq.10, used by the ablation variant that replaces the GMM.

    The residuals follow a single zero-mean Gaussian with variance estimated from
    the sample, which is the standard linear-Gaussian assumption.
    """
    resid = anm.residuals(x, graph)
    return gaussian_mle_nll_per_node(resid).sum()
