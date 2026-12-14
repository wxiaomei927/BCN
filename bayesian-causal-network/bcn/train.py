"""Joint differentiable learning of BCN structure and CPD parameters: Eq.14-19.

One optimisation round samples R candidate acyclic graphs, evaluates the single
graph loss of Eq.14 on each, and produces two gradients:

* the CPD parameters take the average gradient over the R samples, Eq.16;
* the structure parameters take a score function gradient with a leave-one-out
  baseline, Eq.17, whose edge part is available in closed form, Eq.18.

Both gradients are computed before any parameter is updated, and the two
parameter groups are then updated synchronously, Eq.19.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch

from .anm import NeuralANM, gaussian_mle_nll
from .hsic import local_independence, median_bandwidth
from .structure import (
    build_graph,
    edge_log_prob,
    log_q_rho,
    sample_edges,
    sample_order,
)


@dataclass
class BCNConfig:
    """Hyperparameters of the joint learning procedure.

    The defaults follow the notation of the method: lambda_g and gamma for the
    screening, lambda_s and lambda_c for the two loss weights, and R for the
    number of sampled graphs per round.
    """

    lam_g: float = 0.01
    gamma: float = 0.2
    # Quantile of the weight group norms used as the screening threshold. Zero
    # keeps the absolute threshold gamma of Eq.3. A quantile keeps the same
    # share of the candidate pairs whatever the number of variables is.
    screen_quantile: float = 0.0
    hidden: int = 16
    screen_steps: int = 200
    screen_lr: float = 0.01
    n_components: int = 3
    sigma_min: float = 1e-3
    lam_s: float = 0.01
    lam_c: float = 0.1
    hsic_ref: float = 1e-3
    epsilon: float = 1e-6
    n_samples: int = 4
    batch_size: int = 256
    steps: int = 300
    # The number of optimisation rounds has to grow with the number of variables:
    # the structure parameters move through one candidate edge per round, so a
    # larger graph needs more rounds before the edge probabilities separate.
    steps_per_dim: int = 0
    lr_cpd: float = 0.01
    lr_struct: float = 0.05
    kappa: float = 0.5
    init_prob: float = 0.1
    keep_top: int = 0
    adaptive_threshold: bool = True
    calib_steps: int = 100
    lr_calib: float = 0.005
    seed: int = 0
    # Ablation switches.
    use_screening: bool = True
    use_sparse_penalty: bool = True
    use_local_hsic: bool = True
    use_gmm: bool = True
    use_rloo: bool = True
    two_stage: bool = False
    # Write the sparsity term on the expected edge count sum of p_ij instead of
    # the edge count of the sampled graph. The expected count depends on the
    # edge logits, so the term reaches the structure gradient directly.
    sparse_on_expectation: bool = False
    # Number of threads the tensor library may use. Leaving it at zero keeps
    # the default, which is every core of the machine. A smaller value is
    # useful when another measurement runs at the same time, for instance
    # during the parameter search whose run times are not reported.
    torch_threads: int = 0
    # How the advantage factor of the ordering parameter rho is measured.
    # "sparse" uses the loss of the sampled graph, so the advantage mixes two
    # effects: which candidate edges the sample happened to draw, and how the
    # drawn edges are oriented. The first effect does not depend on the
    # ordering, so it drowns the second one and the ordering drifts.
    # "dense" evaluates the loss on the oriented candidate graph instead, where
    # every candidate pair is present in the direction the sampled ordering
    # gives it. The edge set is then the same in all samples of a round, so the
    # loss difference comes from the orientation alone.
    order_loss: str = "dense"
    # Weight of the ordering advantage relative to the edge advantage.
    order_loss_weight: float = 1.0

    def tag(self) -> str:
        """Short name of the configuration, used for result files."""
        if self.use_sparse_penalty and self.use_local_hsic:
            base = "BCN"
        elif not self.use_sparse_penalty and not self.use_local_hsic:
            base = "BCN-nsnh"
        elif not self.use_sparse_penalty:
            base = "BCN-ns"
        else:
            base = "BCN-nh"
        if not self.use_screening:
            base += "-np"
        if not self.use_gmm:
            base += "-Gauss"
        if not self.use_rloo:
            base += "-nRLOO"
        if self.two_stage:
            base += "-2st"
        return base


@dataclass
class BCNModel:
    """Container holding the learned structure and CPD parameters."""

    graph: np.ndarray
    rho: np.ndarray
    beta: np.ndarray
    anm: NeuralANM
    edges: List[Tuple[int, int]] = field(default_factory=list)
    config: Optional[BCNConfig] = None

    def to_numpy_graph(self) -> np.ndarray:
        return self.graph


def _single_graph_loss(
    x: torch.Tensor,
    graph_t: torch.Tensor,
    anm: NeuralANM,
    cfg: BCNConfig,
    bandwidth: torch.Tensor,
    c_edges: int,
) -> torch.Tensor:
    """Eq.14: l(G) = L_NLL + lambda_s (|G|_0 + eps) + lambda_c L_local.

    The edge count of G is treated as a constant with respect to the CPD
    parameters, which matches the separation between the two gradients in
    Eq.16 and Eq.17.

    The HSIC statistic is of the order 1e-4 while the negative log likelihood is
    of the order 1, so the local term is rescaled by the current likelihood level
    before it is weighted. Without the rescaling lambda_c would have to be of
    the order 1e4 to have any effect and the penalty would be invisible.
    """
    if cfg.use_gmm:
        residuals = anm.residuals(x, graph_t)
        nll = anm.nll_from_residuals(residuals).sum()
    else:
        residuals = anm.residuals(x, graph_t)
        nll = gaussian_mle_nll(x, graph_t, anm)

    loss = nll
    if cfg.use_sparse_penalty:
        loss = loss + cfg.lam_s * (float(graph_t.sum().item()) + cfg.epsilon)
    if cfg.use_local_hsic:
        local = local_independence(x, graph_t, residuals, bandwidth)
        scale = nll.detach().abs().clamp_min(1e-6)
        loss = loss + cfg.lam_c * scale * local / cfg.hsic_ref
    return loss


def train(
    x: np.ndarray,
    cfg: BCNConfig,
    c_mask: Optional[np.ndarray] = None,
    verbose: bool = False,
) -> BCNModel:
    """Run the joint learning of Eq.14-19 and return the calibrated model.

    Args:
        x: observations of shape (n, d).
        cfg: hyperparameters and ablation switches.
        c_mask: the screening mask C; when None it is computed from the data.
        verbose: print a short progress line every 50 rounds.

    Returns:
        BCNModel with the extracted graph G* and the calibrated CPD parameters.
    """
    from .screening import allowed_edges, screen

    if cfg.torch_threads > 0:
        torch.set_num_threads(cfg.torch_threads)

    torch.manual_seed(cfg.seed)
    gen = torch.Generator().manual_seed(cfg.seed + 1)

    x_np = np.asarray(x, dtype=np.float64)
    n, d = x_np.shape
    x_t = torch.as_tensor(x_np, dtype=torch.float64)

    # Scale the number of rounds with the number of variables when requested.
    if cfg.steps_per_dim > 0:
        cfg.steps = max(cfg.steps, cfg.steps_per_dim * d)

    # Step 1: Eq.2-3, build the symmetric sparse sampling mask C.
    if c_mask is None and cfg.use_screening:
        c_mask, _ = screen(x_np, cfg.lam_g, cfg.gamma, cfg.hidden,
                           cfg.screen_steps, cfg.screen_lr, cfg.seed,
                           quantile=cfg.screen_quantile or None)
    elif c_mask is None:
        c_mask = np.ones((d, d), dtype=np.float64)
        np.fill_diagonal(c_mask, 0.0)
    c_mask = np.asarray(c_mask, dtype=np.float64)
    np.fill_diagonal(c_mask, 0.0)

    edges = allowed_edges(c_mask)
    if not edges:
        raise RuntimeError("the screening mask admits no candidate edge")

    # Step 2: initialise the structure parameters psi = (rho, beta) and Theta.
    rho = torch.zeros(d, dtype=torch.float64, requires_grad=True)
    # The edge logits start from a small probability rather than one half. The
    # initial sample then carries few edges, so the search starts close to a
    # sparse graph instead of the half-dense graph that a zero logit would give.
    beta = torch.full((len(edges),), float(np.log(cfg.init_prob / (1 - cfg.init_prob))),
                      dtype=torch.float64, requires_grad=True)
    anm = NeuralANM(d=d, hidden=cfg.hidden, n_components=cfg.n_components,
                     sigma_min=cfg.sigma_min, seed=cfg.seed + 17)

    opt_cpd = torch.optim.Adam(anm.parameters(), lr=cfg.lr_cpd)
    opt_struct = torch.optim.Adam([rho, beta], lr=cfg.lr_struct)

    # The two-stage variant learns the graph first and only then fits the CPDs.
    if cfg.two_stage:
        return _train_two_stage(x_np, x_t, cfg, c_mask, edges, rho, beta, anm, gen)

    for t in range(cfg.steps):
        # Step 4: draw a mini-batch without replacement.
        idx = torch.randperm(n, generator=gen)[:cfg.batch_size]
        batch = x_t[idx]

        # Step 5: sample R candidate graphs.
        perms, bs, graphs = [], [], []
        for _ in range(cfg.n_samples):
            perm = sample_order(rho.detach(), generator=gen)
            b = sample_edges(beta.detach(), edges, generator=gen)
            g = build_graph(c_mask, b, edges, perm)
            perms.append(perm)
            bs.append(b)
            graphs.append(torch.as_tensor(g, dtype=torch.float64))

        # Step 6: evaluate the single-graph loss of every sample.
        bandwidth = median_bandwidth(batch)
        losses = torch.stack([
            _single_graph_loss(batch, g, anm, cfg, bandwidth, len(edges))
            for g in graphs
        ])

        # Step 7a: Eq.17, RLOO advantage. The advantage factor is a constant
        # with respect to both parameter groups, so it is detached here.
        if cfg.use_rloo:
            baseline = (losses.sum() - losses) / (cfg.n_samples - 1)
        else:
            baseline = losses.mean()
        advantage = (losses - baseline).detach()

        # Step 7b: Eq.16, CPD parameter gradient. The advantage factor is a
        # constant with respect to the CPD parameters, so the graph sample is
        # detached from it and the same losses serve both purposes.
        opt_cpd.zero_grad(set_to_none=True)
        sum(losses).backward()
        cpd_grads = {name: p.grad.detach().clone()
                     for name, p in anm.named_parameters()}

        # Step 7c: structure gradient.
        opt_struct.zero_grad(set_to_none=True)
        rho.grad = torch.zeros_like(rho)
        beta.grad = torch.zeros_like(beta)

        # The advantage for the ordering parameter is measured on its own. On
        # the sparse sample the advantage is dominated by how many true edges
        # the draw happened to contain, and that part does not depend on the
        # ordering at all, so the ordering signal is a small difference between
        # large numbers and the ordering drifts. On the oriented candidate graph
        # every pair is present in the direction the ordering gives it, so the
        # edge set is identical within a round and the loss difference comes
        # from the orientation alone.
        if cfg.order_loss == "dense":
            dense_graphs = [
                torch.as_tensor(build_graph(c_mask, torch.ones(len(edges)),
                                             edges, perm), dtype=torch.float64)
                for perm in perms
            ]
            dense_losses = torch.stack([
                _single_graph_loss(batch, g, anm, cfg, bandwidth, len(edges))
                for g in dense_graphs
            ])
            if cfg.use_rloo:
                dense_baseline = (dense_losses.sum() - dense_losses) / (cfg.n_samples - 1)
            else:
                dense_baseline = dense_losses.mean()
            order_advantage = (dense_losses - dense_baseline).detach()
        else:
            order_advantage = advantage

        for k in range(cfg.n_samples):
            log_q = log_q_rho(rho, perms[k]) + edge_log_prob(beta, bs[k], edges)
            grads = torch.autograd.grad(log_q, [rho, beta], retain_graph=False)
            rho.grad += (cfg.order_loss_weight * order_advantage[k]
                         * grads[0] / cfg.n_samples)
            beta.grad += advantage[k] * grads[1] / cfg.n_samples

        # The sparsity term of Eq.14 is written on the edge count of the sampled
        # graph, which is a constant with respect to psi and therefore reaches
        # the structure gradient only through the advantage factor. With the
        # expected edge count instead, the term has a gradient of its own,
        # lambda_s * p (1 - p) for every candidate edge.
        if cfg.use_sparse_penalty and cfg.sparse_on_expectation:
            p = torch.sigmoid(beta)
            beta.grad += cfg.lam_s * p * (1.0 - p)

        # Step 8: Eq.19, synchronous update of both parameter groups.
        for name, p in anm.named_parameters():
            p.grad = cpd_grads[name]
        opt_cpd.step()
        opt_struct.step()

        if verbose and (t + 1) % 50 == 0:
            print(f"  round {t + 1:4d}  loss {losses.mean().item():.4f}  "
                  f"edges {int(sum(g.sum().item() for g in graphs) / cfg.n_samples):.1f}")

    # Step 9: extract G* by Eq.20 and calibrate the CPD parameters.
    graph_star = extract_graph(rho.detach(), beta.detach(), c_mask, edges, cfg.kappa,
                               cfg.keep_top, cfg.adaptive_threshold)

    # Fixed graph, pure NLL calibration for T_cal steps.
    graph_t = torch.as_tensor(graph_star, dtype=torch.float64)
    opt_calib = torch.optim.Adam(anm.parameters(), lr=cfg.lr_calib)
    for _ in range(cfg.calib_steps):
        idx = torch.randperm(n, generator=gen)[:cfg.batch_size]
        batch = x_t[idx]
        opt_calib.zero_grad(set_to_none=True)
        if cfg.use_gmm:
            loss = anm.total_nll(batch, graph_t)
        else:
            loss = gaussian_mle_nll(batch, graph_t, anm)
        loss.backward()
        opt_calib.step()

    return BCNModel(
        graph=graph_star,
        rho=rho.detach().numpy(),
        beta=beta.detach().numpy(),
        anm=anm,
        edges=edges,
        config=cfg,
    )


def _adaptive_threshold(p: np.ndarray) -> float:
    """Pick a threshold on the edge probabilities from their own distribution.

    The absolute level of the probabilities drifts during training, so a fixed
    threshold keeps either everything or nothing depending on the run. The
    threshold is chosen the way Otsu does it for a two class problem: the value
    that maximises the between class variance of the split.
    """
    if p.size == 0:
        return 0.5
    values = np.sort(p)
    best_thr = float(values[-1])
    best_var = -1.0
    for cut in range(1, len(values)):
        low = values[:cut]
        high = values[cut:]
        w_low = len(low) / len(values)
        w_high = len(high) / len(values)
        between = w_low * w_high * (low.mean() - high.mean()) ** 2
        if between > best_var:
            best_var = between
            best_thr = float((values[cut - 1] + values[cut]) / 2.0)
    return best_thr


def extract_graph(
    rho: torch.Tensor,
    beta: torch.Tensor,
    c_mask: np.ndarray,
    edges: List[Tuple[int, int]],
    kappa: float,
    keep_top: int = 0,
    adaptive: bool = False,
) -> np.ndarray:
    """Eq.20: G*_ij = C_ij * 1[sigmoid(beta*_ij) > kappa] * M_ij(pi*).

    The topological order is the descending order of rho*, with ties broken by
    node index.

    When adaptive is set the threshold comes from the distribution of the edge
    probabilities instead of the fixed kappa, which keeps the extracted graph
    stable when the probabilities drift as a whole during training. When
    keep_top is positive the threshold is replaced by a rank rule that retains
    the keep_top candidate edges with the highest probability.
    """
    d = c_mask.shape[0]
    order = np.lexsort((np.arange(d), -rho.numpy()))
    pos = np.empty(d, dtype=np.int64)
    pos[order] = np.arange(d)

    p = torch.sigmoid(beta).numpy()
    g = np.zeros((d, d), dtype=np.float64)

    if keep_top > 0:
        rank = np.argsort(-p)[:keep_top]
        selected = {int(k) for k in rank}
    else:
        thr = _adaptive_threshold(p) if adaptive else kappa
        selected = {k for k in range(len(edges)) if p[k] > thr}

    for k, (i, j) in enumerate(edges):
        if k in selected and pos[i] < pos[j]:
            g[i, j] = 1.0
    return g


def _train_two_stage(
    x_np: np.ndarray,
    x_t: torch.Tensor,
    cfg: BCNConfig,
    c_mask: np.ndarray,
    edges: List[Tuple[int, int]],
    rho: torch.Tensor,
    beta: torch.Tensor,
    anm: NeuralANM,
    gen: torch.Generator,
) -> BCNModel:
    """Ablation variant: learn the graph first, then fit the CPD parameters.

    The graph stage maximises the likelihood of the sampled graphs without the
    local independence constraint, then the graph is frozen and the CPD
    parameters are fitted on it.
    """
    n, d = x_np.shape
    opt_struct = torch.optim.Adam([rho, beta], lr=cfg.lr_struct)
    bandwidth = median_bandwidth(x_t)

    for t in range(cfg.steps):
        idx = torch.randperm(n, generator=gen)[:cfg.batch_size]
        batch = x_t[idx]
        perms, bs, graphs = [], [], []
        for _ in range(cfg.n_samples):
            perm = sample_order(rho.detach(), generator=gen)
            b = sample_edges(beta.detach(), edges, generator=gen)
            perms.append(perm)
            bs.append(b)
            graphs.append(torch.as_tensor(build_graph(c_mask, b, edges, perm),
                                          dtype=torch.float64))

        losses = []
        for g in graphs:
            nll = anm.total_nll(batch, g)
            losses.append(nll + cfg.lam_s * (float(g.sum().item()) + cfg.epsilon))
        loss_vec = torch.stack(losses)

        baseline = (loss_vec.sum() - loss_vec) / (cfg.n_samples - 1)
        advantage = (loss_vec - baseline).detach()

        opt_struct.zero_grad(set_to_none=True)
        rho.grad = torch.zeros_like(rho)
        beta.grad = torch.zeros_like(beta)
        for k in range(cfg.n_samples):
            log_q = log_q_rho(rho, perms[k]) + edge_log_prob(beta, bs[k], edges)
            grads = torch.autograd.grad(log_q, [rho, beta], retain_graph=False)
            rho.grad += advantage[k] * grads[0] / cfg.n_samples
            beta.grad += advantage[k] * grads[1] / cfg.n_samples
        opt_struct.step()

    graph_star = extract_graph(rho.detach(), beta.detach(), c_mask, edges, cfg.kappa,
                               cfg.keep_top, cfg.adaptive_threshold)
    graph_t = torch.as_tensor(graph_star, dtype=torch.float64)

    opt_calib = torch.optim.Adam(anm.parameters(), lr=cfg.lr_calib)
    for _ in range(cfg.calib_steps):
        idx = torch.randperm(n, generator=gen)[:cfg.batch_size]
        batch = x_t[idx]
        opt_calib.zero_grad(set_to_none=True)
        loss = anm.total_nll(batch, graph_t)
        loss.backward()
        opt_calib.step()

    return BCNModel(graph=graph_star, rho=rho.detach().numpy(),
                    beta=beta.detach().numpy(), anm=anm, edges=edges, config=cfg)
