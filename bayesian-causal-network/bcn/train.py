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
import time
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch

from .anm import NeuralANM, gaussian_mle_nll, gaussian_mle_nll_per_node
from .hsic import (
    local_independence,
    local_independence_per_node,
    median_bandwidth,
    pairwise_sq_1d,
)
from .structure import (
    build_graph,
    edge_log_prob,
    log_q_rho,
    order_positions,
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
    # Optional variance-reduction and calibration switches (defaults preserve
    # the original baseline behaviour; enabled via configs/tuned.json once
    # validated on the independent tuning set).
    screen_fc2_l2: float = 0.0
    screen_proximal: bool = False
    screen_cosine_lr: bool = False
    screen_skip: bool = False
    screen_hidden: int = 0
    use_skip: bool = False
    node_level_rloo: bool = False
    local_order_rloo: bool = False
    symmetric_beta: bool = False
    per_node_hsic_bw: bool = False
    unbiased_hsic: bool = True
    warmup_steps: int = 0
    cosine_lr: bool = False
    cpd_cosine_only: bool = False
    val_split: float = 0.0
    cpd_weight_decay: float = 0.0
    cpd_group_l1: float = 0.0
    cpd_fc2_l2: float = 0.0
    beta_clamp: float = 0.0
    pl_tau_end: float = 1.0
    pl_tau_delay: float = 0.0
    active_order_thr: float = 0.0
    forward_only_threshold: bool = False
    calib_prune_tstat: float = 0.0
    calib_prune_folds: int = 5
    calib_prune_steps: int = 120
    calib_orient: bool = False
    calib_orient_margin: float = 0.005
    calib_fwd_tstat: float = 0.0
    n_restarts: int = 1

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
    stage_times: Dict[str, float] = field(default_factory=dict)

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


def _per_node_graph_loss(
    x: torch.Tensor,
    graph_t: torch.Tensor,
    anm: NeuralANM,
    cfg: BCNConfig,
    bandwidth: Optional[torch.Tensor],
    sq_x: Optional[torch.Tensor],
) -> torch.Tensor:
    """Node-wise decomposition of Eq.14: l_j(Pa_G(j)) for j = 0..d-1, shape (d,).

    Summing over j recovers Eq.14's single-graph loss l(G). Evaluating per-node
    losses lets edge beta_{i->j} take its Rao-Blackwellized leave-one-out
    advantage solely from node j (since nodes v != j are independent of B_ij),
    cutting gradient variance by O(d) while remaining strictly unbiased.
    """
    residuals = anm.residuals(x, graph_t)
    if cfg.use_gmm:
        nll_vec = anm.nll_from_residuals(residuals)
    else:
        nll_vec = gaussian_mle_nll_per_node(residuals)

    loss_vec = nll_vec
    if cfg.use_sparse_penalty:
        d = x.shape[1]
        loss_vec = loss_vec + cfg.lam_s * (graph_t.sum(dim=0) + cfg.epsilon / d)
    if cfg.use_local_hsic and cfg.lam_c > 0.0:
        if cfg.per_node_hsic_bw:
            local_vec = local_independence_per_node(
                x, graph_t, residuals, sq_x=sq_x, unbiased=cfg.unbiased_hsic
            )
            loss_vec = loss_vec + cfg.lam_c * local_vec / cfg.hsic_ref
        else:
            local = local_independence(x, graph_t, residuals, bandwidth)
            scale = nll_vec.sum().detach().abs().clamp_min(1e-6)
            loss_vec = loss_vec + (cfg.lam_c * scale * local / cfg.hsic_ref) / x.shape[1]
    return loss_vec


def _build_graph_tensor(
    d: int,
    src_idx: torch.Tensor,
    dst_idx: torch.Tensor,
    b: torch.Tensor,
    perm: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Vectorized G = C * B * M(pi) as a float64 tensor plus edge direction mask."""
    pos = order_positions(perm)
    m_k = (pos[src_idx] < pos[dst_idx]).to(torch.float64)
    g = torch.zeros((d, d), dtype=torch.float64)
    g[src_idx, dst_idx] = b * m_k
    return g, m_k


def train(
    x: np.ndarray,
    cfg: BCNConfig,
    c_mask: Optional[np.ndarray] = None,
    verbose: bool = False,
) -> BCNModel:
    """Run the joint learning of Eq.14-19 and return the calibrated model.

    When cfg.n_restarts > 1 (and not cfg.two_stage), runs M independent
    variational trajectories (particles) and selects the acyclic model with
    the lowest unsupervised Eq.(14) out-of-fold score on x.
    """
    if cfg.n_restarts > 1 and not cfg.two_stage:
        from copy import copy
        from .pruning import eq14_oof_graph_score

        x_np = np.asarray(x, dtype=np.float64)
        lam_s_eff = cfg.lam_s if cfg.use_sparse_penalty else 0.0
        lam_c_eff = cfg.lam_c if cfg.use_local_hsic else 0.0
        shared_cache: Dict = {}

        best_model: Optional[BCNModel] = None
        best_score = float("inf")
        tot_times = {"screening": 0.0, "joint": 0.0, "pruning": 0.0, "calibration": 0.0}

        for m in range(cfg.n_restarts):
            sub_cfg = copy(cfg)
            sub_cfg.n_restarts = 1
            sub_cfg.seed = cfg.seed * 100 + m
            cand = _train_single(x_np, sub_cfg, c_mask=c_mask, verbose=verbose,
                                 cv_cache=shared_cache, cv_seed=cfg.seed)
            for k in tot_times:
                tot_times[k] += cand.stage_times.get(k, 0.0)
            t_sc0 = time.perf_counter()
            sc = eq14_oof_graph_score(
                x_np,
                cand.graph,
                lam_s=lam_s_eff,
                lam_c=lam_c_eff,
                hsic_ref=cfg.hsic_ref,
                k_folds=cfg.calib_prune_folds,
                use_gmm=cfg.use_gmm,
                hidden=min(cfg.hidden, 16),
                n_components=cfg.n_components,
                steps=cfg.calib_prune_steps,
                seed=cfg.seed,
                cache=shared_cache,
            )
            dt_sc = time.perf_counter() - t_sc0
            tot_times["pruning"] += dt_sc
            tot_times["calibration"] += dt_sc
            if sc < best_score:
                best_score = sc
                best_model = cand

        assert best_model is not None
        best_model.config = cfg
        best_model.stage_times = {k: round(v, 4) for k, v in tot_times.items()}
        return best_model

    return _train_single(x, cfg, c_mask=c_mask, verbose=verbose)


def _train_single(
    x: np.ndarray,
    cfg: BCNConfig,
    c_mask: Optional[np.ndarray] = None,
    verbose: bool = False,
    cv_cache: Optional[Dict] = None,
    cv_seed: Optional[int] = None,
) -> BCNModel:
    """Single-trajectory joint learning of Eq.14-19 and calibration."""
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
    t_screen0 = time.perf_counter()
    if c_mask is None and cfg.use_screening:
        s_hidden = cfg.screen_hidden if cfg.screen_hidden > 0 else cfg.hidden
        c_mask, _ = screen(x_np, cfg.lam_g, cfg.gamma, s_hidden,
                           cfg.screen_steps, cfg.screen_lr, cfg.seed,
                           quantile=cfg.screen_quantile or None,
                           fc2_l2=cfg.screen_fc2_l2,
                           proximal=cfg.screen_proximal,
                           cosine_lr=cfg.screen_cosine_lr,
                           use_skip=cfg.screen_skip)
    elif c_mask is None:
        c_mask = np.ones((d, d), dtype=np.float64)
        np.fill_diagonal(c_mask, 0.0)
    c_mask = np.asarray(c_mask, dtype=np.float64)
    np.fill_diagonal(c_mask, 0.0)
    t_screen = time.perf_counter() - t_screen0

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
                     sigma_min=cfg.sigma_min, seed=cfg.seed + 17,
                     use_skip=cfg.use_skip)

    if cfg.cpd_weight_decay > 0.0:
        opt_cpd = torch.optim.Adam([
            {"params": anm.mlp.parameters(), "weight_decay": cfg.cpd_weight_decay},
            {"params": anm.gmm.parameters(), "weight_decay": 0.0},
        ], lr=cfg.lr_cpd)
    else:
        opt_cpd = torch.optim.Adam(anm.parameters(), lr=cfg.lr_cpd)
    opt_struct = torch.optim.Adam([rho, beta], lr=cfg.lr_struct)

    # The two-stage variant learns the graph first and only then fits the CPDs.
    if cfg.two_stage:
        return _train_two_stage(x_np, x_t, cfg, c_mask, edges, rho, beta, anm, gen)

    t_joint0 = time.perf_counter()

    use_enhanced = (
        cfg.node_level_rloo
        or cfg.local_order_rloo
        or cfg.symmetric_beta
        or cfg.per_node_hsic_bw
        or cfg.warmup_steps > 0
        or cfg.cosine_lr
        or cfg.cpd_cosine_only
        or cfg.val_split > 0.0
        or cfg.cpd_group_l1 > 0.0
        or cfg.cpd_fc2_l2 > 0.0
        or cfg.beta_clamp > 0.0
        or cfg.pl_tau_end != 1.0
        or cfg.active_order_thr > 0.0
    )

    if use_enhanced:
        if cfg.val_split > 0.0:
            perm_rows = torch.randperm(n, generator=gen)
            n_val = max(32, int(round(n * cfg.val_split)))
            x_val = x_t[perm_rows[:n_val]]
            x_tr = x_t[perm_rows[n_val:]]
        else:
            x_tr = x_t
            x_val = x_t

        n_tr = x_tr.shape[0]
        n_val = x_val.shape[0]
        src_idx = torch.tensor([i for i, _ in edges], dtype=torch.long)
        dst_idx = torch.tensor([j for _, j in edges], dtype=torch.long)
        edge_lookup = {e: idx for idx, e in enumerate(edges)}
        rev_idx = torch.tensor([edge_lookup.get((j, i), idx)
                                for idx, (i, j) in enumerate(edges)], dtype=torch.long)
        ones_b = torch.ones(len(edges), dtype=torch.float64)
        c_mask_t = torch.as_tensor(c_mask, dtype=torch.float64)
        a_c = torch.as_tensor(np.eye(d, dtype=np.float64) + c_mask, dtype=torch.float64)

        if cfg.symmetric_beta:
            # Share one edge-existence logit per undirected pair {u, v} in C;
            # direction is strictly determined by M(pi). Every sampled permutation
            # satisfies M_uv + M_vu = 1, so 100% of samples inform beta_pair and
            # flipping a reversed edge never loses its learned edge probability.
            pair_list = []
            pair_map = {}
            pair_of_list = []
            for i, j in edges:
                key = (i, j) if i < j else (j, i)
                if key not in pair_map:
                    pair_map[key] = len(pair_list)
                    pair_list.append(key)
                pair_of_list.append(pair_map[key])
            pair_u = torch.tensor([u for u, _ in pair_list], dtype=torch.long)
            pair_v = torch.tensor([v for _, v in pair_list], dtype=torch.long)
            pair_of = torch.tensor(pair_of_list, dtype=torch.long)
            init_logit = float(np.log(cfg.init_prob / (1 - cfg.init_prob)))
            beta_pair = torch.full((len(pair_list),), init_logit,
                                   dtype=torch.float64, requires_grad=True)
            opt_struct = torch.optim.Adam([rho, beta_pair], lr=cfg.lr_struct)

        joint_steps = max(cfg.steps - cfg.warmup_steps, 1)

        for t in range(cfg.steps):
            if (cfg.cosine_lr or cfg.cpd_cosine_only) and t >= cfg.warmup_steps:
                frac = (t - cfg.warmup_steps) / max(joint_steps - 1, 1)
                decay = 0.1 + 0.9 * 0.5 * (1.0 + np.cos(np.pi * frac))
                if cfg.cosine_lr:
                    for pg in opt_struct.param_groups:
                        pg["lr"] = cfg.lr_struct * decay
                for pg in opt_cpd.param_groups:
                    pg["lr"] = cfg.lr_cpd * decay

            if cfg.pl_tau_end > 0.0 and cfg.pl_tau_end != 1.0 and t >= cfg.warmup_steps:
                delay_steps = int(round(cfg.pl_tau_delay * joint_steps))
                if t - cfg.warmup_steps < delay_steps:
                    tau = 1.0
                else:
                    eff_span = max(joint_steps - delay_steps - 1, 1)
                    frac_tau = (t - cfg.warmup_steps - delay_steps) / eff_span
                    tau = cfg.pl_tau_end + (1.0 - cfg.pl_tau_end) * 0.5 * (1.0 + np.cos(np.pi * frac_tau))
            else:
                tau = 1.0

            idx_tr = torch.randperm(n_tr, generator=gen)[:min(cfg.batch_size, n_tr)]
            batch_tr = x_tr[idx_tr]

            perms, bs, b_pairs, graphs, masks = [], [], [], [], []
            rho_scaled_det = rho.detach() / tau
            for _ in range(cfg.n_samples):
                perm = sample_order(rho_scaled_det, generator=gen)
                if cfg.symmetric_beta:
                    bp = sample_edges(beta_pair.detach(), pair_list, generator=gen)
                    b = bp[pair_of]
                    b_pairs.append(bp)
                else:
                    b = sample_edges(beta.detach(), edges, generator=gen)
                g_t, m_k = _build_graph_tensor(d, src_idx, dst_idx, b, perm)
                perms.append(perm)
                bs.append(b)
                graphs.append(g_t)
                masks.append(m_k)

            # During warmup, pre-train the Neural ANM under q_{psi_0}(G|C) before
            # structure updates begin so true nonlinear parents are not pruned
            # while the MLP weights are still random.
            if t < cfg.warmup_steps:
                opt_cpd.zero_grad(set_to_none=True)
                nll_sum = torch.zeros((), dtype=torch.float64)
                for g_t in graphs:
                    resid = anm.residuals(batch_tr, g_t)
                    if cfg.use_gmm:
                        nll_sum = nll_sum + anm.nll_from_residuals(resid).sum()
                    else:
                        nll_sum = nll_sum + gaussian_mle_nll_per_node(resid).sum()
                warm_loss = nll_sum / cfg.n_samples
                if cfg.cpd_group_l1 > 0.0:
                    warm_loss = warm_loss + cfg.cpd_group_l1 * anm.mlp.parent_group_norms(c_mask_t).sum()
                if cfg.cpd_fc2_l2 > 0.0:
                    warm_loss = warm_loss + cfg.cpd_fc2_l2 * (anm.mlp.w2 ** 2).sum()
                warm_loss.backward()
                opt_cpd.step()
                continue

            if cfg.val_split > 0.0:
                idx_val = torch.randperm(n_val, generator=gen)[:min(cfg.batch_size, n_val)]
                batch_val = x_val[idx_val]
            else:
                batch_val = batch_tr

            bw_tr = None if cfg.per_node_hsic_bw else median_bandwidth(batch_tr)
            sq_tr = (pairwise_sq_1d(batch_tr)
                     if (cfg.use_local_hsic and cfg.lam_c > 0.0 and cfg.per_node_hsic_bw)
                     else None)
            tr_node_losses = torch.stack([
                _per_node_graph_loss(batch_tr, g, anm, cfg, bw_tr, sq_tr)
                for g in graphs
            ])

            # Step 7b: Eq.16, average CPD parameter gradient over R samples.
            opt_cpd.zero_grad(set_to_none=True)
            cpd_obj = tr_node_losses.sum() / cfg.n_samples
            if cfg.cpd_group_l1 > 0.0:
                cpd_obj = cpd_obj + cfg.cpd_group_l1 * anm.mlp.parent_group_norms(c_mask_t).sum()
            if cfg.cpd_fc2_l2 > 0.0:
                cpd_obj = cpd_obj + cfg.cpd_fc2_l2 * (anm.mlp.w2 ** 2).sum()
            cpd_obj.backward()
            cpd_grads = {name: (p.grad.detach().clone() if p.grad is not None else None)
                         for name, p in anm.named_parameters()}

            # Evaluate structure losses on validation split (or reuse train losses).
            if cfg.val_split > 0.0:
                with torch.no_grad():
                    bw_val = None if cfg.per_node_hsic_bw else median_bandwidth(batch_val)
                    sq_val = pairwise_sq_1d(batch_val) if (cfg.use_local_hsic and cfg.per_node_hsic_bw) else None
                    val_node_losses = torch.stack([
                        _per_node_graph_loss(batch_val, g, anm, cfg, bw_val, sq_val)
                        for g in graphs
                    ])
            else:
                bw_val = bw_tr
                sq_val = sq_tr
                val_node_losses = tr_node_losses.detach()

            # Step 7c: structure gradient.
            opt_struct.zero_grad(set_to_none=True)
            rho.grad = torch.zeros_like(rho)

            if cfg.symmetric_beta:
                beta_pair.grad = torch.zeros_like(beta_pair)
                p_pair = torch.sigmoid(beta_pair.detach())
                p_cur = p_pair[pair_of]
                if cfg.node_level_rloo:
                    if cfg.use_rloo:
                        node_base = (val_node_losses.sum(dim=0, keepdim=True) - val_node_losses) / (cfg.n_samples - 1)
                    else:
                        # Standard REINFORCE without baseline (b = 0). A batch-mean
                        # baseline equals (R-1)/R times RLOO and is absorbed by Adam.
                        node_base = torch.zeros_like(val_node_losses)
                    node_adv = (val_node_losses - node_base).detach()
                    for k in range(cfg.n_samples):
                        pos_k = order_positions(perms[k])
                        u_first = pos_k[pair_u] < pos_k[pair_v]
                        adv_pair = torch.where(u_first, node_adv[k, pair_v], node_adv[k, pair_u])
                        beta_pair.grad += (adv_pair * (b_pairs[k] - p_pair)) / cfg.n_samples
                else:
                    val_totals = val_node_losses.sum(dim=1)
                    base = (val_totals.sum() - val_totals) / (cfg.n_samples - 1) if cfg.use_rloo else torch.zeros_like(val_totals)
                    adv = (val_totals - base).detach()
                    for k in range(cfg.n_samples):
                        beta_pair.grad += adv[k] * (b_pairs[k] - p_pair) / cfg.n_samples
                if cfg.use_sparse_penalty and cfg.sparse_on_expectation:
                    beta_pair.grad += cfg.lam_s * p_pair * (1.0 - p_pair)
            else:
                beta.grad = torch.zeros_like(beta)
                p_cur = torch.sigmoid(beta.detach())
                if cfg.node_level_rloo:
                    if cfg.use_rloo:
                        node_base = (val_node_losses.sum(dim=0, keepdim=True) - val_node_losses) / (cfg.n_samples - 1)
                    else:
                        # Standard REINFORCE without baseline (b = 0). A batch-mean
                        # baseline equals (R-1)/R times RLOO and is absorbed by Adam.
                        node_base = torch.zeros_like(val_node_losses)
                    node_adv = (val_node_losses - node_base).detach()
                    for k in range(cfg.n_samples):
                        beta.grad += (node_adv[k, dst_idx] * masks[k] * (bs[k] - p_cur)) / cfg.n_samples
                else:
                    val_totals = val_node_losses.sum(dim=1)
                    if cfg.use_rloo:
                        base = (val_totals.sum() - val_totals) / (cfg.n_samples - 1)
                    else:
                        base = torch.zeros_like(val_totals)
                    adv = (val_totals - base).detach()
                    for k in range(cfg.n_samples):
                        beta.grad += adv[k] * (bs[k] - p_cur) / cfg.n_samples
                if cfg.use_sparse_penalty and cfg.sparse_on_expectation:
                    p = torch.sigmoid(beta)
                    beta.grad += cfg.lam_s * p * (1.0 - p)

            if cfg.order_loss == "dense":
                with torch.no_grad():
                    if cfg.active_order_thr > 0.0:
                        p_sym = torch.maximum(p_cur, p_cur[rev_idx])
                        active_b = (p_sym >= cfg.active_order_thr).to(torch.float64)
                        if active_b.sum().item() < 2.0:
                            active_b = ones_b
                    else:
                        active_b = ones_b
                    dense_graphs = [
                        _build_graph_tensor(d, src_idx, dst_idx, active_b, perm)[0]
                        for perm in perms
                    ]
                    order_node_losses = torch.stack([
                        _per_node_graph_loss(batch_val, g, anm, cfg, bw_val, sq_val)
                        for g in dense_graphs
                    ])
            else:
                active_b = ones_b
                order_node_losses = val_node_losses

            if cfg.local_order_rloo:
                # Exact Rao-Blackwellized Plackett-Luce gradient: by Gumbel-Max
                # independence, node v not in N_C(u) U {u} has parent set
                # independent of rho_u, so E[l_v * d log q / d rho_u] = 0.
                if cfg.order_loss == "dense" and cfg.active_order_thr > 0.0:
                    a_ord = torch.eye(d, dtype=torch.float64)
                    a_ord[src_idx, dst_idx] = active_b
                    a_ord = torch.maximum(a_ord, a_ord.t())
                else:
                    a_ord = a_c
                loc_losses = order_node_losses @ a_ord.t()
                if cfg.use_rloo:
                    loc_base = (loc_losses.sum(dim=0, keepdim=True) - loc_losses) / (cfg.n_samples - 1)
                else:
                    loc_base = torch.zeros_like(loc_losses)
                local_order_adv = (loc_losses - loc_base).detach()
                for k in range(cfg.n_samples):
                    g_rho = torch.autograd.grad(log_q_rho(rho / tau, perms[k]), [rho], retain_graph=False)[0]
                    rho.grad += cfg.order_loss_weight * local_order_adv[k] * g_rho / cfg.n_samples
            else:
                order_totals = order_node_losses.sum(dim=1)
                if cfg.use_rloo:
                    order_base = (order_totals.sum() - order_totals) / (cfg.n_samples - 1)
                else:
                    order_base = torch.zeros_like(order_totals)
                order_advantage = (order_totals - order_base).detach()
                for k in range(cfg.n_samples):
                    g_rho = torch.autograd.grad(log_q_rho(rho / tau, perms[k]), [rho], retain_graph=False)[0]
                    rho.grad += cfg.order_loss_weight * order_advantage[k] * g_rho / cfg.n_samples

            # Step 8: Eq.19, synchronous update of both parameter groups.
            for name, p in anm.named_parameters():
                p.grad = cpd_grads[name]
            opt_cpd.step()
            opt_struct.step()
            if cfg.beta_clamp > 0.0 and (t - cfg.warmup_steps) < int(0.75 * joint_steps):
                with torch.no_grad():
                    if cfg.symmetric_beta:
                        beta_pair.clamp_(-cfg.beta_clamp, cfg.beta_clamp)
                    else:
                        beta.clamp_(-cfg.beta_clamp, cfg.beta_clamp)

            if verbose and (t + 1) % 50 == 0:
                print(f"  round {t + 1:4d}  loss {val_node_losses.sum(dim=1).mean().item():.4f}  "
                      f"edges {int(sum(g.sum().item() for g in graphs) / cfg.n_samples):.1f}")

        if cfg.symmetric_beta:
            beta = beta_pair.detach()[pair_of]
    else:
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
                baseline = torch.zeros_like(losses)
            advantage = (losses - baseline).detach()

            # Step 7b: Eq.16, CPD parameter gradient. The advantage factor is a
            # constant with respect to the CPD parameters, so the graph sample is
            # detached from it and the same losses serve both purposes.
            opt_cpd.zero_grad(set_to_none=True)
            sum(losses).backward()
            cpd_grads = {name: (p.grad.detach().clone() if p.grad is not None else None)
                         for name, p in anm.named_parameters()}

            # Step 7c: structure gradient.
            opt_struct.zero_grad(set_to_none=True)
            rho.grad = torch.zeros_like(rho)
            beta.grad = torch.zeros_like(beta)

            if cfg.order_loss == "dense":
                with torch.no_grad():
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
                        dense_baseline = torch.zeros_like(dense_losses)
                    order_advantage = (dense_losses - dense_baseline).detach()
            else:
                order_advantage = advantage

            for k in range(cfg.n_samples):
                log_q = log_q_rho(rho, perms[k]) + edge_log_prob(beta, bs[k], edges)
                grads = torch.autograd.grad(log_q, [rho, beta], retain_graph=False)
                rho.grad += (cfg.order_loss_weight * order_advantage[k]
                             * grads[0] / cfg.n_samples)
                beta.grad += advantage[k] * grads[1] / cfg.n_samples

            if cfg.use_sparse_penalty and cfg.sparse_on_expectation:
                p = torch.sigmoid(beta)
                beta.grad += cfg.lam_s * p * (1.0 - p)

            # Step 8: Eq.19, synchronous update of both parameter groups.
            for name, p in anm.named_parameters():
                p.grad = cpd_grads[name]
            opt_cpd.step()
            opt_struct.step()
            if cfg.beta_clamp > 0.0 and (t - cfg.warmup_steps) < int(0.75 * joint_steps):
                with torch.no_grad():
                    if cfg.symmetric_beta:
                        beta_pair.clamp_(-cfg.beta_clamp, cfg.beta_clamp)
                    else:
                        beta.clamp_(-cfg.beta_clamp, cfg.beta_clamp)

            if verbose and (t + 1) % 50 == 0:
                print(f"  round {t + 1:4d}  loss {losses.mean().item():.4f}  "
                      f"edges {int(sum(g.sum().item() for g in graphs) / cfg.n_samples):.1f}")

    t_joint = time.perf_counter() - t_joint0

    # Step 9: extract G* by Eq.20, optionally prune redundant edges via
    # calibration-stage K-fold CV Vuong test, and calibrate CPD parameters.
    t_calib0 = time.perf_counter()
    graph_star = extract_graph(rho.detach(), beta.detach(), c_mask, edges, cfg.kappa,
                               cfg.keep_top, cfg.adaptive_threshold,
                               forward_only=cfg.forward_only_threshold)

    t_prune = 0.0
    if cfg.calib_prune_tstat > 0.0 and cfg.use_sparse_penalty and cfg.lam_s > 0.0:
        from .pruning import cv_backward_prune, cv_forward_recover, eq14_acyclic_orient
        t_pr0 = time.perf_counter()
        cache = cv_cache if cv_cache is not None else {}
        fold_seed = cfg.seed if cv_seed is None else cv_seed
        lam_c_eff = cfg.lam_c if cfg.use_local_hsic else 0.0
        graph_star = cv_backward_prune(
            x_np,
            graph_star,
            k_folds=cfg.calib_prune_folds,
            threshold=cfg.calib_prune_tstat,
            use_gmm=cfg.use_gmm,
            hidden=min(cfg.hidden, 16),
            n_components=cfg.n_components,
            steps=cfg.calib_prune_steps,
            seed=fold_seed,
            cache=cache,
        )
        if cfg.calib_orient:
            graph_star = eq14_acyclic_orient(
                x_np,
                graph_star,
                lam_c=lam_c_eff,
                hsic_ref=cfg.hsic_ref,
                k_folds=cfg.calib_prune_folds,
                use_gmm=cfg.use_gmm,
                hidden=min(cfg.hidden, 16),
                n_components=cfg.n_components,
                steps=cfg.calib_prune_steps,
                margin=cfg.calib_orient_margin,
                seed=fold_seed,
                cache=cache,
            )
            graph_star = cv_backward_prune(
                x_np,
                graph_star,
                k_folds=cfg.calib_prune_folds,
                threshold=cfg.calib_prune_tstat,
                use_gmm=cfg.use_gmm,
                hidden=min(cfg.hidden, 16),
                n_components=cfg.n_components,
                steps=cfg.calib_prune_steps,
                seed=fold_seed,
                cache=cache,
            )
        if cfg.calib_fwd_tstat > 0.0:
            graph_star = cv_forward_recover(
                x_np,
                graph_star,
                rho=rho.detach().numpy(),
                c_mask=c_mask,
                k_folds=cfg.calib_prune_folds,
                threshold=cfg.calib_fwd_tstat,
                top_k_pred=5,
                max_add_per_node=2,
                use_gmm=cfg.use_gmm,
                hidden=min(cfg.hidden, 16),
                n_components=cfg.n_components,
                steps=cfg.calib_prune_steps,
                seed=fold_seed,
                cache=cache,
            )
            graph_star = cv_backward_prune(
                x_np,
                graph_star,
                k_folds=cfg.calib_prune_folds,
                threshold=cfg.calib_prune_tstat,
                use_gmm=cfg.use_gmm,
                hidden=min(cfg.hidden, 16),
                n_components=cfg.n_components,
                steps=cfg.calib_prune_steps,
                seed=fold_seed,
                cache=cache,
            )
            if cfg.calib_orient:
                graph_star = eq14_acyclic_orient(
                    x_np,
                    graph_star,
                    lam_c=lam_c_eff,
                    hsic_ref=cfg.hsic_ref,
                    k_folds=cfg.calib_prune_folds,
                    use_gmm=cfg.use_gmm,
                    hidden=min(cfg.hidden, 16),
                    n_components=cfg.n_components,
                    steps=cfg.calib_prune_steps,
                    margin=cfg.calib_orient_margin,
                    seed=fold_seed,
                    cache=cache,
                )
                graph_star = cv_backward_prune(
                    x_np,
                    graph_star,
                    k_folds=cfg.calib_prune_folds,
                    threshold=cfg.calib_prune_tstat,
                    use_gmm=cfg.use_gmm,
                    hidden=min(cfg.hidden, 16),
                    n_components=cfg.n_components,
                    steps=cfg.calib_prune_steps,
                    seed=fold_seed,
                    cache=cache,
                )
        t_prune = time.perf_counter() - t_pr0

    # Fixed graph, pure NLL calibration for T_cal steps.
    # Use full-batch updates when n <= 4096 to avoid mini-batch GMM scale
    # collapse on deterministic/low-noise physical variables; does not alter
    # the already-extracted acyclic structure graph_star.
    graph_t = torch.as_tensor(graph_star, dtype=torch.float64)
    opt_calib = torch.optim.Adam(anm.parameters(), lr=cfg.lr_calib)
    full_batch_calib = n <= 4096
    for _ in range(cfg.calib_steps):
        if full_batch_calib:
            batch = x_t
        else:
            idx = torch.randperm(n, generator=gen)[:cfg.batch_size]
            batch = x_t[idx]
        opt_calib.zero_grad(set_to_none=True)
        if cfg.use_gmm:
            loss = anm.total_nll(batch, graph_t)
        else:
            loss = gaussian_mle_nll(batch, graph_t, anm)
        loss.backward()
        opt_calib.step()
    t_calib = time.perf_counter() - t_calib0

    return BCNModel(
        graph=graph_star,
        rho=rho.detach().numpy(),
        beta=beta.detach().numpy(),
        anm=anm,
        edges=edges,
        config=cfg,
        stage_times={
            "screening": round(t_screen, 4),
            "joint": round(t_joint, 4),
            "pruning": round(t_prune, 4),
            "calibration": round(t_calib, 4),
        },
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
    forward_only: bool = False,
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
        if adaptive:
            if forward_only:
                fwd_idx = [k for k, (i, j) in enumerate(edges) if pos[i] < pos[j]]
                thr = _adaptive_threshold(p[fwd_idx]) if fwd_idx else kappa
            else:
                thr = _adaptive_threshold(p)
        else:
            thr = kappa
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
                               cfg.keep_top, cfg.adaptive_threshold,
                               forward_only=cfg.forward_only_threshold)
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
