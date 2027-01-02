r"""Unified 3-stage differentiable joint structure & CPD learning for BCN v2.

Core 6 methodology hyperparameters (matching paper equations):
  * Stage 1 (Eq. 2-3): lam_g, gamma       -- 2-fold OOF Group-Lasso Delta-R^2 screening
  * Stage 2 (Eq. 4-15): n_components, lam_s, lam_c -- M-matrix log-det central path
    with coupled Neural ANM + K-GMM + exact pairwise edge-gated unbiased HSIC_u
  * Stage 3 (Eq. 18-20): t_prune          -- batched K-fold direct GMM-NLL Vuong
    refinement, acyclicity-preserving orientation swap, and warm-start full-batch
    CPD calibration into float64 NeuralANM.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
import time
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch

from .anm import ContinuousBCN, NeuralANM, gaussian_mle_nll
from .hsic import exact_pairwise_gated_hsic
from .pruning import refine_dag_stage3
from .screening import allowed_edges, screen
from .structure import dagma_logdet_h, extract_strict_dag


# Fixed dimension-invariant DAGMA central path: (mu, s, n_steps, lr)
_CENTRAL_PATH: Tuple[Tuple[float, float, int, float], ...] = (
    (1.0, 2.0, 300, 0.020),
    (0.25, 1.5, 300, 0.015),
    (0.06, 1.2, 300, 0.010),
    (0.015, 1.0, 400, 0.005),
)


@dataclass
class BCNConfig:
    """Clean, minimal hyperparameter configuration for BCN v2."""

    # --- 6 core methodology hyperparameters (1-to-1 with paper equations) ---
    lam_g: float = 0.01       # Stage-1 Group-Lasso penalty (Eq. 2)
    gamma: float = 0.01       # Stage-1 held-out Delta-R^2 threshold (Eq. 3)
    n_components: int = 3     # GMM component count K (Eq. 9-10)
    lam_s: float = 0.01       # Stage-2 structural L1 sparsity weight (Eq. 14)
    lam_c: float = 0.05       # Stage-2/3 local unbiased HSIC_u weight (Eq. 14)
    t_prune: float = 2.0      # Stage-3 Vuong t-test pruning threshold (Eq. 19)

    # --- Architectural & calibration defaults ---
    hidden: int = 32          # Neural ANM hidden width (matches shared CPD fitter)
    w_thr: float = 0.07       # Initial DAG extraction weight threshold
    calib_steps: int = 450    # Stage-3 full-batch Eq.(10) calibration steps
    lr_calib: float = 0.012   # Stage-3 initial calibration learning rate
    seed: int = 0
    torch_threads: int = 0

    # --- Clean ablation switches (1-to-1 with Table 5 variants) ---
    use_screening: bool = True
    use_sparse_penalty: bool = True
    use_local_hsic: bool = True
    use_gmm: bool = True
    use_refine: bool = True
    two_stage: bool = False

    def tag(self) -> str:
        """Short identifier matching the ablation table."""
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
        if not self.use_refine:
            base += "-nRefine"
        if self.two_stage:
            base += "-2st"
        return base


@dataclass
class BCNModel:
    """Container holding the learned strictly acyclic DAG and calibrated CPD model."""

    graph: np.ndarray
    w_continuous: np.ndarray
    anm: NeuralANM
    edges: List[Tuple[int, int]] = field(default_factory=list)
    config: Optional[BCNConfig] = None
    stage_times: Dict[str, float] = field(default_factory=dict)

    def to_numpy_graph(self) -> np.ndarray:
        return self.graph


def _run_stage2_central_path(
    x_np: np.ndarray,
    c_mask: np.ndarray,
    cfg: BCNConfig,
    mse_only: bool = False,
) -> Tuple[np.ndarray, ContinuousBCN]:
    """Solve Stage-2 continuous coupled objective along the M-matrix central path."""
    n, d = x_np.shape
    x_t = torch.as_tensor(x_np, dtype=torch.float32)
    torch.manual_seed(cfg.seed)

    model = ContinuousBCN(
        d=d,
        c_mask=c_mask,
        hidden=cfg.hidden,
        n_components=cfg.n_components,
        sigma_min=0.05,
        seed=cfg.seed,
    )

    lam_s_eff = cfg.lam_s if cfg.use_sparse_penalty else 0.0
    lam_c_eff = (cfg.lam_c if cfg.use_local_hsic else 0.0) if not mse_only else 0.0
    batch_sz = min(n, 256)
    gen = torch.Generator().manual_seed(cfg.seed + 11)

    for mu, s_val, n_steps, lr in _CENTRAL_PATH:
        opt = torch.optim.Adam(model.parameters(), lr=lr)
        for _ in range(n_steps):
            if n > batch_sz:
                idx = torch.randperm(n, generator=gen)[:batch_sz]
                xb = x_t[idx]
            else:
                xb = x_t

            w_adj = model.adjacency()
            h_val, ok = dagma_logdet_h(w_adj, s=s_val)
            if not ok:
                with torch.no_grad():
                    model.w1.mul_(0.85)
                    model.w_lin.mul_(0.85)
                continue

            opt.zero_grad(set_to_none=True)
            resid = model.residuals(xb)
            if mse_only:
                nll = 0.5 * (resid ** 2).mean(dim=0).mean()
            elif cfg.use_gmm:
                nll = model.gmm_nll(resid).mean()
            else:
                nll = model.gauss_nll(resid).mean()

            reg = (
                lam_s_eff * w_adj.sum()
                + 0.02 * (model.w2 ** 2).sum()
                + 5e-4 * (w_adj ** 2).sum()
            ) / float(d)
            score = nll + reg

            if lam_c_eff > 0.0:
                h_loc = exact_pairwise_gated_hsic(xb, w_adj, resid, m_hsic=128)
                score = score + (lam_c_eff / 0.01) * h_loc

            loss = mu * score + h_val / float(d)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()

    with torch.no_grad():
        w_final = model.adjacency().numpy().astype(np.float64)
    return w_final, model


def _calibrate_cpd(
    anm: NeuralANM,
    x_np: np.ndarray,
    graph_star: np.ndarray,
    cfg: BCNConfig,
) -> NeuralANM:
    """Full-batch (n <= 4096) cosine-decayed Eq.(10) calibration on fixed DAG G*."""
    n = x_np.shape[0]
    x_t = torch.as_tensor(x_np, dtype=torch.float64)
    g_t = torch.as_tensor(graph_star, dtype=torch.float64)
    gen = torch.Generator().manual_seed(cfg.seed + 303)

    opt = torch.optim.Adam(anm.parameters(), lr=cfg.lr_calib)
    full_batch = n <= 4096
    n_steps = max(cfg.calib_steps, 0)
    for step in range(n_steps):
        frac = step / max(n_steps - 1, 1)
        cur_lr = cfg.lr_calib * (0.15 + 0.85 * 0.5 * (1.0 + math.cos(math.pi * frac)))
        for pg in opt.param_groups:
            pg["lr"] = cur_lr

        if full_batch:
            batch = x_t
        else:
            idx = torch.randperm(n, generator=gen)[:256]
            batch = x_t[idx]

        opt.zero_grad(set_to_none=True)
        if cfg.use_gmm:
            loss = anm.total_nll(batch, g_t)
        else:
            loss = gaussian_mle_nll(batch, g_t, anm)
        loss.backward()
        opt.step()
    return anm


def train(
    x: np.ndarray,
    cfg: Optional[BCNConfig] = None,
    c_mask: Optional[np.ndarray] = None,
    verbose: bool = False,
) -> BCNModel:
    """Run BCN v2 3-stage differentiable learning and return calibrated BCNModel."""
    if cfg is None:
        cfg = BCNConfig()

    if cfg.torch_threads > 0:
        torch.set_num_threads(cfg.torch_threads)

    x_np = np.asarray(x, dtype=np.float64)
    _, d = x_np.shape

    # --- Stage 1: 2-fold OOF Group-Lasso Delta-R^2 sparse screening (Eq. 2-3) ---
    t0 = time.perf_counter()
    if c_mask is None and cfg.use_screening:
        c_mask, _ = screen(
            x_np,
            lam_g=cfg.lam_g,
            gamma=cfg.gamma,
            hidden=cfg.hidden,
            seed=cfg.seed,
        )
    elif c_mask is None:
        c_mask = np.ones((d, d), dtype=np.float64)
        np.fill_diagonal(c_mask, 0.0)
    else:
        c_mask = np.asarray(c_mask, dtype=np.float64).copy()
        np.fill_diagonal(c_mask, 0.0)
    t_screen = time.perf_counter() - t0
    edges = allowed_edges(c_mask)

    # --- Stage 2: Coupled M-matrix log-det joint optimization (Eq. 4-15) ---
    t1 = time.perf_counter()
    w_cont, cont_model = _run_stage2_central_path(
        x_np, c_mask, cfg, mse_only=cfg.two_stage
    )
    g0 = extract_strict_dag(w_cont, thr=cfg.w_thr)
    t_joint = time.perf_counter() - t1

    if verbose:
        print(
            f"  [Stage 1] {t_screen:.1f}s (cand={len(edges)//2} pairs)  "
            f"[Stage 2] {t_joint:.1f}s (G0 edges={int(g0.sum())})",
            flush=True,
        )

    # --- Stage 3: Consistency refinement & warm-start calibration (Eq. 18-20) ---
    t2 = time.perf_counter()
    if cfg.use_refine and not cfg.two_stage:
        lam_c_eff = cfg.lam_c if cfg.use_local_hsic else 0.0
        do_prune = cfg.use_sparse_penalty and cfg.t_prune > 0.0
        graph_star = refine_dag_stage3(
            x_np,
            g0,
            lam_c=lam_c_eff,
            t_prune=cfg.t_prune,
            k_folds=5,
            k_comp=cfg.n_components,
            use_gmm=cfg.use_gmm,
            do_prune=do_prune,
            do_orient=True,
            seed=cfg.seed,
        )
    else:
        graph_star = g0
    t_refine = time.perf_counter() - t2

    t3 = time.perf_counter()
    if cfg.two_stage:
        anm = NeuralANM(
            d=d,
            hidden=cfg.hidden,
            n_components=cfg.n_components,
            sigma_min=1e-3,
            seed=cfg.seed + 17,
            use_skip=True,
        )
    else:
        anm = cont_model.to_neural_anm(
            graph_star=graph_star,
            w_stage2=w_cont,
            x_fit=x_np,
            sigma_min=1e-3,
            seed=cfg.seed + 17,
        )
    anm = _calibrate_cpd(anm, x_np, graph_star, cfg)
    t_cpd = time.perf_counter() - t3
    t_calib_total = t_refine + t_cpd

    if verbose:
        print(
            f"  [Stage 3] refine={t_refine:.1f}s + calib={t_cpd:.1f}s "
            f"(G* edges={int(graph_star.sum())})",
            flush=True,
        )

    return BCNModel(
        graph=graph_star,
        w_continuous=w_cont,
        anm=anm,
        edges=edges,
        config=cfg,
        stage_times={
            "screening": round(t_screen, 4),
            "joint": round(t_joint, 4),
            "refinement": round(t_refine, 4),
            "cpd_calib": round(t_cpd, 4),
            "calibration": round(t_calib_total, 4),
        },
    )
