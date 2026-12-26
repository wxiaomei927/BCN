"""BCN: Bayesian causal network with unified differentiable structure & CPD learning.

Modules:
  * screening   -- Eq.(2)-(3), 2-fold OOF Group-Lasso Delta-R^2 sparse screening
  * structure   -- Eq.(4)-(6), M-matrix log-det acyclicity barrier & strict DAG extraction
  * anm         -- Eq.(7)-(10), coupled ContinuousBCN & float64 NeuralANM + K-GMM
  * hsic        -- Eq.(12)-(13), exact vectorized pairwise edge-gated unbiased HSIC_u
  * pruning     -- Eq.(18)-(20), batched K-fold GMM-NLL Vuong pruning & acyclic orient
  * train       -- unified 3-stage differentiable learning & warm-start calibration
  * model       -- Eq.(21), topological order, NLL/TC evaluation & do-intervention
"""

from .anm import ContinuousBCN, NeuralANM
from .hsic import exact_pairwise_gated_hsic, local_independence
from .model import (
    interventional_moments,
    nll_on_data,
    residual_total_correlation,
    sample_intervention,
    topological_order,
)
from .pruning import cv_backward_prune, eq14_acyclic_orient, refine_dag_stage3
from .screening import allowed_edges, compute_oof_delta_r2, screen
from .structure import (
    dagma_logdet_grad_analytic,
    dagma_logdet_h,
    extract_strict_dag,
    has_directed_path,
    is_acyclic,
)
from .train import BCNConfig, BCNModel, train

__all__ = [
    "BCNConfig",
    "BCNModel",
    "ContinuousBCN",
    "NeuralANM",
    "allowed_edges",
    "compute_oof_delta_r2",
    "cv_backward_prune",
    "dagma_logdet_grad_analytic",
    "dagma_logdet_h",
    "eq14_acyclic_orient",
    "exact_pairwise_gated_hsic",
    "extract_strict_dag",
    "has_directed_path",
    "interventional_moments",
    "is_acyclic",
    "local_independence",
    "nll_on_data",
    "refine_dag_stage3",
    "residual_total_correlation",
    "sample_intervention",
    "screen",
    "topological_order",
    "train",
]
