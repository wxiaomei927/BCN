"""BCN: Bayesian causal network with joint differentiable structure and CPD learning.

The package follows the method section of the paper:

* screening   -- Eq.2-3, group-lasso preselection and the symmetric mask C
* structure   -- Eq.4-6, Plackett-Luce ordering and edge sampling, Eq.18 gradients
* anm         -- Eq.7-10, neural additive noise model with a Gaussian mixture
* hsic        -- Eq.12-13, local mechanism independence constraint
* train       -- Eq.14-19, joint optimisation of structure and CPD parameters
* model       -- Eq.20-21, graph extraction, calibration and interventional inference
"""

from .anm import NeuralANM
from .hsic import local_independence
from .model import (
    interventional_moments,
    nll_on_data,
    residual_total_correlation,
    sample_intervention,
    topological_order,
)
from .screening import allowed_edges, screen
from .structure import build_graph, log_q_rho, sample_edges, sample_order
from .train import BCNConfig, BCNModel, extract_graph, train

__all__ = [
    "BCNConfig",
    "BCNModel",
    "NeuralANM",
    "allowed_edges",
    "build_graph",
    "extract_graph",
    "interventional_moments",
    "local_independence",
    "log_q_rho",
    "nll_on_data",
    "residual_total_correlation",
    "sample_edges",
    "sample_intervention",
    "sample_order",
    "screen",
    "topological_order",
    "train",
]
