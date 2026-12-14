"""
    Model Free Differentiable Structure Learning

    This version computes directed graph reachability via generalized Bellman-Ford algorithm with differentiable fuzzy 
    logic operations defined in the logarithmic domain.
"""
from typing import List, Optional, Generator, Callable, Tuple, Union
import math

import numpy as np
import networkx as nx
import torch
from torch import Tensor
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import torch.autograd as autograd
from tqdm import tqdm
import plotext as plt
from prettytable import PrettyTable

from mtl_loss.weight_methods import METHODS
from sampling import HamiltonianMonteCarlo, DiscreteLongevianProposal
from utils import is_dag, register_hook, get_x_delta, draw_dag, graph2dag


EPSILON = 1e-8
LOGZERO = -300.0   # Logarithm of zero
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'


class ModelFreeDAG(nn.Module):
    """
    Base class for Model-Free DAGs. Defines an weighted adjacency matrix as parameters and implements
        (1) differentiable directed graph reachability computation, and
        (2) differentiable d-separation / d-connection computation.
    """
    def __init__(self, 
                 n: int, 
                 mask: Optional[Tensor] = None, 
                 alpha: float = 1.0,
                 init_method: str = 'normal',
                 init_center: float = -4.0,
                 init_scale: float = 0.1,
                 binary_threshold: float = 0.5,
                 max_path_length: int = 9,
                 use_cache: bool = True,
                 reuse_R_for_U: bool = False,
                 device: str = DEVICE
        ):
        """
        Args:
            n (int): Number of nodes in the graph.
            mask (torch.Tensor): If specified, edges with mask=0 will be set to zero and not learnable.
            alpha (float): Hyperparameter for the LogMeanExp (LME) logarithmic t-conorm operation.
            init_method (str): Initialization method for the weights. Options: 'normal', 'uniform'.
            init_center (float): Center for the weights initialization (mean for normal, range for uniform).
            init_scale (float): Scaling factor for the weights initialization (std for normal, range for uniform).
            binary_threshold (float): Threshold (in [0, 1] space) for converting the fuzzy values to binary values.
            max_path_length (int): Maximum path length for the Bellman-Ford algorithm. Set to smaller value to save memory.
            use_cache (bool): Whether to cache the reachability matrix for faster inference.
            reuse_R_for_U (bool): If true, reuse the reachability matrix for unreachability computation. Otherwise, perform separate Bellman-Ford computation.
            device (str): Device to run the model on.
        """
        super(ModelFreeDAG, self).__init__()

        assert init_method in ['normal', 'uniform'], "Invalid initialization method."

        self.n = n
        self.alpha = alpha
        self.init_method = init_method
        self.init_center = init_center
        self.init_scale = init_scale
        self.binary_threshold = binary_threshold
        self.max_path_length = max_path_length
        self.use_cache = use_cache
        self.reuse_R_for_U = reuse_R_for_U
        self.device = device

        # DAG raw weighted adjacency matrix
        self.weights = nn.Parameter(self._log_zeros((n, n)), requires_grad=True)
        # Mask
        mask = mask.to(device) if mask is not None else (1 - torch.eye(n, device=device))
        self.register_buffer('mask', mask)   # Don't update but keep in state_dict
        self.mask = mask
        # Other commonly used tensors. Create once and put on device and reuse.
        self.I = torch.eye(self.n, device=self.device)
        self.log_zero_n_n = self._log_zeros((self.n, self.n))
        self.log_zero_n_n_n = self._log_zeros((self.n, self.n, self.n))
        # Cache
        self._R_cache = {}

        # Initialize weights
        # self.init_weights()

    def init_weights(self, init_weights: Optional[Tensor] = None) -> None:
        """
        Initialize weights. If init_weights is specified, then the weights will be set to the given values.
        Note that the weights are in the logarithmic domain. Hence their values shall be negative.
        """
        if init_weights is None:
            if self.init_method == 'normal':
                self.weights.data.normal_(self.init_center, self.init_scale)
            elif self.init_method == 'uniform':
                self.weights.data.uniform_(-self.init_scale + self.init_center, self.init_scale + self.init_center)
        else:
            self.weights.data = init_weights
        # Set diagonal to LOGZERO and not learnable
        self.weights.data.fill_diagonal_(LOGZERO)
        # # Ensure the weights are negative - clamp to avoid positive values
        # self.weights.data = torch.clamp(self.weights.data, max=0)

    def _log_zeros(self, size: Tuple[int, ...]) -> Tensor:
        """
        Create a tensor of zeros in the logarithmic domain.
        """
        return torch.full(size, LOGZERO, device=self.device)
        
    """
    The following methods define the differentiable fuzzy logic operations in the logarithmic domain.
    These are adapted from the paper: 
        "logLTN: Differentiable Fuzzy Logic in the Logarithm Space"
        https://arxiv.org/abs/2306.14546
    """
    def land(self, inputs: Tensor, dim: int = 0):
        """
        Compute the logical AND of the input tensor along the specified dimension. Use Log-Product t-norm:
            log(a AND b) = log(a) + log(b)
        Note that the input tensor is expected to be in the logarithmic domain, and the output is also in log space.
        Hence, the computation is simply a sum.
        """
        # assert torch.all(inputs <= 0), "Input tensor must be in the logarithmic domain."
        return torch.sum(inputs, dim=dim)
        
    def lor(self, inputs: Tensor, dim: int = 0):
        """
        Adapted from Eq. (11) in the paper.
        Compute the logical OR of the input tensor along the specified dimension. Use LogMeanExp (LME) t-conorm:
            log(x_1 OR ... OR x_m) = tau * ( C + log( sum_{i=1}^m exp(x_i / tau - C) / m ) )
        where C = max_i (x_i / tau), tau = alpha / log(m), and alpha is the user-specified hyperparameter controlling 
        the tightness of the bound:
            max(x) - alpha <= log(a OR b) <= max(x)
        
        Note that the input tensor is expected to be in the logarithmic domain, and the output is also in log space.
        """
        # assert torch.all(inputs <= 0), "Input tensor must be in the logarithmic domain."
        m = inputs.shape[dim]  # Number of inputs may be different from self.n
        # Compute tau and C
        tau = self.alpha / math.log(m)
        C = torch.max(inputs / tau, dim=dim, keepdim=True).values
        # Exp -> Mean -> Log
        exp = torch.exp(inputs / tau - C)
        mean = torch.sum(exp, dim=dim) / m
        log = tau * (C.squeeze(dim) + torch.log(mean))
        return log

    def lall(self, inputs: Tensor, dim: int = 0, reduction: str = 'sum'):
        """
        Compute the universal quantification aggregation of the input tensor alone the specified dimension.
        Use Log-Product t-norm. 
        In addition allows for sum or mean reduction. If reduction='mean', this implements the batch-size invariant aggregator
            as described in Eq. (15) in the paper.
        """
        # assert torch.all(inputs <= 0), "Input tensor must be in the logarithmic domain."
        assert reduction in ['sum', 'mean'], "Invalid reduction method."
        val = self.land(inputs, dim=dim)
        if reduction == 'mean':
            val /= inputs.shape[dim]
        return val
    
    def lexist(self, inputs: Tensor, dim: int = 0):
        """
        Compute the existential quantification aggregation of the input tensor along the specified dimension.
        Use LogMeanExp t-conorm.
        """
        # assert torch.all(inputs <= 0), "Input tensor must be in the logarithmic domain."
        return self.lor(inputs, dim=dim)
    
    """
    The following methods define the differentiable graph reachability computation. The algorithm is inspired by the paper
        "Neural Bellman-Ford Networks: A General Graph Neural Network Framework for Link Prediction"
        https://arxiv.org/abs/2106.06935
    """
    def W(self, log_probs: Tensor = None, exclude_node: Optional[Union[int, tuple[int]]] = None):
        """
        Get the edge log-probabilities (log-sigmoid)
        Args:
            log_probs (torch.Tensor): If specified, will use the given log-probabilities instead of the learned weights.
            exclude_node (int or tuple[int]): If specified, will exclude the given node(s) from the graph.
        Returns:
            torch.Tensor: Log-probabilities of the edges.
        """
        # Check that the weights don't have NaN or Inf values
        # assert torch.all(torch.isfinite(self.weights)), \
        #     "Encountered NaN or Inf values in the weights. Check if the optimization is correctly set up, e.g., if the gradients are exploding."
        # Log-sigmoid
        log_probs = F.logsigmoid(self.weights) if log_probs is None else log_probs
        # Apply mask to exclude edges that cannot exist. Put log-zero for the excluded edges.
        log_probs = log_probs * self.mask + (1 - self.mask) * LOGZERO
        # Exclude node k, if specified. Set the log-probabilities to log-zero for the edges connected to node k.
        if exclude_node is not None:
            # assert isinstance(exclude_node, int) and 0 <= exclude_node < self.n, f"Invalid node k to exclude: {exclude_node}."
            assert isinstance(exclude_node, (int, tuple)), "Invalid exclude_node type. Must be int or tuple of ints."
            if isinstance(exclude_node, int):
                exclude_node = (exclude_node,)
            assert all([0 <= k < self.n for k in exclude_node]), f"Invalid node k to exclude: {exclude_node}."
            for w in exclude_node:
                exclude_node_mask = torch.ones_like(log_probs)
                exclude_node_mask[w, :] = 0
                exclude_node_mask[:, w] = 0
                log_probs = log_probs * exclude_node_mask + (1 - exclude_node_mask) * LOGZERO
        return log_probs
    
    def W_not(self, log_probs: Tensor = None, exclude_node: Optional[Union[int, tuple[int]]] = None):
        """
        Get the edge log-probabilities of the edges not existing (log-1 - log-sigmoid)
        Args:
            log_probs (torch.Tensor): If specified, will use the given log-probabilities of EXISTING EDGES instead of the learned weights.
            exclude_node (int or tuple[int]): If specified, will exclude the given node(s) from the graph.
        Returns:
            torch.Tensor: Log-probabilities of the edges not existing.
        """
        # Stable Log-Negation: log( 1 - sigmoid(weights) ) = logsigmoid(weights) - weights
        log_probs_not = F.logsigmoid(self.weights) - self.weights if log_probs is None else torch.log(1 - torch.exp(log_probs))
        # Apply mask to INCLUDE edges that cannot exist. Put 0 for the excluded edges (equiv. to 1 in real space).
        log_probs_not = log_probs_not * self.mask + (1 - self.mask) * 0
        # Exclude node k, if specified. Set the log-probabilities to 0 for the edges connected to node k.
        if exclude_node is not None:
            assert isinstance(exclude_node, (int, tuple)), "Invalid exclude_node type. Must be int or tuple of ints."
            if isinstance(exclude_node, int):
                exclude_node = (exclude_node,)
            assert all([0 <= k < self.n for k in exclude_node]), f"Invalid node k to exclude: {exclude_node}."
            for w in exclude_node:
                exclude_node_mask = torch.ones_like(log_probs_not)
                exclude_node_mask[w, :] = 0
                exclude_node_mask[:, w] = 0
                log_probs_not = log_probs_not * exclude_node_mask + (1 - exclude_node_mask) * 0
        # In case the given log_probs are extremely large, which could lead to log(0) = -inf or NaN, replace them with LOGZERO
        log_probs_not.nan_to_num_(nan=LOGZERO, neginf=LOGZERO)
        return log_probs_not

    def _bellman_ford(self, R: Tensor, W: Tensor) -> Tensor:
        """
        One iteration of generalized Bellman-Ford message passing.
        Args:
            R (torch.Tensor): Log reachability matrix of order l.
            W (torch.Tensor): Edge log-probabilities.
        Returns:
            torch.Tensor: Updated log reachability matrix of order l+1.
        """
        # Given u, v, compute R(u, x) AND W(x, v) for all x, then OR over x to get RW(u, v)
        # Broadcast R and W into indices [u, x, v]
        R_expanded = R.unsqueeze(-1).expand(-1, -1, self.n)   # [u, x] -> [u, x, v]    
        W_expanded = W.unsqueeze(0).expand(self.n, -1, -1)    # [x, v] -> [u, x, v]     
        RW_expanded = self.land(torch.stack([R_expanded, W_expanded]), dim=0)   # [u, x, v]
        RW = self.lor(RW_expanded, dim=1)  # [u, x, v] -> [u, v]
        # Taking OR with the previous reachability - kind of like residual connection
        R_new = self.lor(torch.stack([R, RW]), dim=0)    # [u, v]
        return R_new
    
    def _R(self, log_probs: Tensor = None, exclude_node: Optional[Union[int, tuple[int]]] = None) -> Tensor:
        """
        Compute fuzzy-logic graph reacheability matrix in log space.
        Args:
            log_probs (torch.Tensor): Log-probabilities of the edges. If not specified, will use the learned weights.
            exclude_node (int or tuple[int]): If specified, will exclude the given node(s) from the graph.
        Returns:
            torch.Tensor: Log reachability matrix.
        """
        W = self.W(exclude_node=exclude_node, log_probs=log_probs)
        # Initial reachability / boundary condition - Identity matrix in log space
        R = (1 - self.I) * LOGZERO
        # Execute n iterations of the Bellman-Ford algorithm
        path_length = min(self.n, self.max_path_length)
        for i in range(path_length):
            R = self._bellman_ford(R, W)
        return R
    
    def R(self, log_probs: Tensor = None, exclude_node: Optional[Union[int, tuple[int]]] = None) -> Tensor:
        """
        Reuse cached reachability matrix if available, otherwise compute and cache the reachability matrix.
        Remember to clear the cache whenever the weights are updated.
        """
        if not self.use_cache:
            return self._R(log_probs=log_probs, exclude_node=exclude_node)
        if log_probs is not None:
            return self._R(log_probs=log_probs, exclude_node=exclude_node)
        key = f"{exclude_node}"
        if key not in self._R_cache:
            self._R_cache[key] = self._R(log_probs=log_probs, exclude_node=exclude_node)
        return self._R_cache[key]

    def _bellman_ford_neg(self, U: Tensor, W_not: Tensor) -> Tensor:
        """
        One iteration of generalized Bellman-Ford message passing, but negative computations for computing UNreachability.
        Args:
            U (torch.Tensor): Log unreachability matrix of order l.
            W_not (torch.Tensor): Log probabilities of the edges not existing.
        Returns:
            torch.Tensor: Updated log unreachability matrix of order l+1.    
        """
        # Given x, y, compute U(x, u) OR W_not(u, y) for all u, then AND over u to get UW_not(x, y)
        # Broadcast U and W_not into indices [x, u, y]
        U_expanded = U.unsqueeze(-1).expand(-1, -1, self.n)   # [x, u] -> [x, u, _]
        W_not_expanded = W_not.unsqueeze(0).expand(self.n, -1, -1)    # [u, y] -> [_, u, y]
        UW_not_expanded = self.lor(torch.stack([U_expanded, W_not_expanded], dim=-1), dim=-1)   # [x, u, y]
        # UW_not = self.land(UW_not_expanded, dim=1)  # [x, u, y] -> [x, y]
        UW_not = self.lall(UW_not_expanded, dim=1, reduction='mean')  # [x, u, y] -> [x, y]. Use mean reduction here to ensure batch size invariance
        # Taking AND with the previous unreachability - residual connection
        U_new = self.land(torch.stack([U, UW_not], dim=-1), dim=-1)    # [x, y]
        # Try using MIN operator instead of PRODUCT for the residual connection for numerical stability
        # U_new = torch.min(torch.stack([U, UW_not], dim=-1), dim=-1).values
        return U_new
        # return UW_not

    def _U(self, log_probs: Tensor = None, exclude_node: Optional[Union[int, tuple[int]]] = None) -> Tensor:
        """
        Compute fuzzy-logic graph unreachability matrix in log space.
        Args:
            log_probs (torch.Tensor): Log-probabilities of the edges. If not specified, will use the learned weights.
            exclude_node (int or tuple[int]): If specified, will exclude the given node(s) from the graph.
        Returns:
            torch.Tensor: Log unreachability matrix.
        """
        if not self.reuse_R_for_U:
            W_not = self.W_not(exclude_node=exclude_node, log_probs=log_probs)
            # Make W_not diagonal to be log zero - equivalent to adding self-loops to W
            # W_not.fill_diagonal_(LOGZERO)
            # Initial unreachability - 1[x != y]
            U = self.I * LOGZERO
            # Execute n iterations of the Bellman-Ford algorithm
            path_length = min(self.n, self.max_path_length)
            for i in range(path_length):
                U = self._bellman_ford_neg(U, W_not)
        else:
            # Reuse reachability matrix for unreachability computation
            R = self.R(log_probs=log_probs, exclude_node=exclude_node)
            # Take log(1 - exp(R))
            U = torch.log(1 - torch.exp(R))
        return U

    def U(self, log_probs: Tensor = None, exclude_node: Optional[Union[int, tuple[int]]] = None) -> Tensor:
        """
        Reuse cached unreachability matrix if available, otherwise compute and cache the unreachability matrix.
        Remember to clear the cache whenever the weights are updated.
        """
        if not self.use_cache or log_probs is not None:
            return self._U(log_probs=log_probs, exclude_node=exclude_node)
        key = f"U_{exclude_node}"
        if key not in self._R_cache:
            self._R_cache[key] = self._U(log_probs=log_probs, exclude_node=exclude_node)
        return self._R_cache[key]

    def clear_cache(self):
        """
        Clear the cached reachability and unreachability matrices.
        """
        self._R_cache.clear()

    """
    The following methods define the low-order differentiable d-separation / d-connection computation.
    """
    def d_connection_0(self, log_probs: Tensor = None, exclude_node: Optional[Union[int, tuple[int]]] = None) -> Tensor:
        """
        Compute all pairs (u, v) 0-th order d-connection lower bound matrix in logarithmic space.
        Args:
            log_probs (torch.Tensor): Log-probabilities of the edges. If not specified, will use the learned weights.
            exclude_node (int or tuple[int]): If specified, will exclude the given node(s) from the graph.
        Returns:
            torch.Tensor: 0-th order d-connection matrix, of shape (n, v), indexed by [u, v].
        """
        # Reachabilityu matrix
        R = self.R(log_probs=log_probs, exclude_node=exclude_node)  # [u, v]
        # Placeholdr for the common ancestor tensor - ca(a, u, v) = 1 iff a is a common ancestor of u and v
        # ca = self._log_zeros((self.n, self.n, self.n))  # [a, u, v]
        # Find the common ancestors
        a_to_all_u = R.reshape(self.n, self.n, 1).expand(-1, -1, self.n)  # [a, u, _]
        a_to_all_v = R.reshape(self.n, 1, self.n).expand(-1, self.n, -1)  # [a, _, v]
        # AND - u and v being both reachable from a
        ca = self.land(torch.stack([a_to_all_u, a_to_all_v]), dim=0)  # [a, u, v]
        # OR over a - at least one common ancestor
        d_con_0 = self.lor(ca, dim=0)

        # Fix degenerate case when u = v. u and v always d-connect with each other.
        d_con_0.fill_diagonal_(0)  # Set diagonal to zero - 1 in exp space

        return d_con_0
    
    def d_connection_1(self, w: int, log_probs: Tensor = None, exclude_node: Optional[Union[int, tuple[int]]] = None) -> Tensor:
        """
        Compute all pairs (u, v) 1-st order d-connection lower bound matrix conditioned on the given node w in logarithmic space.
        Args:
            w (int): The conditioning node w.
            log_probs (torch.Tensor): Log-probabilities of the edges. If not specified, will use the learned weights.
            exclude_node (int or tuple[int]): If specified, will exclude the given node(s) from the graph.
        Returns:
            torch.Tensor: 1-st order d-connection matrix, of shape (n, n), indexed by [u, v].
        """
        exclude_node = (exclude_node,) if isinstance(exclude_node, int) else exclude_node
        assert exclude_node is None or w not in exclude_node, "The conditioning node w cannot be excluded."
        # Meta-comment on the notation in following comments:
        #   [] - index variables in the matrix, e.g. [u, v]
        #   () - shape of the matrix, e.g. (n, n)

        # Reachability matrix in G
        R = self.R(log_probs=log_probs, exclude_node=exclude_node)

        # Step 1: Check whether u and v have any backdoor connecting paths that do not involve w
        d_con_0_not_w = self.d_connection_0(log_probs=log_probs, exclude_node=(w,) + exclude_node if exclude_node is not None else w)  # [u, v]

        # Step 2: Check whether u has any unblocked frontdoor path to w. Vice versa for v.
        # All nodes reachable to w
        w_reachable_from_all = R[:, w]  # [a] or [b]
        # u (or v) d-connects with all nodes a (or b) except w, in subgraph G \ {w}
        uv_d_con_to_all_except_w = torch.cat([d_con_0_not_w[:, :w], d_con_0_not_w[:, w+1:]], dim=1)  # Shape (n, n-1), index [u, a] (or [v, b])
        # All nodes a (or b), except w, being reachable to w
        w_reachable_from_all_except_w = torch.cat([w_reachable_from_all[:w], w_reachable_from_all[w+1:]], dim=0)  # Shape (n-1), index [a] (or [b])
        w_reachable_from_all_except_w = w_reachable_from_all_except_w.reshape(1, -1).expand(self.n, -1)  # Shape (n, n-1), index [_, a] (or [_, b])
        # Logical AND - u (or v) has open frontdoor path to w, via a (or b)
        uv_frontdoor_open_via_ab = self.land(torch.stack([uv_d_con_to_all_except_w, w_reachable_from_all_except_w]), dim=0)  # Shape (n, n-1), index [u, a] (or [v, b])
        # Existential quantification over all a (or b) - at least one open frontdoor path between u (or v) and w
        uv_frontdoor_open = self.lexist(uv_frontdoor_open_via_ab, dim=1)  # Shape (n), index [u] (or [v])
        # Create meshgrid to separate u and v
        u_frontdoor_open, v_frontdoor_open = torch.meshgrid(uv_frontdoor_open, uv_frontdoor_open, indexing='ij')  # Shape (n, n)
        # Logical AND - u and v is connected via some open frontdoor through w
        u_frontdoor_v = self.land(torch.stack([u_frontdoor_open, v_frontdoor_open]), dim=0)  # Shape (n, n), index [u, v]

        # Step 3: Final logical OR between backdoor and frontdoor paths
        d_con_1 = self.lor(torch.stack([d_con_0_not_w, u_frontdoor_v]), dim=0)  # [u, v]

        # Fix degenerate case when u = v. u and v always d-connect with each other excpet when u = v = w (fixed next)
        d_con_1.fill_diagonal_(0)   # Set diagonal to zero - 1 in exp space
        # Fix degenerate case when u = w or v = w. They should be considered always d-separated (independent) because 
        #   a RV is always independent of a constant.
        d_con_1[:, w] = LOGZERO
        d_con_1[w, :] = LOGZERO

        return d_con_1

    def d_connection_2(self, w: int, x: int, log_probs: Tensor = None) -> Tensor:
        """
        Compute all iars (u, v) 2-nd order d-connection matrix conditioned on the given nodes w and x in logarithmic space.
        Args:
            w (int): The conditioning node w.
            x (int): The conditioning node x.
            log_probs (torch.Tensor): Log-probabilities of the edges. If not specified, will use the learned weights.
        Returns:
            torch.Tensor: 2-nd order d-connection matrix, of shape (n, n), indexed by [u, v].
        """
        assert w != x, "The conditioning nodes w and x must be different."
        # WLOG, make sure w < x
        if w > x:
            w, x = x, w

        # Meta-comment on the notation in following comments:
        #   [] - index variables in the matrix, e.g. [u, v]
        #   () - shape of the matrix, e.g. (n, n)

        # Reachability matrix in G
        R = self.R(log_probs=log_probs)

        # Step 1: Check if u and v are 0-order d-connecting without w and x
        d_con_0_not_wx = self.d_connection_0(log_probs=log_probs, exclude_node=(w, x))  # [u, v]

        # Step 2: Check if u and v are 1-order d-connecting given w without x, or given w without x
        d_con_1_on_w_not_x = self.d_connection_1(w, log_probs=log_probs, exclude_node=x)  # [u, v]
        d_con_1_on_x_not_w = self.d_connection_1(x, log_probs=log_probs, exclude_node=w)  # [u, v]

        # Step 3: Check if u and v are 2-order d-connecting via some frontdoor path through w and x
        
        # Part A: d-connecting path from u to w via any mediator a
        # u d-connects with all nodes a except w, in subgraph G \ {w}
        d_con_0_not_w = self.d_connection_0(log_probs=log_probs, exclude_node=w)  # [u, a], (n, n)
        d_con_0_not_w = torch.cat([d_con_0_not_w[:, :w], d_con_0_not_w[:, w+1:]], dim=1)  # [u, a], (n, n-1)
        # All nodes a, except w, being reachable to w
        w_reachable_from_all = R[:, w]  # [a], (n)
        w_reachable_from_a_except_w = torch.cat([w_reachable_from_all[:w], w_reachable_from_all[w+1:]], dim=0)  # [a], (n-1)
        w_reachable_from_a_except_w = w_reachable_from_a_except_w.reshape(1, -1).expand(self.n, -1)  # [_, a], (n, n-1)
        # Logical AND - u has open frontdoor path to w, via a
        uw_frontdoor_open_via_a = self.land(torch.stack([d_con_0_not_w, w_reachable_from_a_except_w]), dim=1)  # [u, a], (n, n-1)
        # Existential quantification over all a - at least one open frontdoor path between u and w
        uw_frontdoor_open = self.lexist(uw_frontdoor_open_via_a, dim=1)  # [u], (n)
        
        # Part B: d-connecting path from v to x via any mediator b
        # v d-connects with all nodes b except x, in subgraph G \ {x}
        d_con_0_not_x = self.d_connection_0(log_probs=log_probs, exclude_node=x)  # [v, b], (n, n)
        d_con_0_not_x = torch.cat([d_con_0_not_x[:, :x], d_con_0_not_x[:, x+1:]], dim=1)  # [v, b], (n, n-1)
        # All nodes b, except x, being reachable to x
        x_reachable_from_all = R[:, x]  # [b], (n)
        x_reachable_from_b_except_x = torch.cat([x_reachable_from_all[:x], x_reachable_from_all[x+1:]], dim=0)  # [b], (n-1)
        x_reachable_from_b_except_x = x_reachable_from_b_except_x.reshape(1, -1).expand(self.n, -1)  # [_, b], (n, n-1)
        # Logical AND - v has open frontdoor path to x, via b
        xv_frontdoor_open_via_b = self.land(torch.stack([d_con_0_not_x, x_reachable_from_b_except_x]), dim=1)  # [v, b], (n, n-1)
        # Existential quantification over all b - at least one open frontdoor path between v and x
        xv_frontdoor_open = self.lexist(xv_frontdoor_open_via_b, dim=1)  # [v], (n)

        # Part C: d-connecting path between w and x, via mediator c and d
        # all nodes c d-connects with all nodes d, except w and x
        d_con_0_not_wx = self.d_connection_0(log_probs=log_probs, exclude_node=(w, x))  # [c, d], (n, n)
        d_con_0_not_wx = torch.cat([d_con_0_not_wx[:w, :], d_con_0_not_wx[w+1:x, :], d_con_0_not_wx[x+1:, :]], dim=0)  # [c, d], (n-2, n)
        d_con_0_not_wx = torch.cat([d_con_0_not_wx[:, :w], d_con_0_not_wx[:, w+1:x], d_con_0_not_wx[:, x+1:]], dim=1)  # [c, d], (n-2, n-2)
        # All nodes c, except w and x, being reachable to w
        w_reachable_from_c_except_wx = torch.cat([w_reachable_from_all[:w], w_reachable_from_all[w+1:x], w_reachable_from_all[x+1:]], dim=0)  # [c], (n-2)
        w_reachable_from_c_except_wx = w_reachable_from_c_except_wx.reshape(-1, 1).expand(-1, self.n - 2)  # [c, _], (n-2, n-2)
        # All nodes d, except w and x, being reachable to x
        x_reachable_from_d_except_wx = torch.cat([x_reachable_from_all[:w], x_reachable_from_all[w+1:x], x_reachable_from_all[x+1:]], dim=0)  # [d], (n-2)
        x_reachable_from_d_except_wx = x_reachable_from_d_except_wx.reshape(1, -1).expand(self.n - 2, -1)  # [_, d], (n-2, n-2)
        # Logical AND - frontdoor path w - c - d - x
        wcdx_frontdoor_open = self.land(torch.stack([d_con_0_not_wx, w_reachable_from_c_except_wx, x_reachable_from_d_except_wx]), dim=0)  # [c, d], (n-2, n-2)
        # Existential quantification over all c and d - at least one open frontdoor path between w and x
        wx_frontdoor_open = self.lexist(wcdx_frontdoor_open, dim=1)  # [c], (n-2)
        wx_frontdoor_open = self.lexist(wx_frontdoor_open, dim=0)  # [], scalar

        # Part A and B and C:
        # Create meshgrid to separate u and v
        uw_frontdoor_open, xv_frontdoor_open = torch.meshgrid(uw_frontdoor_open, xv_frontdoor_open, indexing='ij')  # [u, _] and [_, v], (n, n)
        # Logical AND
        wx_frontdoor_open = wx_frontdoor_open.expand(self.n, self.n)  # [_, _], (n, n)
        uv_frontdoor = self.land(torch.stack([uw_frontdoor_open, xv_frontdoor_open, wx_frontdoor_open]), dim=0)  # [u, v], (n, n)

        # Final logical OR between 0-order, 1-order, and 2-order d-connecting paths
        d_con_2 = self.lor(torch.stack([d_con_0_not_wx, d_con_1_on_w_not_x, d_con_1_on_x_not_w, uv_frontdoor]), dim=0)

        # Fix degenerate case when u = v. u and v always d-connect with each other excpet when u = v = w or u = v = x (fixed next)
        d_con_2.fill_diagonal_(0)   # Set diagonal to zero - 1 in exp space
        # Fix degenerate case when u = w or v = w or u = x or v = x. They should be considered always d-separated (independent) because
        #  a RV is always independent of a constant.
        d_con_2[:, w] = LOGZERO
        d_con_2[w, :] = LOGZERO
        d_con_2[:, x] = LOGZERO
        d_con_2[x, :] = LOGZERO

        return d_con_2

    def d_separation_0(self, log_probs: Tensor = None, exclude_node: Optional[Union[int, tuple[int]]] = None) -> Tensor:
        """
        Compute all pairs (u, v) 0-th order d-separation lower bound matrix in logarithmic space.
        Args:
            log_probs (torch.Tensor): Log-probabilities of the edges. If not specified, will use the learned weights.
            exclude_node (int or tuple[int]): If specified, will exclude the given node(s) from the graph.
        Returns:
            torch.Tensor: 0-th order d-separation matrix, of shape (n, v), indexed by [u, v].
        """
        # Unreachability matrix
        U = self.U(log_probs=log_probs, exclude_node=exclude_node)  # [u, v]
        # Placeholdr for the negative common ancestor tensor - nca(a, u, v) = 1 iff a is NOT a common ancestor of u and v
        a_nto_all_u = U.reshape(self.n, self.n, 1).expand(-1, -1, self.n)  # [a, u, _]
        a_nto_all_v = U.reshape(self.n, 1, self.n).expand(-1, self.n, -1)  # [a, _, v]
        # OR - either u or v being unreachble from a
        nca = self.lor(torch.stack([a_nto_all_u, a_nto_all_v], dim=-1), dim=-1)  # [a, u, v]
        # AND over all a - no common ancestor between u and v
        d_sep_0 = self.land(nca, dim=0)   # [u, v]

        # Fix degenerate case when u = v. u and v always NOT d-separated with each other
        d_sep_0.fill_diagonal_(LOGZERO)  # Set diagonal to LOGZERO - 0 in real space
        
        return d_sep_0
    
    def d_separation_1(self, w: int, log_probs: Tensor = None, exclude_node: Optional[Union[int, tuple[int]]] = None) -> Tensor:
        """
        Compute all pairs (u, v) 1-st order d-separation lower bound matrix conditioned on the given node w in logarithmic space.
        Args:
            w (int): The conditioning node w.
            log_probs (torch.Tensor): Log-probabilities of the edges. If not specified, will use the learned weights.
            exclude_node (int or tuple[int]): If specified, will exclude the given node(s) from the graph.
        """
        exclude_node = (exclude_node,) if isinstance(exclude_node, int) else exclude_node
        assert exclude_node is None or w not in exclude_node, "The conditioning node w cannot be excluded."
        # Meta-comment on the notation in following comments:
        #   [] - index variables in the matrix, e.g. [u, v]
        #   () - shape of the matrix, e.g. (n, n)

        # Unreachability matrix in G
        U = self.U(log_probs=log_probs, exclude_node=exclude_node)

        # Step 1: Check whether u and v are 0th-order d-separated in subgraph G \ {w}. This must be true for u and v to be d-separated given w.
        d_sep_0_without_w = self.d_separation_0(log_probs=log_probs, exclude_node=(w,) + exclude_node if exclude_node is not None else w)  # [u, v]

        # Step 2: Check whether all frontdoor paths from u to w are blocked. Vice versa for u to w.
        # All nodes being unreachble to w
        w_unreachable_from_all = U[:, w]  # [a] or [b]
        # u (or v) 0-th order d-separated with all nodes a (or b), except w, in subgraph G \ {w}.
        uv_d_sep_to_all_except_w = torch.cat([d_sep_0_without_w[:, :w], d_sep_0_without_w[:, w+1:]], dim=1)  # Shape (n, n-1), index [u, a] (or [v, b])
        # w being unreachable from all nodes a (or b), except w
        w_unreachable_from_all_except_w = torch.cat([w_unreachable_from_all[:w], w_unreachable_from_all[w+1:]], dim=0)  # Shape (n-1), index [a] (or [b])
        w_unreachable_from_all_except_w = w_unreachable_from_all_except_w.reshape(1, -1).expand(self.n, -1)  # Shape (n, n-1), index [_, a] (or [_, b])

        # Logical OR - The front door path, u <-> a --> w, is blocked
        uv_frontdoor_blocked_via_ab = self.lor(torch.stack([uv_d_sep_to_all_except_w, w_unreachable_from_all_except_w], dim=-1), dim=-1)  # Shape (n, n-1), index [u, a] (or [v, b])
        # Universal quantification over all a (or b) - all frontdoor paths between u (or v) and w are blocked
        uv_frontdoor_blocked = self.lall(uv_frontdoor_blocked_via_ab, dim=1, reduction="sum")  # Shape (n), index [u] (or [v])
        # Create meshgrid to separate u and v
        u_frontdoor_blocked, v_frontdoor_blocked = torch.meshgrid(uv_frontdoor_blocked, uv_frontdoor_blocked, indexing='ij')
        # Logical OR - Either the frontdoor u <-> w is blocked or the frontdoor v <-> w is blocked
        u_blocked_v = self.lor(torch.stack([u_frontdoor_blocked, v_frontdoor_blocked], dim=-1), dim=-1)  # Shape (n, n), index [u, v]
        
        # Step 3: Final logical AND between 0th-order and 1st-order d-separating paths
        d_sep_1 = self.land(torch.stack([d_sep_0_without_w, u_blocked_v], -1), dim=-1)  # [u, v]

        # Fix degenerate case when u = v. u and v always NOT d-separated with each other, except when u = v = w (fixed next)
        d_sep_1.fill_diagonal_(LOGZERO)  # Set diagonal to LOGZERO - 0 in real space
        # Fix degenerate case when u = w or v = w. They should be considered always d-connected (dependent) because
        #  a RV is always dependent on a constant.
        d_sep_1[:, w] = 0
        d_sep_1[w, :] = 0

        return d_sep_1
    
    def d_separation_2(self, w: int, x: int, log_probs: Tensor = None) -> Tensor:
        raise NotImplementedError("The 2nd-order d-separation is not implemented yet.")

    @property
    def G(self) -> Tensor:
        """
        Get the binary adjacency matrix of the current graph. This is obtained by thresholding the learned weights
        via the `self.binary_threshold` attribute.

        Returns:
            torch.Tensor: Binary adjacency matrix of shape (n, n).
        """
        adj = (self.W() > torch.log(torch.tensor(self.binary_threshold, device=self.device))).float()
        # Make sure no self-loops
        adj *= self.mask
        return adj
    
    def forward(self, log_probs: Tensor = None, d_separation=False) -> Tensor:
        """
        Computes the DAG model's 0th- and 1st-order fuzzy d-connection statements in the logarithmic domain. 
        The returned matrix has shape (n+1, n, n) and is indexed by [w, u, v] where w is the conditioning node. 
            d-con[0, u, v] corresponds to the 0th-order statements, and d-con[w + 1, u, v] corresponds to the 1st-order 
            statement given conditioning node w.
        Args:
            log_probs (torch.Tensor): Log-probabilities of the edges. If not specified, will use the learned weights.
            d_separation (bool): If True, will compute the d-separation statements instead of d-connection statements.
        Returns:
            torch.Tensor: 0th- and 1st-order fuzzy d-connection statements in the logarithmic domain. Shape (n+1, n, n).
        """
        if not d_separation:
            d_con_0 = self.d_connection_0(log_probs=log_probs)
            d_con_1 = torch.stack([self.d_connection_1(k, log_probs=log_probs) for k in range(self.n)], dim=0)
            statements = torch.cat([d_con_0.unsqueeze(0), d_con_1], dim=0)
        else:
            d_sep_0 = self.d_separation_0(log_probs=log_probs)
            d_sep_1 = torch.stack([self.d_separation_1(k, log_probs=log_probs) for k in range(self.n)], dim=0)
            statements = torch.cat([d_sep_0.unsqueeze(0), d_sep_1], dim=0)

        # Sanity check: if there are any NaN or Inf values in the d-connection statements, then something is wrong.
        # Raise exception and print the current raw weights, and edge probabilities.
        if torch.any(torch.isnan(statements)) or torch.any(torch.isinf(statements)):
            raise ValueError("Encountered NaN or Inf values in the d-connection statements. "
                             "This may indicate a numerical instability. "
                             "Check if the optimization is correctly set up, e.g., if the gradients are exploding. "
                             f"Current raw weights: \n{self.weights}\n"
                             f"edge probabilities: \n{torch.sigmoid(self.weights)}\n")

        return statements
    
    def predict(self, binary_threshold=None, d_separation=False) -> Tensor:
        """
        Predict the binary d-connection or d-separation statements. This is done by first thresholding the edge weights
            into a binary graph, call forward() to get the fuzzy d-connection statements, then threshold again to get
            the binary d-connection statements.

        Args:
            binary_threshold (float): Threshold (in [0, 1] space) for converting the fuzzy values to binary values. If 
                                      not specified, will use the threshold set during initialization.
            d_separation (bool): If True, will return the binary d-separation statements. Otherwise, will return the binary
                                 d-connection statements.
        Returns:
            torch.Tensor: Binary 0th- and 1st-order d-connection statements. Shape (n+1, n, n).
        """
        binary_threshold = self.binary_threshold if binary_threshold is None else binary_threshold
        log_threshold = torch.log(torch.tensor(binary_threshold, device=self.device))
        # Fuzzy graph to binary graph
        binary_weights_log = self._log_zeros((self.n, self.n))
        binary_weights_log[self.W() > log_threshold] = 0   # Set to 1 in exp space
        # Fuzzy d-connection/d-separation to binary d-connection/d-separation
        statements = self.forward(log_probs=binary_weights_log, d_separation=d_separation)
        binary_statements = torch.ones_like(statements)
        binary_statements[statements < log_threshold] = 0

        return binary_statements
        

class ModelFreeDAGFPFNDLP(ModelFreeDAG):
    """
    Model-Free Causal Discovery that directly minimized False Positives (inverse of Imapness) and False Negatives (inverse of Faithfulness)
    via Discrete Longevian Process (DLP).
    """
    def __init__(self,
                 *args,
                 support_logits: Tuple[float] = (-2.0, 2.0),
                 init_logits_idx: int = 0,
                 s: float = 1.0,
                 step_size: float = 0.1,
                 mtl_method: str = 'ls',
                 mtl_kwargs: dict = {},
                 **kwargs):
        """
        Args:
            support_logits (Tuple[float]): The discretized support of the binary edge RV for DLP sampling. Values are 
                                           logits before applying sigmoid, and should be be monotonically increasing. 
                                           The first logit represents no edge and the final logit represents having an edge. 
                                           Values in between can be understood as "middle points" representing uncertainty
                                           on the edges. Default: (-2.0, 2.0).
            init_logits_idx (int): The index of the support logits to use for initialization. Default: 0 (i.e. empty graph).
            s (float): Hyperparameter for the size of the W^s domain in the log-det DAG loss. This is an initial value
                       and will be adjusted dynamically during optimization if the weights go out of bounds.
            step_size (float): The step size for the DLP proposal. Default: 0.1.
            mtl_method (str): Multi-task learning method. See imported METHODS for available options.
            mtl_kwargs (dict): Keyword arguments for the multi-task learning method.
        """
        # Create ModelFree DAGs
        super().__init__(*args, **kwargs)

        assert len(support_logits) >= 2 and all(isinstance(x, (int, float)) for x in support_logits), \
            "The support logits must be a tuple of at least two floats."
        assert all(support_logits[i] < support_logits[i + 1] for i in range(len(support_logits) - 1)), \
            "The support logits must be monotonically increasing."
        assert init_logits_idx < len(support_logits), \
            f"The init_logits_idx must be less than the length of support_logits. Got {init_logits_idx} and {len(support_logits)}."
        assert s > 0, "The s parameter for the size of the W^s domain must be positive."
        
        self.support_logits = torch.tensor(support_logits, device=self.device)
        self.s = s
        self.step_size = step_size

        self.alpha_train = None       # Placeholder for the alpha parameter used in training mode.
        self.alpha_eval = self.alpha

        # Commonly used tensors. Create once and put on device and reuse.
        self._n_range = torch.arange(self.n, device=self.device)
        self._mask = self._init_mask()

        # Initialize the MTL loss
        if mtl_method not in METHODS:
            raise ValueError(f"Invalid multi-task learning method: {mtl_method}. Available options: {METHODS.keys()}")
        self._n_tasks = 5    # See task_losses() for details
        self.mtl = METHODS[mtl_method](n_tasks=self._n_tasks, device=self.device, **mtl_kwargs)

        # Initilize the DLP sampler
        support = torch.tensor(support_logits, device=self.device).unsqueeze(0).expand(self.n ** 2, -1)
        # init_param_ids = torch.zeros(self.n ** 2, dtype=torch.long, device=self.device)
        init_param_ids = torch.full((self.n ** 2,), init_logits_idx, dtype=torch.long, device=self.device)
        self.dlp = DiscreteLongevianProposal(
            support=support,
            init_param_ids=init_param_ids,
            alpha=self.step_size,
            device=self.device
        )

        # Initialize graph weights uniformly to the specified logit value.
        self.init_weights(torch.ones_like(self.weights) * support_logits[init_logits_idx])
        
    def _init_mask(self) -> Tensor:
        """
        Initilize the statement mask so that diagnonals, lower triangles, and conditional degenerate cases are set to 0.
        """
        mask = torch.zeros(self.n + 1, self.n, self.n, device=self.device)  # (n+1, n, n). Indexed by (k, i, j)
        # Set only the upper triangular part of the matrices to 1 so that alwasy i < j
        upper_idx = torch.triu_indices(self.n, self.n, offset=1)
        mask[:, upper_idx[0], upper_idx[1]] = 1
        # Set entries at indices k=i and k=j to 0 - degenerate case since i always CI with j given i or j
        mask[self._n_range + 1, self._n_range, :] = 0
        mask[self._n_range + 1, :, self._n_range] = 0
        return mask

    def init_weights(self, init_weights: Optional[Tensor] = None) -> None:
        """
        Other than calling base class init_weights(), also call init_param_ids() of the DLP sampler.
        """
        if init_weights is not None:
            # Flatten weights
            weights = init_weights.flatten()
            # Check that indeed every values in weights is in the support logits
            if not torch.isin(weights, self.support_logits).all():
                raise ValueError(f"All weights must be in the support logits {self.support_logits}.")
            # Convert weights to weight_ids
            matches = (weights.unsqueeze(-1) == self.support_logits.unsqueeze(0))  # (n^2, n_logits)
            weight_ids = matches.float().argmax(dim=-1)  # (n^2,)
            # Set the initial parameter IDs for the DLP sampler
            self.dlp.init_param_ids(weight_ids)

        super().init_weights(init_weights)
    
    def _log_det_loss(self, check_val=True) -> Tensor:
        """
        This log-determinant DAG loss is adapted from the paper 
            DAGMA: Learning DAGs via M-matrices and a Log-Determinant Acyclicity Characterization, NeurIPS 2022.
            https://arxiv.org/abs/2209.08037
        Compute the log-determinant DAG loss. When this loss is 0, and the weights are in the W^s domain, then the 
        weights represent a valid DAG.
        """
        # Sanity check to prevent infinitely increasing s
        assert self.s < 1e3, f"The s parameter is insanely large at {self.s}. Something is wrong."

        # Get the non-negative weight matrix
        W = self.W().exp()  # (n, n) indexed by (i, j). Convert to [0, 1] space.
        log_det = -torch.slogdet(self.s * self.I - W)[1] + self.n * math.log(self.s)

        if check_val:
            # Sanity check: if h < 0, it indicates current W is outside of the valid domain and s is too small.
            # Warn the user and attempt to increase s to enlarge the domain until h >= 0.
            if log_det.item() < 0:
                print(f'WARNING! Found h(W) negative {log_det.item():.3f} with s={self.s}. This means the weights are outside the valid M-matrix domain. Increasing s to {self.s * 2}.')
                self.s *= 2
                log_det = self._log_det_loss(check_val=True)
            # Otherwise, try to use a smaller s because that gives a tighter bound and more informative gradients
            # else:
            #     self.s /= 2
            #     log_det_new = self._log_det_loss(check_val=False)
            #     # If failed (new h is negative), then revert back to the previous s
            #     if log_det_new.item() < 0:
            #         self.s *= 2
            #     else:
            #         log_det = log_det_new
        
        return log_det
    
    def task_losses(self, p_values: Tensor) -> Tensor:
        """
        Computes the bimodal loss that jointly optimizes IMapness and Faithfulness, using the provided p_values matrix for
            0th-order and 1st-order conditional independence statements.

        p_values must be non-negative, with small value (< 0.05) indicating dependence, and large value (> 0.05) indicating 
            independence. The goal is to minimize the discrepency between the model's d-connection and d-separation
            statements and the given p-values.

        Five individual task losses are computed:
            1. 0th-order False Positives (FP). Equivalent to how much IMapness is violated.
            2. 1st-order False Positives (FP). 
            3. 0th-order False Negatives (FN). Equivalent to how much Faithfulness is violated.
            4. 1st-order False Negatives (FN).
            5. DAG loss. Log-determinant DAG loss.

        Args:
            p_values (torch.Tensor): Conditional independence tests p-values from the data. 
                                     Shape (n+1, n, n) and indexed by [w, u, v]. The first slice p_values[0] is for 
                                     unconditional statements, and the rest are for conditional statements given w, i.e.,
                                     the (w + 1)-th slice is for p_values(u, v | W).
        """
        # Clear reachability cache
        self.clear_cache()
        # Get the model's d-connection and d-separation statements
        model_d_con_log = self.forward(d_separation=False)
        model_d_sep_log = self.forward(d_separation=True)

        # Compute individual task losses
        pval_max_0 = p_values[0].max()
        pval_max_1 = p_values[1:].max()
        # False positive: model says d-separated, but data says dependent (low p-values)
        # False Positive Log Likelihood: model says d-separated, but data says dependent (low p-values)
        # fp_0_indiv = - model_d_con_log[0] * (1 - p_values[0]) * self._mask[0]
        # fp_1_indiv = - model_d_con_log[1:] * (1 - p_values[1:]) * self._mask[1:]
        fp_0_indiv = - model_d_con_log[0] * (pval_max_0 - p_values[0]) * self._mask[0]
        fp_1_indiv = - model_d_con_log[1:] * (pval_max_1 - p_values[1:]) * self._mask[1:]
        fp_0 = fp_0_indiv.sum() / self._mask[0].sum()    # Normalize by the number of considered statements
        fp_1 = fp_1_indiv.sum() / self._mask[1:].sum()
        # False negative: model says dependent, but data says independent (high p-values)
        # False Negative Log Likelihood: model says dependent, but data says independent (high p-values)
        fn_0_indiv = - model_d_sep_log[0] * p_values[0] * self._mask[0]
        fn_1_indiv = - model_d_sep_log[1:] * p_values[1:] * self._mask[1:]
        fn_0 = fn_0_indiv.sum() / self._mask[0].sum()    # Normalize by the number of considered statements
        fn_1 = fn_1_indiv.sum() / self._mask[1:].sum()
        # DAG loss
        dag_log_det = self._log_det_loss(check_val=True)

        losses = [fp_0, fp_1, fn_0, fn_1, dag_log_det]
        losses = torch.stack(losses)
        return losses

    def discrete_dag_score(self, p_values: Tensor) -> float:
        """
        Compute the discrete DAG Matthews Correlation Coefficient (MCC) score. Score is in range [-1, 1]. The HIGHER the score,
            the BETTER the model. 
        The score will default to -1 when the current graph is not a DAG. When the graph is a DAG, the induced binary
            d-separation statements are compared to the given p-values.
        """
        # Check whether current graph is a DAG. If so, compute the d-separation statements.
        graph_bin = self.G.cpu().numpy()
        if not is_dag(graph_bin):
            return -1

        # Compute the d-separation statements. 
        # Due to d-connection have better numerical stability, we compute d-connection and take 1 - d-connection
        # d_sep_bin = self.predict(d_separation=True)  # (n+1, n, n). 
        d_con_bin = self.predict(d_separation=False).long()  # (n+1, n, n). Indexed by (k, i, j)
        d_sep_bin = 1 - d_con_bin   
        # Obtain only those entries according to the mask
        # pred, true = d_sep_bin[self._mask.bool()], p_values[self._mask.bool()]   # Flattened
        pred, true = d_sep_bin.flatten(), p_values.flatten()   # Flattened
        # Compute the Matthews Correlation Coefficient (MCC) score
        mask_1, mask_0 = (pred == 1), (pred == 0)
        tp = torch.sum(true[mask_1])                # True positives (confidence in class 1)
        fp = torch.sum(1 - true[mask_1])            # False positives (penalty for class 0)
        tn = torch.sum(1 - true[mask_0])            # True negatives (confidence in class 0)
        fn = torch.sum(true[mask_0])                # False negatives (penalty for class 1)
        
        # # Compute the Matthews Correlation Coefficient (MCC) score
        # numerator = tp * tn - fp * fn
        # denominator = torch.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
        # # Handle edge case with zero denominator
        # mcc = (numerator / denominator).item() if denominator != 0 else 0.0

        # Just compute the weighted true statement ratio: (tp + tn) / (tp + tn + fp + fn). The higher the better.
        true_statement_ratio = (tp + tn) / (tp + tn + fp + fn)

        return true_statement_ratio.item()

    def ci_f1_score(self, p_values: Tensor, binary_threshold=None, significance=0.05) -> float:
        """
        Compute the F1 score between model's d-separation statements and data independence statements for the 0th-order
            and 1st-order CI statements. The HIGHER the score, the BETTER the model.
        The data independence statements is obtained via (p_values > significance) where significance is the significance level.
        """
        threshold = self.binary_threshold if binary_threshold is None else binary_threshold

        # Model d-separation statements
        d_con_bin = self.predict(binary_threshold=threshold, d_separation=False).long()  # (n+1, n, n). Indexed by (k, i, j)
        d_sep_bin = 1 - d_con_bin   # We use 1 - d_con_bin here because d_connection computation has better numerical stability.

        # Data independence statements
        data_indep = (p_values > significance).long()

        # 0th-order CI F1 score
        tp_0 = (d_sep_bin[0] * data_indep[0] * self._mask[0]).sum().item()
        fp_0 = (d_sep_bin[0] * (1 - data_indep[0]) * self._mask[0]).sum().item()
        fn_0 = ((1 - d_sep_bin[0]) * data_indep[0] * self._mask[0]).sum().item()
        f1_0 = 2 * tp_0 / (2 * tp_0 + fp_0 + fn_0) if (tp_0 + fp_0 + fn_0) > 0 else 1.0

        # 1st-order CI F1 score
        tp_1 = (d_sep_bin[1:] * data_indep[1:] * self._mask[1:]).sum().item()
        fp_1 = (d_sep_bin[1:] * (1 - data_indep[1:]) * self._mask[1:]).sum().item()
        fn_1 = ((1 - d_sep_bin[1:]) * data_indep[1:] * self._mask[1:]).sum().item()
        f1_1 = 2 * tp_1 / (2 * tp_1 + fp_1 + fn_1) if (tp_1 + fp_1 + fn_1) > 0 else 1.0

        # Compute the product. This favors models that are good at both 0th-order and 1st-order CI statements.
        f1_prod = f1_0 * f1_1 

        return f1_0, f1_1, f1_prod
    
    def train(self, mode: bool = True) -> None:
        """
        Change alpha parameter for training mode. 
        """
        super().train(mode)
        self.alpha = self.alpha_train if mode else self.alpha_eval

    def eval(self) -> None:
        """
        Change alpha parameter for evaluation mode. 
        """
        super().eval()
        self.alpha = self.alpha_eval

    def adjust_alpha(self, alpha_init: float, decay: float, t: int) -> None:
        """
        Computes the decayed alpha value after t epochs. Uses exponential decay:
            alpha_t = alpha_init * exp( -decay * t )
        """
        self.alpha_train = alpha_init * math.exp(-decay * t)

    # @profile
    def sample(
            self,
            p_values: Tensor,
            n_epochs: int = 1000,
            alpha_init: float = 10,
            alpha_decay: float = 0.0,
            checkpoint: int = 1,
            top_k: int = 10,
            eval_callback: Optional[Callable] = None,
            final_eval_callback: Optional[Callable] = None,
            eval_before_fit: bool = True,
            eval_pruned_dag: bool = False,
            debug_gradients: bool = False,
    ) -> Tensor:
        """
        Sample DAGs that matches the independence tests confidence levels (p-values) via Discrete Longevian Process.

        Args:
            p_values (torch.Tensor): Conditional independence tests p-values from the data. 
                                     Shape: (n+1, n, n) and indexed by (k, i, j). The first slice p_values[0] is for 
                                     unconditional statements, and the rest are for conditional statements given k, i.e.,
                                     the (k+1)-th slice is for p_values(i, j | k).
            n_epochs (int): Number of optimization epochs. Default: 1000.
            alpha_init (float): Initial value for the alpha parameter (temperature) in the LME aggregator in training mode. 
                                Set it to a large value to encourage exploration. Default: 10.
                                Note that the alpha value specified during construction is still used in evaluation mode.
            alpha_decay (float): Exponential decay factor for the training alpha parameter. Default: 0.1.
            checkpoint (int): Checkpoint interval for printing the loss and metrics. Default: 1.
            top_k (int): Number of best DAGs to keep track of and return as outputs. Default: 10.
            eval_callback (Callable): Optional. Additional callback function to evaluate the model at each checkpoint.
            final_eval_callback (Callable): Optional. Additional callback function to evaluate top-k DAGs after training.
            eval_before_fit (Callable): Whether to evaluate the model before fitting. Default: False.
            eval_pruned_dag (bool): Whether during evaluation, prune the current graph into a DAG and then evaluate. Default: False.
        
        Returns:
            torch.Tensor: the learned adjacency matrix.
        """
        assert eval_callback is None or callable(eval_callback), "The evaluation callback must be a callable function."
        assert p_values.shape == (self.n + 1, self.n, self.n), \
            f"The p-values must be of shape ({self.n + 1}, {self.n}, {self.n}) but got {p_values.shape}."
        assert torch.all(p_values >= 0 - 1e-5) and torch.all(p_values <= 1 + 1e-5), f"p-values must be in the range [0, 1]. Found p-values: {p_values}."
        
        p_values = p_values.to(self.device)

        # Set initial alpha value for training mode
        self.alpha_train = alpha_init

        # First evaluation before sampling, if required
        if eval_before_fit and eval_callback is not None:
            eval_callback(self, 0, {})

        # Loss and gradient callback function for the DLP sampler
        def loss_fn(params):
            self.weights.data = params.reshape(self.weights.data.shape)
            task_losses = self.task_losses(p_values)

            try:
                try:
                    # If available, directly get the weighted loss and compute gradients manually
                    weighted_loss = self.mtl.get_weighted_loss(task_losses, shared_parameters=self.weights)[0]
                except TypeError:
                    weighted_loss = self.mtl.get_weighted_loss(task_losses)[0]
            except NotImplementedError:
                # Some advanced MTL methods do not support get_weighted_loss(). If so, we simply use the sum of losses.
                weighted_loss = task_losses.sum()

            return weighted_loss.detach()
        
        def grad_fn(params, return_extra=False):
            self.weights.data = params.reshape(self.weights.data.shape)
            task_losses = self.task_losses(p_values)

            try:
                _, extra = self.mtl.backward(task_losses, shared_parameters=self.weights)
                grad = self.weights.grad
                self.weights.grad = None    # Clear the gradient
            except NotImplementedError:
                # If backward() unavailable, try use get_weighted_loss() instead
                try: 
                    # If available, directly get the weighted loss and compute gradients manually
                    weighted_loss, extra = self.mtl.get_weighted_loss(task_losses, shared_parameters=self.weights)
                except TypeError:
                    weighted_loss, extra = self.mtl.get_weighted_loss(task_losses)
                grad = autograd.grad(weighted_loss, self.weights)[0]
                
            if not return_extra:
                return grad.flatten().detach()
            else:
                return grad.flatten().detach(), extra
        
        loss_hist, dag_score_hist = [], []
        best_discrete_dag_score = -1e16
        # best_eval_loss, best_fp_0, best_fp_1, best_fn_0, best_fn_1, best_dagness = 0, 0, 0, 0, 0, 0
        best_eval_loss, best_dagness = 0, 0
        # best_ci_f1_0, best_ci_f1_1, best_ci_f1_prod = 0, 0, 0
        best_num_edges = 0
        best_weights = None

        # A vanilla stack to keep track of the best top-k DAGs. May be inefficient but should be fine for small top-k.
        best_dags = []   # List of tuples (ci_f1_prod_when_dag, weights)

        # Start sampling
        with tqdm(range(1, n_epochs+1)) as pbar:
            for i in pbar:
                self.train()

                if debug_gradients:
                    # DEBUG ONLY!!! #
                    # Get individual task gradients
                    task_losses = self.task_losses(p_values)
                    fp_0, fp_1, fn_0, fn_1, dag_loss = task_losses
                    fp_0_grad = autograd.grad(fp_0, self.weights, retain_graph=True)[0]
                    fp_1_grad = autograd.grad(fp_1, self.weights, retain_graph=True)[0]
                    fn_0_grad = autograd.grad(fn_0, self.weights, retain_graph=True)[0]
                    fn_1_grad = autograd.grad(fn_1, self.weights, retain_graph=True)[0]
                    dag_grad = autograd.grad(dag_loss, self.weights, retain_graph=True)[0]
                    # Get the MTL grad
                    mtl_grad, extra_grad_info = grad_fn(self.weights.data.flatten(), return_extra=True)
                    mtl_grad = mtl_grad.reshape(self.weights.data.shape)

                # Sample the weights
                new_weights = self.dlp.sample(loss_fn, grad_fn)
                self.weights.data = new_weights.reshape(self.weights.data.shape)  # Update the weights

                # Update pbar description
                current_task_losses = self.task_losses(p_values).detach().cpu()
                pbar.set_description(
                    f"Epoch {i}, Total Loss Sum {self.dlp.current_energy:.4f}, FP 0 {current_task_losses[0].item():.4f}, FP 1 {current_task_losses[1].item():.4f}, FN 0 {current_task_losses[2].item():.4f}, FN 1 {current_task_losses[3].item():.4f}, DAG loss {current_task_losses[4].item():.4f}, Accept Rate {self.dlp.accept_rate:.4f}"
                )

                # Evaluate metrics every checkpoint epochs
                if i % checkpoint == 0 or i == n_epochs - 1:
                    # Change to evaluation mode
                    self.eval()

                    # If eval_pruned_dag is True, prune the current graph into a DAG and then evaluate. Restore the original graph after evaluation.
                    cur_adj = self.G.cpu().numpy()
                    weights_backup = None
                    if eval_pruned_dag and not is_dag(cur_adj):
                        # Replace the current weights with the pruned weights which is a DAG
                        weights_backup = self.weights.data.clone()
                        dag_adj = graph2dag(cur_adj)
                        dag_adj = torch.tensor(dag_adj, device=self.device)
                        # Use first and last values in support_logits to create a new DAG weights
                        weights_dag = (dag_adj == 0) * self.support_logits[0] + (dag_adj == 1) * self.support_logits[-1]
                        self.weights.data = weights_dag

                    eval_loss = loss_fn(self.weights.data.flatten()).item()
                    current_acceptance_rate = self.dlp.accept_rate

                    # Compute the discrete DAG score for evaluation
                    # discrete_dag_score, individual_score = self.discrete_dag_score(p_values)
                    # fp_0_score, fp_1_score, fn_0_score, fn_1_score, dagness = individual_score
                    discrete_dag_score = self.discrete_dag_score(p_values)
                    dagness = is_dag(self.G.cpu().numpy())  # Higher better

                    # Also get number of edges
                    num_edges = int(self.G.sum().cpu().item())

                    # Update the best score
                    is_best = False   # Flag to indicate if this iteration gave the best score
                    if discrete_dag_score > best_discrete_dag_score:
                    # if ci_f1_prod_when_dag > best_ci_f1_prod:
                        # Update the best scores
                        best_discrete_dag_score = discrete_dag_score
                        best_dagness = dagness
                        # best_eval_loss, best_fp_0, best_fp_1, best_fn_0, best_fn_1, best_dagness = \
                        #     eval_loss, fp_0_score, fp_1_score, fn_0_score, fn_1_score, dagness
                        best_eval_loss = eval_loss
                        # best_ci_f1_0, best_ci_f1_1, best_ci_f1_prod = ci_f1_0, ci_f1_1, ci_f1_prod
                        best_num_edges = num_edges
                        best_weights = self.weights.data.clone()
                        is_best = True
                        
                        # Add to the best DAGs list
                        best_dags.append((discrete_dag_score, best_weights))
                        # Sort the best DAGs list by ci_f1_prod_when_dag in descending order (Higher F1 is better)
                        best_dags.sort(key=lambda x: x[0], reverse=True)
                        # Keep only the top-k best DAGs
                        best_dags = best_dags[:top_k]

                    # Print the results in a nice table
                    t = PrettyTable(["Metric", "Current", "Best So Far"])
                    t.add_row(["Discrete DAG Score", f"{discrete_dag_score:.2f}", f"{best_discrete_dag_score:.2f}"])
                    t.add_row(["Eval Loss", f"{eval_loss:.6f}", f"{best_eval_loss:.6f}"])
                    t.add_row(["DAGness (higher better)", f"{dagness:.2f}", f"{best_dagness:.2f}"])
                    t.add_divider()
                    t.add_row(["Num Edges", f"{num_edges:d}", f"{best_num_edges:d}"])
                    print(t)
                    print("\n\n")

                    loss_hist.append(self.dlp.current_energy)
                    dag_score_hist.append(discrete_dag_score)

                    # Evaluate the model if a callback is provided
                    if eval_callback is not None:
                        self.eval()
                        results = {
                            "step": i,
                            "loss": self.dlp.current_energy,
                            "acceptance_rate": current_acceptance_rate,
                            "num_edges": num_edges,

                            "discrete_dag_score": discrete_dag_score,

                            "eval_loss": eval_loss,
                            "loss_dag": float(dagness),

                            "best_discrete_dag_score": best_discrete_dag_score,
                            "best_eval_loss": best_eval_loss,
                            "best_loss_dag": float(best_dagness),

                            "is_best": is_best,
                        }

                        if debug_gradients:
                            debug_results = {
                                "fp_0_grad": fp_0_grad,
                                "fp_1_grad": fp_1_grad,
                                "fn_0_grad": fn_0_grad,
                                "fn_1_grad": fn_1_grad,
                                "dag_grad": dag_grad,
                                "mtl_grad": mtl_grad,
                                "extra_grad_info": extra_grad_info,
                            }
                            eval_callback(self, i, results, debug_results=debug_results)
                        else:
                            eval_callback(self, i, results)

                    # Restore the original weights
                    if eval_pruned_dag and weights_backup is not None:
                        self.weights.data = weights_backup
                        self.weights.data.requires_grad = True

        # Final evaluation after training on the top-k DAGs, if specified
        if final_eval_callback is not None:
            final_eval_callback(self, best_dags)

        # Plot the loss history curve and dag score history curve via plotext
        plt.plot(loss_hist)
        plt.title("Loss History")
        plt.xlabel("Step")
        plt.ylabel("Loss")
        plt.show()

        plt.clf()
        plt.plot(dag_score_hist)
        plt.title("DAG Score History")
        plt.xlabel("Step")
        plt.ylabel("DAG Score")
        plt.show()
        # Return the top-k best DAGs
        return best_dags
