"""
    Bayesian sampling subroutines
"""
import numpy as np
import torch
from torch.distributions import Categorical


class HamiltonianMonteCarlo:
    def __init__(self, initial_params, step_size=0.1, n_leapfrog=10, device='cuda'):
        """
        HMC Sampler using PyTorch
        
        Args:
            initial_params: Initial parameter tensor of shape [n_params]
            step_size: Integration step size (ϵ)
            n_leapfrog: Number of leapfrog integration steps
        """
        assert initial_params.dim() == 1, "Parameters are expected to be flattened to 1D"

        self.q = initial_params.detach().clone()  # Flatten for 1D computation
        self.step_size = step_size
        self.n_leapfrog = n_leapfrog
        self.device = device
        
        # State persistence
        self._current_p = None
        self._current_U = None
        self._current_K = None

        # Keep track of acceptance rate
        self.accepted = 0
        self.total = 0

    def sample(self, loss_fn, grad_fn):
        """
        Generate one sample from the distribution p(q) ∝ exp(-loss(q))
        
        Args:
            loss_fn: Callable that returns loss (potential energy U). Signature: loss_fn(q)
            grad_fn: Callable that returns gradient of loss w.r.t. q. Signature: grad_fn(q)
            
        Returns:
            Sample tensor (same shape as initial_params)
        """
        # 1. Sample new momentum. Future TODO: Use mass matrix for preconditioning
        self._current_p = torch.randn_like(self.q, device=self.device)
        
        # 2. Compute initial Hamiltonian
        self._current_U = loss_fn(self.q).detach()
        self._current_K = 0.5 * torch.sum(self._current_p ** 2)
        H_current = self._current_U + self._current_K

        # 3. Leapfrog integration
        q_proposal = self.q
        p_proposal = self._current_p
        
        # Initial half-step
        grad_U = grad_fn(q_proposal)
        p_proposal -= 0.5 * self.step_size * grad_U
        
        # Full leapfrog steps
        for _ in range(self.n_leapfrog):
            q_proposal += self.step_size * p_proposal
            grad_U = grad_fn(q_proposal)
            p_proposal -= self.step_size * grad_U
        
        # Final half-step
        grad_U = grad_fn(q_proposal)
        p_proposal -= 0.5 * self.step_size * grad_U

        # 4. Metropolis acceptance
        proposed_U = loss_fn(q_proposal).detach()
        proposed_K = 0.5 * torch.sum(p_proposal**2)
        H_proposed = proposed_U + proposed_K
        
        self.total += 1
        u = torch.rand(1, device=self.device)
        thres = torch.exp(H_current - H_proposed)
        if u < thres:
            self.accepted += 1
            self.q = q_proposal
            self._current_U = proposed_U
            self._current_K = proposed_K

        return self.q

    def get_current_state(self):
        """Return current parameter state"""
        return self.q.detach().clone()

    @property
    def current_loss(self):
        return self._current_U
    
    @property
    def accept_rate(self):
        return self.accepted / self.total
    

class DiscreteLongevianProposal:
    def __init__(self, support, init_param_ids, alpha=0.1, device='cuda'):
        """
        Discrete Longevian Proposal Sampler using PyTorch. Performs gradient-informed discrete sampling.
        
        Discrete Longevian Process/Proposal:
            https://arxiv.org/abs/2206.09914

        Args:
            support: Support of the all discrete parameters, shape [n_params, n_values].
            init_param_ids: The indices of the initial parameter values, shape [n_params]. 
                            The initial params can be obtained via support[init_param_ids].
            loss_fn: Callable that returns loss (energy U). Signature: loss_fn(theta)
            grad_fn: Callable that returns gradient of loss w.r.t. theta. Signature: grad_fn(theta)
            alpha: Proposal step size
            device: Device to use
        """
        assert support.dim() == 2, "Support is expected to be 2D"
        assert init_param_ids.dim() == 1, "Parameter ids are expected to be flattened to 1D"

        self.support = support
        self.theta_id = init_param_ids.detach().clone()  
        self.alpha = alpha
        self.device = device

        self.n_params = self.theta_id.size(0)
        self.arange = torch.arange(self.n_params, device=self.device)

        # Placeholder for runtime functions
        self.loss_fn = None
        self.grad_fn = None

        # Energy and proposal distribution cache to avoid recomputation
        self._U_cache = None
        self._logits_cache = None

        # Keep track of acceptance rate
        self.accepted = 0
        self.total = 0

    def init_param_ids(self, init_param_ids):
        """
        (Re)-initialize the parameter ids to sample from.
        """
        assert init_param_ids.dim() == 1, "Parameter ids are expected to be flattened to 1D"
        self.theta_id = init_param_ids.detach().clone()  # Flatten for 1D computation

    def _proposal_logits(self, theta):
        """
        Compute the logits for the proposal distribution q(theta' | theta)
        """
        # Grad w.r.t. theta
        theta_grad = self.grad_fn(theta)        # [n_params]
        # All (theta' - theta)
        diff = theta[:, None] - self.support    # [n_params, n_values]
        # Logits
        logits = 0.5 * theta_grad[:, None] * diff - (diff ** 2) / (2 * self.alpha)

        return logits    # [n_params, n_values]

    def sample(self, loss_fn, grad_fn, alpha=None):
        """
        Generate one sample from the distribution p(theta) ∝ exp(-loss(theta))
        
        Args:
            alpha: Proposal step size. If None, use the default value.
        
        Returns:
            Sample tensor (same shape as initial_params)
        """
        alpha = self.alpha if alpha is None else alpha
        self.loss_fn = loss_fn
        self.grad_fn = grad_fn

        # Step 1: Sample proposal from distribution q(theta' | theta)
        # If there are saved logits, use them. Otherwise, compute the initial ones.
        if self._logits_cache is not None:
            logits = self._logits_cache
        else:
            theta = self.support[self.arange, self.theta_id]   # [n_params]
            logits = self._proposal_logits(theta)
        # Sample theta'
        dist = Categorical(logits=logits)
        theta_proposal_id = dist.sample()
        theta_proposal = self.support[self.arange, theta_proposal_id]

        # Step 2: Compute MH acceptance ratio
        # If there are saved energies for U(theta), use them. Otherwise, compute the initial ones.
        if self._U_cache is not None:
            U_theta = self._U_cache
        else:
            U_theta = self.loss_fn(theta).detach()
        # Compute U(theta')
        U_theta_proposal = self.loss_fn(theta_proposal).detach()
        # Compute the logits for the reverse proposal q(theta | theta')
        logits_reverse = self._proposal_logits(theta_proposal)
        # Normalize the logits to get log probs (this step is necessary because each logit's normalizing constant could be different)
        log_probs = torch.log_softmax(logits, dim=-1)
        log_probs_reverse = torch.log_softmax(logits_reverse, dim=-1)
        # Get the forward and reverse log densities given the position theta and theta_proposal
        log_q = log_probs[self.arange, self.theta_id]
        log_q_reverse = log_probs_reverse[self.arange, theta_proposal_id]
        # Compute the acceptance ratio
        log_q_ratio = log_q_reverse.sum() - log_q.sum()
        log_U_ratio = U_theta - U_theta_proposal
        log_accept_ratio = log_q_ratio + log_U_ratio
        accept_ratio = torch.exp(log_accept_ratio)

        # Step 3: Metropolis-Hastings acceptance
        self.total += 1
        u = torch.rand(1, device=self.device)
        if u < accept_ratio:
            self.accepted += 1
            self.theta_id = theta_proposal_id
            # Update cache for next iteration
            self._U_cache = U_theta_proposal
            self._logits_cache = logits_reverse

        return self.support[self.arange, self.theta_id]
    
    @property
    def current_energy(self):
        return self._U_cache.item() if self._U_cache is not None else np.nan
    
    @property
    def accept_rate(self):
        return self.accepted / self.total if self.total > 0 else 0.0
