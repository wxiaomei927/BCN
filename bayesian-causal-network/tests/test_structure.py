"""Unit checks for the numerical building blocks of BCN.

Three properties are verified against independent references:

1. log q_rho(pi) from Eq.4 matches brute-force enumeration of the Plackett-Luce
   product over all orderings, and its gradient matches autograd.
2. The analytic edge gradient of Eq.18, d log q / d beta = B - p, matches the
   autograd gradient of the same quantity.
3. The RLOO structure gradient of Eq.17 is unbiased for d L_joint / d psi, checked
   by comparing the Monte-Carlo estimate against the analytic expectation on a
   small instance where the expectation can be enumerated.
"""

from __future__ import annotations

import itertools
import math
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from bcn.structure import (
    build_graph,
    edge_log_prob,
    grad_beta_analytic,
    log_q_rho,
    order_positions,
    sample_edges,
    sample_order,
)


def test_pl_logprob_matches_bruteforce() -> None:
    """Eq.4: reverse-cumulative LogSumExp equals the explicit PL product."""
    d = 5
    rho = torch.tensor([0.7, -0.3, 1.4, 0.0, -1.1], dtype=torch.float64)
    perm = torch.tensor([2, 0, 3, 4, 1], dtype=torch.long)

    got = log_q_rho(rho, perm).item()

    # Explicit product: q(pi) = prod_k exp(rho_vk) / sum_{l>=k} exp(rho_vl)
    want = 0.0
    for k in range(d):
        denom = sum(math.exp(rho[perm[l]].item()) for l in range(k, d))
        want += rho[perm[k]].item() - math.log(denom)
    assert abs(got - want) < 1e-10, f"log q mismatch: {got} vs {want}"

    # Normalisation: sum over all permutations of q(pi) must be 1.
    total = 0.0
    for p in itertools.permutations(range(d)):
        total += math.exp(log_q_rho(rho, torch.tensor(p)).item())
    assert abs(total - 1.0) < 1e-10, f"PL distribution does not normalise: {total}"

    print(f"[ok] Eq.4 log q matches brute force ({got:.10f}); "
          f"distribution sums to {total:.12f}")


def test_pl_logprob_gradient() -> None:
    """The gradient of log q_rho(pi) must flow to the score of every node."""
    d = 4
    rho = torch.tensor([0.5, -0.2, 0.9, 0.1], dtype=torch.float64, requires_grad=True)
    perm = torch.tensor([1, 3, 0, 2], dtype=torch.long)
    log_q_rho(rho, perm).backward()
    grad = rho.grad.clone()

    # Finite differences on a shifted copy.
    eps = 1e-6
    for i in range(d):
        plus = rho.detach().clone()
        plus[i] += eps
        minus = rho.detach().clone()
        minus[i] -= eps
        fd = (log_q_rho(plus, perm).item() - log_q_rho(minus, perm).item()) / (2 * eps)
        assert abs(fd - grad[i].item()) < 1e-6, f"grad rho[{i}]: {fd} vs {grad[i].item()}"

    print(f"[ok] Eq.4 gradient matches finite differences: {grad.tolist()}")


def test_edge_gradient_matches_analytic() -> None:
    """Eq.18: d log q / d beta = B - p, and it must match autograd."""
    edges = [(0, 1), (0, 2), (1, 2), (2, 3)]
    logits = torch.tensor([0.3, -0.7, 1.1, -0.2], dtype=torch.float64, requires_grad=True)
    b = torch.tensor([1.0, 0.0, 1.0, 1.0], dtype=torch.float64)

    log_q = edge_log_prob(logits, b, edges)
    log_q.backward()
    autograd_grad = logits.grad.clone()

    analytic = grad_beta_analytic(b, logits.detach())
    assert torch.allclose(autograd_grad, analytic, atol=1e-12), (
        f"edge gradient mismatch: {autograd_grad.tolist()} vs {analytic.tolist()}")

    print(f"[ok] Eq.18 edge gradient matches analytic B - p: {analytic.tolist()}")


def test_rloo_gradient_unbiased() -> None:
    """Eq.17: the RLOO structure gradient is unbiased for the joint-objective gradient.

    The instance uses two nodes with a single candidate edge, so both the sampling
    distribution and the expectation can be enumerated exactly.
    """
    d = 2
    rho = torch.tensor([0.4, -0.6], dtype=torch.float64, requires_grad=True)
    beta = torch.tensor([0.2], dtype=torch.float64, requires_grad=True)
    edges = [(0, 1)]

    # Fixed "loss" for a sampled graph: lower when the edge is present.
    def loss_of(b_val: float) -> float:
        return 1.0 - 0.5 * b_val

    r = 4
    n_samples = 4000
    total_grad = torch.zeros(1, dtype=torch.float64)
    gen = torch.Generator().manual_seed(7)

    for _ in range(n_samples):
        # Each of the R samples is an independent draw of (pi, B).
        perms, bs, losses = [], [], []
        for _ in range(r):
            perm = sample_order(rho.detach(), generator=gen)
            b = sample_edges(beta.detach(), edges, generator=gen)
            perms.append(perm)
            bs.append(b)
            losses.append(loss_of(float(b[0])))
        loss_vec = torch.tensor(losses, dtype=torch.float64)

        # RLOO baseline: each sample uses the mean loss of the other R-1 samples.
        baseline = (loss_vec.sum() - loss_vec) / (r - 1)
        advantage = loss_vec - baseline

        for k in range(r):
            log_q = log_q_rho(rho, perms[k]) + edge_log_prob(beta, bs[k], edges)
            g = torch.autograd.grad(log_q, [rho, beta], retain_graph=False)
            total_grad += (advantage[k] * g[1]).detach()

    mc_grad = total_grad / (n_samples * r)

    # Analytic expectation over the four possible (perm, B) outcomes.
    # q(pi, B) = q_rho(pi) * p^B (1-p)^(1-B) with only edge (0,1) allowed.
    p = torch.sigmoid(beta.detach()).item()
    expect = 0.0
    for perm_tuple in itertools.permutations(range(d)):
        perm = torch.tensor(perm_tuple, dtype=torch.long)
        q_perm = math.exp(log_q_rho(rho.detach(), perm).item())
        for b_val in (0.0, 1.0):
            b = torch.tensor([b_val], dtype=torch.float64)
            q_edge = p if b_val > 0 else 1.0 - p
            prob = q_perm * q_edge
            loss = loss_of(b_val)
            # d log q / d beta = B - p
            expect += prob * loss * (b_val - p)

    assert abs(mc_grad.item() - expect) < 0.02, (
        f"RLOO gradient not unbiased: MC {mc_grad.item():.5f} vs analytic {expect:.5f}")

    print(f"[ok] Eq.17 RLOO gradient unbiased: MC {mc_grad.item():.5f} "
          f"vs analytic {expect:.5f}")


def test_sampled_orders_are_random() -> None:
    """The Gumbel-Max sampler must produce varied orders.

    A misplaced sign in the Gumbel transform makes every sample the identity
    order, which silently reduces the structure gradient to zero because the
    leave-one-out advantage factors sum to zero.
    """
    d = 6
    rho = torch.zeros(d, dtype=torch.float64)
    gen = torch.Generator().manual_seed(2)
    orders = {tuple(int(v) for v in sample_order(rho, generator=gen)) for _ in range(200)}
    assert len(orders) > 150, f"only {len(orders)} distinct orders out of {math.factorial(d)}"

    # With equal scores every ordering is equally likely, so the log probability
    # must be the same for all of them.
    value = log_q_rho(rho, torch.tensor([0, 1, 2, 3, 4, 5])).item()
    assert abs(value + math.log(math.factorial(d))) < 1e-10, (
        f"log q at equal scores is {value}, expected {-math.log(math.factorial(d))}")

    print(f"[ok] Gumbel sampler produces {len(orders)} distinct orders; "
          f"log q at equal scores = {value:.6f}")


def test_sampled_graphs_are_acyclic() -> None:
    """Theorem 1: any graph sampled from q_psi(G|C) is strictly acyclic."""
    d = 8
    rho = torch.randn(d, dtype=torch.float64, generator=torch.Generator().manual_seed(3))
    beta = torch.randn(d * 3, dtype=torch.float64, generator=torch.Generator().manual_seed(4))
    edges = [(i, j) for i in range(d) for j in range(i + 1, d)][: d * 3]
    c_mask = np.zeros((d, d))
    for i, j in edges:
        c_mask[i, j] = 1.0
    gen = torch.Generator().manual_seed(11)

    for _ in range(500):
        perm = sample_order(rho, generator=gen)
        b = sample_edges(beta, edges, generator=gen)
        g = build_graph(c_mask, b, edges, perm)

        # The sampled graph must be acyclic.
        assert _is_acyclic(g), "the sampled graph contains a cycle"
        # Every retained edge must respect the sampled ordering.
        pos = order_positions(perm)
        for k, (i, j) in enumerate(edges):
            if b[k] > 0 and g[i, j] > 0:
                assert pos[i] < pos[j], f"edge {i}->{j} violates the ordering"

    print("[ok] Theorem 1: 500 sampled graphs are all strictly acyclic")


def _is_acyclic(g: np.ndarray) -> bool:
    """Check that an adjacency matrix has no directed cycle."""
    d = g.shape[0]
    in_degree = g.sum(axis=0).astype(int)
    ready = [i for i in range(d) if in_degree[i] == 0]
    seen = 0
    while ready:
        node = ready.pop()
        seen += 1
        for j in range(d):
            if g[node, j] > 0:
                in_degree[j] -= 1
                if in_degree[j] == 0:
                    ready.append(j)
    return seen == d


def test_local_order_rloo_exact_unbiased() -> None:
    """Rao-Blackwellized closed-neighborhood PL gradient matches exact global gradient."""
    d = 5
    c = np.zeros((d, d), dtype=np.float64)
    for u, v in [(0, 1), (1, 2), (2, 3), (3, 4)]:
        c[u, v] = c[v, u] = 1.0
    a_c = torch.as_tensor(np.eye(d) + c, dtype=torch.float64)
    rho = torch.tensor([0.7, -0.3, 0.2, -0.8, 0.4], dtype=torch.float64)

    rng = np.random.default_rng(123)
    node_loss_table = {}
    for v in range(d):
        nbrs = [u for u in range(d) if c[u, v] > 0]
        for bits in itertools.product([0, 1], repeat=len(nbrs)):
            pa = tuple(u for u, bit in zip(nbrs, bits) if bit)
            node_loss_table[(v, pa)] = float(rng.uniform(0.5, 3.0))

    probs, node_losses_all, g_rho_all = [], [], []
    for perm_tuple in itertools.permutations(range(d)):
        perm = torch.tensor(perm_tuple, dtype=torch.long)
        rho_var = rho.clone().detach().requires_grad_(True)
        lq = log_q_rho(rho_var, perm)
        g_rho = torch.autograd.grad(lq, [rho_var])[0]
        pos = order_positions(perm).tolist()
        lv = torch.tensor(
            [node_loss_table[(v, tuple(u for u in range(d) if c[u, v] > 0 and pos[u] < pos[v]))]
             for v in range(d)],
            dtype=torch.float64,
        )
        probs.append(float(torch.exp(lq.detach())))
        node_losses_all.append(lv)
        g_rho_all.append(g_rho.detach())

    p_t = torch.tensor(probs, dtype=torch.float64)
    l_mat = torch.stack(node_losses_all)
    g_mat = torch.stack(g_rho_all)

    tot = l_mat.sum(dim=1)
    tot_c = tot - (p_t * tot).sum()
    grad_global = (p_t.unsqueeze(1) * tot_c.unsqueeze(1) * g_mat).sum(dim=0)

    loc = l_mat @ a_c.t()
    loc_c = loc - (p_t.unsqueeze(1) * loc).sum(dim=0, keepdim=True)
    grad_local = (p_t.unsqueeze(1) * loc_c * g_mat).sum(dim=0)

    max_diff = float((grad_global - grad_local).abs().max())
    var_global = float((p_t.unsqueeze(1) * (tot_c.unsqueeze(1) * g_mat - grad_global) ** 2).sum())
    var_local = float((p_t.unsqueeze(1) * (loc_c * g_mat - grad_local) ** 2).sum())
    assert max_diff < 1e-12, f"local PL gradient biased: max_diff={max_diff}"
    assert var_local < var_global, f"expected variance reduction: {var_local} vs {var_global}"
    print(f"[ok] Local-neighborhood PL gradient exact (max diff {max_diff:.2e}), "
          f"variance {var_global:.2f} -> {var_local:.2f}")


def main() -> None:
    test_pl_logprob_matches_bruteforce()
    test_pl_logprob_gradient()
    test_edge_gradient_matches_analytic()
    test_rloo_gradient_unbiased()
    test_local_order_rloo_exact_unbiased()
    test_sampled_orders_are_random()
    test_sampled_graphs_are_acyclic()
    print("\nall structure checks passed")


if __name__ == "__main__":
    main()
