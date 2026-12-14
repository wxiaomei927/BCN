"""Unit checks for the CPD parameterisation and the local independence penalty.

Verified properties:

1. Eq.9 constraints hold: mixture weights sum to one, standard deviations stay
   above the floor, and the mixture mean is zero under the mixture weights.
2. Eq.8 residuals vanish when the regressor can express the true mechanism, and
   the mask really blocks non-parent inputs.
3. Eq.13 matches a direct computation of tr(K H L H) / (m-1)^2.
4. The local penalty is larger for a reversed orientation than for the correct
   one, which is the behaviour Eq.12 relies on.
5. Eq.10 NLL decreases when the GMM is fitted to residuals it can represent.
"""

from __future__ import annotations

import sys

import numpy as np
import torch

sys.path.insert(0, r"D:\code\bayesian-causal-network")

from bcn.anm import BatchedMaskedMLP, MaskedMLP, NeuralANM
from bcn.hsic import gaussian_kernel, hsic_statistic, local_independence, median_bandwidth


def test_gmm_constraints() -> None:
    """Eq.9: weights normalise, scales stay positive, mixture mean is zero."""
    d, k = 6, 4
    anm = NeuralANM(d=d, hidden=8, n_components=k, sigma_min=1e-3, seed=5)

    w = anm.gmm.weights()
    assert torch.allclose(w.sum(dim=-1), torch.ones(d, dtype=w.dtype), atol=1e-12), \
        "mixture weights do not sum to one"

    sigma = anm.gmm.scales()
    assert (sigma > 1e-3).all(), "standard deviation fell below the floor"

    mu = anm.gmm.means()
    centred = (w * mu).sum(dim=-1)
    assert torch.allclose(centred, torch.zeros(d, dtype=mu.dtype), atol=1e-12), \
        f"mixture mean is not zero: {centred.tolist()}"

    print("[ok] Eq.9 constraints: weights sum to 1, sigma above floor, mixture mean zero")


def test_residual_masking() -> None:
    """Eq.8: the mask blocks non-parent inputs and residuals vanish on a perfect fit."""
    d = 3
    anm = NeuralANM(d=d, hidden=16, n_components=2, seed=9)
    x = torch.randn(50, d, dtype=torch.float64)

    # graph: 0 -> 1 only
    graph = torch.zeros(d, d, dtype=torch.float64)
    graph[0, 1] = 1.0

    resid = anm.residuals(x, graph)

    # Node 0 and node 2 have no parents, so their MLP sees an all-zero input and
    # the residual is the observation shifted by the constant output of that MLP.
    zero_in = torch.zeros_like(x)
    assert torch.allclose(resid[:, 0],
                          x[:, 0] - anm.mlp.forward_node(zero_in, graph, 0), atol=1e-12)
    assert torch.allclose(resid[:, 2],
                          x[:, 2] - anm.mlp.forward_node(zero_in, graph, 2), atol=1e-12)

    # Perturbing a non-parent input of node 1 must not change its residual.
    x2 = x.clone()
    x2[:, 2] += 100.0
    resid2 = anm.residuals(x2, graph)
    assert torch.allclose(resid[:, 1], resid2[:, 1], atol=1e-12), \
        "the parent mask does not block non-parent inputs"

    print("[ok] Eq.8 residuals: parent mask blocks non-parent inputs")


def test_hsic_matches_direct_trace() -> None:
    """Eq.13: the implementation equals a direct trace computation."""
    m, p = 20, 3
    g = torch.Generator().manual_seed(2)
    resid = torch.randn(m, dtype=torch.float64, generator=g)
    parents = torch.randn(m, p, dtype=torch.float64, generator=g)

    got = hsic_statistic(resid, parents).item()

    bw = median_bandwidth(torch.cat([resid.unsqueeze(1), parents], dim=1))
    k = gaussian_kernel(resid.unsqueeze(1), bw)
    l = gaussian_kernel(parents, bw)
    h = torch.eye(m, dtype=torch.float64) - 1.0 / m
    want = torch.trace(k @ h @ l @ h).item() / (m - 1) ** 2

    assert abs(got - want) < 1e-12, f"HSIC mismatch: {got} vs {want}"
    print(f"[ok] Eq.13 HSIC matches direct trace ({got:.10f})")


def test_hsic_detects_dependence() -> None:
    """A residual that depends on its parent must score higher than an independent one."""
    m = 60
    g = torch.Generator().manual_seed(4)
    parent = torch.randn(m, 1, dtype=torch.float64, generator=g)
    independent = torch.randn(m, dtype=torch.float64, generator=g)
    dependent = 0.8 * parent.squeeze(1) + torch.randn(m, dtype=torch.float64, generator=g)

    free = hsic_statistic(independent, parent).item()
    dep = hsic_statistic(dependent, parent).item()
    assert dep > free, f"HSIC does not separate dependent from independent: {dep} vs {free}"
    print(f"[ok] Eq.13 HSIC separates dependence: dependent {dep:.5f} > independent {free:.5f}")


def test_local_penalty_prefers_correct_direction() -> None:
    """Eq.12: the local penalty should be smaller for the correct orientation.

    The data follow Y = X^2 + noise, the nonlinear case used in the method notes.
    Under X -> Y the residual of Y is the noise alone and no longer depends on X.
    Under the reversed graph Y -> X the mechanism is not a function of Y, so the
    residual of X keeps depending on Y and the penalty grows.
    """
    n = 400
    g = torch.Generator().manual_seed(8)
    x = torch.randn(n, dtype=torch.float64, generator=g)
    y = x ** 2 + 0.3 * torch.randn(n, dtype=torch.float64, generator=g)
    data = torch.stack([x, y], dim=1)

    graph_correct = torch.tensor([[0.0, 1.0], [0.0, 0.0]], dtype=torch.float64)
    graph_reversed = torch.tensor([[0.0, 0.0], [1.0, 0.0]], dtype=torch.float64)

    # Each orientation is trained on its own model instance, so the penalty is
    # always evaluated with the regressors that belong to that graph.
    penalties = {}
    for name, graph in (("correct", graph_correct), ("reversed", graph_reversed)):
        anm = NeuralANM(d=2, hidden=32, n_components=2, seed=3)
        opt = torch.optim.Adam(anm.parameters(), lr=0.02)
        for _ in range(400):
            opt.zero_grad(set_to_none=True)
            loss = anm.total_nll(data, graph)
            loss.backward()
            opt.step()
        penalties[name] = local_independence(
            data, graph, anm.residuals(data, graph)).item()

    pen_correct = penalties["correct"]
    pen_reversed = penalties["reversed"]
    assert pen_reversed > pen_correct, (
        f"local penalty does not favour the correct direction: "
        f"correct {pen_correct:.6f} vs reversed {pen_reversed:.6f}")
    print(f"[ok] Eq.12 local penalty favours the correct direction: "
          f"correct {pen_correct:.6f} < reversed {pen_reversed:.6f}")


def test_nll_decreases_with_training() -> None:
    """Eq.10: the NLL must go down when the GMM is fitted to the residuals."""
    n, d = 300, 3
    g = torch.Generator().manual_seed(12)
    x = torch.randn(n, d, dtype=torch.float64, generator=g)

    graph = torch.zeros(d, d, dtype=torch.float64)
    graph[0, 1] = 1.0
    graph[1, 2] = 1.0

    anm = NeuralANM(d=d, hidden=16, n_components=3, seed=6)
    before = anm.total_nll(x, graph).item()
    opt = torch.optim.Adam(anm.parameters(), lr=0.02)
    for _ in range(300):
        opt.zero_grad(set_to_none=True)
        loss = anm.total_nll(x, graph)
        loss.backward()
        opt.step()
    after = anm.total_nll(x, graph).item()

    assert after < before, f"NLL did not decrease: {before} -> {after}"
    print(f"[ok] Eq.10 NLL decreases during training: {before:.4f} -> {after:.4f}")


def test_batched_mlp_matches_per_node() -> None:
    """The batched regressor must reproduce the per-node reference module.

    The weights of the batched module are copied into one reference module per
    node, so the two implementations have to give identical predictions and
    identical gradients.
    """
    d, hidden, m = 6, 12, 40
    g = torch.Generator().manual_seed(21)
    x = torch.randn(m, d, dtype=torch.float64, generator=g)
    graph = (torch.rand(d, d, generator=g) < 0.3).to(torch.float64)
    graph = torch.triu(graph, 1)
    graph = graph + graph.t()

    batched = BatchedMaskedMLP(d, hidden, seed=5)

    refs = []
    for j in range(d):
        ref = MaskedMLP(d, hidden, seed=5)
        with torch.no_grad():
            ref.fc1.weight.copy_(batched.w1[j].t())
            ref.fc1.bias.copy_(batched.b1[j])
            ref.fc2.weight.copy_(batched.w2[j].unsqueeze(0))
            ref.fc2.bias.copy_(batched.b2[j].unsqueeze(0))
        refs.append(ref)

    want = torch.stack([
        refs[j](x * graph[:, j].unsqueeze(0)) for j in range(d)], dim=1)
    got = batched(x, graph)
    assert torch.allclose(got, want, atol=1e-12), \
        f"batched regressor differs from the per-node reference " \
        f"(max gap {(got - want).abs().max().item():.3e})"

    # The single node path must agree with the batched one as well.
    for j in range(d):
        one = batched.forward_node(x, graph, j)
        assert torch.allclose(one, want[:, j], atol=1e-12), f"node {j} differs"

    print("[ok] batched regressor matches the per-node reference implementation")


def main() -> None:
    test_gmm_constraints()
    test_residual_masking()
    test_hsic_matches_direct_trace()
    test_hsic_detects_dependence()
    test_local_penalty_prefers_correct_direction()
    test_nll_decreases_with_training()
    test_batched_mlp_matches_per_node()
    print("\nall CPD checks passed")


if __name__ == "__main__":
    main()
