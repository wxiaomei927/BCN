"""Unit checks for BCN v2 CPD parameterisation, exact unbiased HSIC_u, and Stage-3 refinement.

Verified properties:
1. Eq.9 GMM constraints: weights sum to 1, sigma > floor, mixture mean == 0.
2. Eq.8 residual masking blocks non-parent inputs; BatchedMaskedMLP matches MaskedMLP.
3. Eq.12-13 HSIC: biased reference matches direct trace; vectorized exact_pairwise_hsic_matrix
   matches per-pair Song et al. (2012) unbiased HSIC_u to < 1e-6; local penalty prefers
   correct nonlinear direction X -> Y over Y -> X.
4. ContinuousBCN adjacency respects mask C and to_neural_anm produces well-scaled float64 ANM.
5. fit_1d_gmm_eb_em integrates to 1 as a valid probability density.
6. Stage-3 cv_backward_prune removes redundant shortcuts and eq14_acyclic_orient fixes reversals.
"""

from __future__ import annotations

import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from bcn.anm import BatchedMaskedMLP, ContinuousBCN, MaskedMLP, NeuralANM
from bcn.hsic import (
    exact_pairwise_gated_hsic,
    exact_pairwise_hsic_matrix,
    gaussian_kernel,
    hsic_statistic,
    local_independence,
    median_bandwidth,
    unbiased_hsic_1d_vec,
)
from bcn.pruning import cv_backward_prune, eq14_acyclic_orient, fit_1d_gmm_eb_em


def test_gmm_constraints() -> None:
    """Eq.9: weights normalise, scales stay positive, mixture mean is zero."""
    d, k = 6, 4
    anm = NeuralANM(d=d, hidden=8, n_components=k, sigma_min=1e-3, seed=5)

    w = anm.gmm.weights()
    assert torch.allclose(w.sum(dim=-1), torch.ones(d, dtype=w.dtype), atol=1e-12)
    sigma = anm.gmm.scales()
    assert (sigma > 1e-3).all()
    mu = anm.gmm.means()
    centred = (w * mu).sum(dim=-1)
    assert torch.allclose(centred, torch.zeros(d, dtype=mu.dtype), atol=1e-12)
    print("[ok] Eq.9 constraints: weights sum to 1, sigma above floor, mixture mean zero")


def test_residual_masking() -> None:
    """Eq.8: the mask blocks non-parent inputs."""
    d = 3
    anm = NeuralANM(d=d, hidden=16, n_components=2, seed=9)
    x = torch.randn(50, d, dtype=torch.float64)
    graph = torch.zeros(d, d, dtype=torch.float64)
    graph[0, 1] = 1.0

    resid = anm.residuals(x, graph)
    x2 = x.clone()
    x2[:, 2] += 100.0
    resid2 = anm.residuals(x2, graph)
    assert torch.allclose(resid[:, 1], resid2[:, 1], atol=1e-12)
    print("[ok] Eq.8 residuals: parent mask blocks non-parent inputs")


def test_hsic_matches_direct_trace() -> None:
    """Biased HSIC reference matches direct trace computation."""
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

    assert abs(got - want) < 1e-12
    print(f"[ok] Reference HSIC matches direct trace ({got:.10f})")


def test_exact_pairwise_hsic_matches_per_pair_reference() -> None:
    """Vectorized BLAS exact_pairwise_hsic_matrix equals per-pair Song et al. HSIC_u."""
    m, d = 64, 5
    g = torch.Generator().manual_seed(17)
    x = torch.randn(m, d, dtype=torch.float32, generator=g)
    resid = torch.randn(m, d, dtype=torch.float32, generator=g)
    resid[:, 1] = 0.8 * x[:, 0] + 0.3 * resid[:, 1]

    h_mat = exact_pairwise_hsic_matrix(x, resid, m_hsic=m)
    for i in range(d):
        for j in range(d):
            ref = unbiased_hsic_1d_vec(resid[:, j].numpy(), x[:, i : i + 1].numpy())
            assert abs(float(h_mat[i, j].item()) - ref) < 1e-6, (
                f"mismatch at ({i},{j}): {h_mat[i,j].item()} vs {ref}"
            )
    assert float(h_mat[0, 1].item()) > 0.02, "failed to detect strong dependence"

    # Also verify gradient flows smoothly to W_adj
    w_adj = torch.full((d, d), 0.5, dtype=torch.float32, requires_grad=True)
    pen = exact_pairwise_gated_hsic(x, w_adj, resid, m_hsic=m)
    pen.backward()
    assert w_adj.grad is not None and float(w_adj.grad[0, 1].item()) > 0.0, (
        "edge-gated HSIC must push dependent edge weight downward"
    )
    print(f"[ok] Vectorized exact_pairwise_hsic_matrix matches Song et al. HSIC_u "
          f"(dep H[0,1]={h_mat[0,1].item():.4f}, dL/dW={w_adj.grad[0,1].item():.4f})")


def test_local_penalty_prefers_correct_direction() -> None:
    """Eq.12: local penalty is smaller for true X -> Y than reversed Y -> X."""
    n = 400
    g = torch.Generator().manual_seed(8)
    x = torch.randn(n, dtype=torch.float64, generator=g)
    y = x ** 2 + 0.3 * torch.randn(n, dtype=torch.float64, generator=g)
    data = torch.stack([x, y], dim=1)

    graph_correct = torch.tensor([[0.0, 1.0], [0.0, 0.0]], dtype=torch.float64)
    graph_reversed = torch.tensor([[0.0, 0.0], [1.0, 0.0]], dtype=torch.float64)

    penalties = {}
    for name, graph in (("correct", graph_correct), ("reversed", graph_reversed)):
        anm = NeuralANM(d=2, hidden=32, n_components=2, seed=3)
        opt = torch.optim.Adam(anm.parameters(), lr=0.02)
        for _ in range(300):
            opt.zero_grad(set_to_none=True)
            anm.total_nll(data, graph).backward()
            opt.step()
        penalties[name] = local_independence(
            data, graph, anm.residuals(data, graph)
        ).item()

    assert penalties["reversed"] > penalties["correct"]
    print(f"[ok] Eq.12 local penalty favours correct direction: "
          f"{penalties['correct']:.6f} < {penalties['reversed']:.6f}")


def test_batched_mlp_matches_per_node() -> None:
    """BatchedMaskedMLP reproduces per-node MaskedMLP and skip masking."""
    d, hidden, m = 6, 12, 40
    g = torch.Generator().manual_seed(21)
    x = torch.randn(m, d, dtype=torch.float64, generator=g)
    graph = torch.triu((torch.rand(d, d, generator=g) < 0.3).to(torch.float64), 1)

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

    want = torch.stack([refs[j](x * graph[:, j].unsqueeze(0)) for j in range(d)], dim=1)
    got = batched(x, graph)
    assert torch.allclose(got, want, atol=1e-12)
    for j in range(d):
        assert torch.allclose(batched.forward_node(x, graph, j), want[:, j], atol=1e-12)

    mlp_skip = BatchedMaskedMLP(d, hidden, seed=7, use_skip=True)
    got_s = mlp_skip(x, graph)
    for j in range(d):
        assert torch.allclose(mlp_skip.forward_node(x, graph, j), got_s[:, j], atol=1e-12)
    print("[ok] BatchedMaskedMLP matches per-node reference and forward_node with skip")


def test_continuous_bcn_and_transfer() -> None:
    """ContinuousBCN adjacency obeys mask C and transfers cleanly to float64 NeuralANM."""
    d = 5
    c_mask = np.zeros((d, d), dtype=np.float64)
    c_mask[0, 1] = c_mask[1, 0] = 1.0
    c_mask[1, 2] = c_mask[2, 1] = 1.0
    cont = ContinuousBCN(d=d, c_mask=c_mask, hidden=16, n_components=3, seed=0)
    w = cont.adjacency()
    assert float(w[0, 3].item()) == 0.0 and float(w[2, 4].item()) == 0.0
    assert float(w[0, 1].item()) > 0.0

    rng = np.random.default_rng(3)
    x = rng.normal(size=(120, d))
    g_star = np.zeros((d, d), dtype=np.float64)
    g_star[0, 1] = 1.0
    g_star[1, 2] = 1.0
    anm = cont.to_neural_anm(g_star, w.detach().numpy(), x, sigma_min=1e-3, seed=0)
    nll = anm.total_nll(torch.as_tensor(x, dtype=torch.float64), torch.as_tensor(g_star, dtype=torch.float64))
    assert np.isfinite(float(nll.item()))
    print(f"[ok] ContinuousBCN masks non-candidates and transfers to NeuralANM (init NLL={nll.item():.2f})")


def test_fit_1d_gmm_eb_em_valid_density() -> None:
    """Empirical-Bayes 1D EM-GMM defines a valid normalised probability density."""
    rng = np.random.default_rng(11)
    r_tr = np.concatenate([rng.normal(-1.0, 0.3, 200), rng.normal(1.0, 0.5, 200)])
    grid = np.linspace(-6.0, 6.0, 2401)
    log_p = fit_1d_gmm_eb_em(r_tr, grid, k_comp=3)
    integral = float(np.trapezoid(np.exp(log_p), grid))
    assert abs(integral - 1.0) < 1e-2, f"density integral {integral} != 1"
    print(f"[ok] Empirical-Bayes 1D EM-GMM integrates to {integral:.5f}")


def test_cv_backward_prune_removes_shortcut() -> None:
    """Stage-3 batched Vuong pruning removes a redundant shortcut while keeping true chain."""
    rng = np.random.default_rng(42)
    n = 600
    x0 = rng.normal(size=n)
    x1 = np.tanh(1.2 * x0) + 0.5 * x0 + rng.uniform(-0.3, 0.3, size=n)
    x2 = np.tanh(1.2 * x1) - 0.6 * x1 + rng.uniform(-0.3, 0.3, size=n)
    x = np.column_stack([x0, x1, x2])
    x = (x - x.mean(axis=0)) / x.std(axis=0)

    g_in = np.array([[0.0, 1.0, 1.0], [0.0, 0.0, 1.0], [0.0, 0.0, 0.0]], dtype=np.float64)
    g_out = cv_backward_prune(x, g_in, k_folds=5, threshold=2.0, use_gmm=True, steps=150, seed=0)
    assert g_out[0, 1] == 1.0 and g_out[1, 2] == 1.0, f"true edges dropped: {g_out}"
    assert g_out[0, 2] == 0.0, f"redundant shortcut 0->2 was not pruned: {g_out}"
    print("[ok] Stage-3 batched CV Vuong pruning removes redundant shortcut and retains true chain")


def test_eq14_acyclic_orient_fixes_reversal() -> None:
    """Stage-3 Eq.(14) acyclic orientation flips reversed nonlinear edge Y -> X to X -> Y."""
    rng = np.random.default_rng(7)
    n = 400
    x0 = rng.normal(size=n)
    x1 = x0 ** 2 + 0.3 * rng.normal(size=n)
    x = np.column_stack([x0, x1])
    x = (x - x.mean(axis=0)) / x.std(axis=0)

    g_rev = np.array([[0.0, 0.0], [1.0, 0.0]], dtype=np.float64)
    g_out = eq14_acyclic_orient(x, g_rev, lam_c=0.05, k_folds=5, use_gmm=True, steps=150, seed=0)
    assert g_out[0, 1] == 1.0 and g_out[1, 0] == 0.0, f"failed to fix reversal: {g_out}"
    print("[ok] Stage-3 Eq.(14) acyclic orientation corrects reversed nonlinear edge")


def main() -> None:
    test_gmm_constraints()
    test_residual_masking()
    test_hsic_matches_direct_trace()
    test_exact_pairwise_hsic_matches_per_pair_reference()
    test_local_penalty_prefers_correct_direction()
    test_batched_mlp_matches_per_node()
    test_continuous_bcn_and_transfer()
    test_fit_1d_gmm_eb_em_valid_density()
    test_cv_backward_prune_removes_shortcut()
    test_eq14_acyclic_orient_fixes_reversal()
    print("\nall CPD & HSIC checks passed")


if __name__ == "__main__":
    main()
