"""Unit checks for BCN v2 M-matrix log-det acyclicity and strict DAG extraction (Theorem 1).

Verified properties:
1. h_s(W) == 0 for every strictly acyclic DAG in the M-matrix domain W_s.
2. h_s(W) > 0 for cyclic graphs in W_s, and domain check returns False when rho(W o W) >= s.
3. Autograd gradient of h_s(W) matches exact analytic formula 2 W o (sI - W o W)^{-T}
   and central finite differences to < 1e-6.
4. extract_strict_dag produces strictly acyclic binary DAGs across 500 random dense matrices.
"""

from __future__ import annotations

import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from bcn.structure import (
    dagma_logdet_grad_analytic,
    dagma_logdet_h,
    extract_strict_dag,
    has_directed_path,
    is_acyclic,
)


def test_h_zero_on_dags() -> None:
    """Theorem 1(a): h_s(W) == 0 for every DAG regardless of edge weights."""
    rng = np.random.default_rng(0)
    for d in (4, 10, 20):
        # Random upper-triangular matrix permuted arbitrarily -> guaranteed DAG
        u = np.triu(rng.uniform(0.0, 1.5, size=(d, d)), k=1)
        perm = rng.permutation(d)
        w = torch.as_tensor(u[np.ix_(perm, perm)], dtype=torch.float64)
        h_val, ok = dagma_logdet_h(w, s=1.0)
        assert ok, "DAG must lie in M-matrix domain for any s > 0"
        assert abs(float(h_val.item())) < 1e-11, f"expected h=0 on DAG, got {h_val.item()}"
    print("[ok] Theorem 1(a): h_s(W) == 0 on arbitrary permuted DAGs")


def test_h_positive_on_cycles_and_domain_check() -> None:
    """Theorem 1(b): h_s(W) > 0 on cycles in W_s and False outside W_s."""
    # 3-cycle 0 -> 1 -> 2 -> 0 with weight 0.5 (spectral radius of W o W is 0.25 < 1.0)
    w_cyc = torch.tensor(
        [[0.0, 0.5, 0.0], [0.0, 0.0, 0.5], [0.5, 0.0, 0.0]], dtype=torch.float64
    )
    h_val, ok = dagma_logdet_h(w_cyc, s=1.0)
    assert ok, "small cycle should remain inside W_s"
    expected = -np.log(1.0 - 0.5 ** 6)
    assert abs(float(h_val.item()) - expected) < 1e-12, (
        f"cycle h mismatch: {h_val.item()} vs {expected}"
    )
    assert float(h_val.item()) > 0.0

    # Large 2-cycle outside domain (spectral radius of W o W = 1.44 > s = 1.0)
    w_out = torch.tensor([[0.0, 1.2], [1.2, 0.0]], dtype=torch.float64)
    _, ok_out = dagma_logdet_h(w_out, s=1.0)
    assert not ok_out, "matrix with spectral radius > s must return in_domain=False"
    print(f"[ok] Theorem 1(b): h_s(W)={h_val.item():.6f} matches exact -log(1-0.5^6) and detects out-of-domain")


def test_h_gradient_matches_analytic_and_fd() -> None:
    """Autograd of h_s(W) matches closed-form 2 W o (sI - W o W)^{-T} and finite differences."""
    rng = np.random.default_rng(7)
    d = 5
    w_np = rng.uniform(0.0, 0.35, size=(d, d))
    np.fill_diagonal(w_np, 0.0)

    w = torch.tensor(w_np, dtype=torch.float64, requires_grad=True)
    h_val, ok = dagma_logdet_h(w, s=1.2)
    assert ok
    h_val.backward()
    g_auto = w.grad.clone()

    g_ana = dagma_logdet_grad_analytic(w.detach(), s=1.2)
    assert torch.allclose(g_auto, g_ana, atol=1e-11), (
        f"analytic grad mismatch: max diff {(g_auto - g_ana).abs().max().item()}"
    )

    eps = 1e-6
    for i in range(d):
        for j in range(d):
            wp = w.detach().clone()
            wm = w.detach().clone()
            wp[i, j] += eps
            wm[i, j] -= eps
            hp, _ = dagma_logdet_h(wp, s=1.2)
            hm, _ = dagma_logdet_h(wm, s=1.2)
            fd = float((hp - hm).item()) / (2.0 * eps)
            assert abs(fd - float(g_auto[i, j].item())) < 1e-6, (
                f"FD mismatch at ({i},{j}): {fd} vs {g_auto[i,j].item()}"
            )
    print("[ok] h_s(W) autograd matches closed-form analytic formula and finite differences")


def test_extract_strict_dag_always_acyclic() -> None:
    """Theorem 1(c): greedy descending extraction guarantees strict acyclicity on 500 matrices."""
    rng = np.random.default_rng(19)
    for _ in range(500):
        d = int(rng.integers(5, 16))
        w = rng.uniform(0.0, 1.0, size=(d, d))
        g = extract_strict_dag(w, thr=0.15)
        assert is_acyclic(g), "extracted graph contains a cycle"
        assert np.all(np.diag(g) == 0.0), "extracted graph has a self-loop"
        assert np.all((g == 0.0) | (g == 1.0)), "extracted graph is not binary"

    # Also verify has_directed_path directly
    chain = np.array([[0, 1, 0], [0, 0, 1], [0, 0, 0]], dtype=np.float64)
    assert has_directed_path(chain, 0, 2)
    assert not has_directed_path(chain, 2, 0)
    print("[ok] Theorem 1(c): 500 extracted graphs are all strictly acyclic")


def main() -> None:
    test_h_zero_on_dags()
    test_h_positive_on_cycles_and_domain_check()
    test_h_gradient_matches_analytic_and_fd()
    test_extract_strict_dag_always_acyclic()
    print("\nall structure checks passed")


if __name__ == "__main__":
    main()
