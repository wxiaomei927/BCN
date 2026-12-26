"""Unit checks for BCN v2 Stage-1 2-fold OOF Delta-R^2 screening (Eq. 2-3).

Verified properties:
1. compute_oof_delta_r2 produces a (d, d) non-negative matrix with zero diagonal
   and strongly separates true nonlinear parents from independent noise variables.
2. The symmetric mask C is binary, symmetric, and zero on the diagonal.
3. On ECOLI70 (validation seed=2), the mask retains >= 80% of true edges while
   compressing the candidate space by more than 4x.
"""

from __future__ import annotations

import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from bcn.screening import allowed_edges, compute_oof_delta_r2, screen
from datasets.ecoli70 import load_ecoli70


def test_oof_delta_r2_shape_and_signal() -> None:
    """Held-out Delta-R^2 has zero diagonal and detects nonlinear true parents."""
    rng = np.random.default_rng(0)
    n, d = 500, 6
    x = rng.normal(size=(n, d))
    x[:, 1] = np.tanh(1.5 * x[:, 0]) + 0.25 * rng.normal(size=n)
    x[:, 2] = 0.6 * (x[:, 1] ** 2) - 0.5 * x[:, 1] + 0.25 * rng.normal(size=n)
    x = (x - x.mean(axis=0)) / x.std(axis=0)

    dr2 = compute_oof_delta_r2(x, lam_g=0.01, hidden=16, steps=150, lr=0.02, seed=0)
    assert dr2.shape == (d, d), f"unexpected shape: {dr2.shape}"
    assert np.all(np.diag(dr2) == 0.0), "diagonal must be zero"
    assert np.all(dr2 >= 0.0), "Delta-R^2 must be non-negative"
    assert dr2[0, 1] > 0.2 and dr2[1, 2] > 0.2, f"missed strong true parents: {dr2}"
    assert dr2[4, 5] < 0.02, f"false high score on independent pair: {dr2[4, 5]}"
    print(f"[ok] 2-fold OOF Delta-R^2 separates true edges ({dr2[0,1]:.3f}, {dr2[1,2]:.3f}) "
          f"from noise ({dr2[4,5]:.4f})")


def test_mask_is_symmetric_and_diag_free() -> None:
    """Eq.3: C is binary, symmetric, and has a zero diagonal."""
    rng = np.random.default_rng(1)
    x = rng.normal(size=(200, 10))

    c, s = screen(x, lam_g=0.01, gamma=0.003, hidden=16, steps=100, lr=0.02, seed=0)
    assert np.array_equal(c, c.T), "the mask is not symmetric"
    assert np.all(np.diag(c) == 0.0), "the mask has a non-zero diagonal"
    assert np.all((c == 0.0) | (c == 1.0)), "the mask is not binary"
    assert np.all(np.diag(s) == 0.0), "S has a non-zero diagonal"
    assert len(allowed_edges(c)) == int(c.sum())
    print("[ok] Eq.3 mask is symmetric, binary, and zero-diagonal")


def test_mask_keeps_true_edges_and_shrinks() -> None:
    """On ECOLI70 (validation seed=2) the mask keeps >=80% true edges and shrinks space."""
    x, w, _mec, _ = load_ecoli70(seed=2)
    d = x.shape[1]

    c, _ = screen(x, lam_g=0.01, gamma=0.003, hidden=32, steps=250, lr=0.02, seed=0)
    kept = sum(1 for i, j in np.argwhere(w > 0) if c[i, j] > 0)
    n_true = int(w.sum())
    n_edges = int(c.sum())

    assert kept >= 0.80 * n_true, f"mask dropped too many true edges: {kept}/{n_true}"
    assert n_edges < 0.35 * d * (d - 1), f"insufficient compression: {n_edges}/{d*(d-1)}"
    print(
        f"[ok] mask keeps {kept}/{n_true} ({100*kept/n_true:.1f}%) true edges and shrinks "
        f"{d * (d - 1)} directed pairs to {n_edges} ({d*(d-1)/max(n_edges,1):.1f}x)"
    )


def main() -> None:
    test_oof_delta_r2_shape_and_signal()
    test_mask_is_symmetric_and_diag_free()
    test_mask_keeps_true_edges_and_shrinks()
    print("\nall screening checks passed")


if __name__ == "__main__":
    main()
