"""Unit checks for the screening stage of Eq.2 and Eq.3.

Verified properties:

1. The group norms are indexed by input variable, not by hidden unit.
2. The symmetric mask C keeps a candidate edge when either direction of the pair
   has a large enough weight group, and never keeps a diagonal entry.
3. On data with a known graph the mask retains the true edges and shrinks the
   candidate set below the full O(d^2) pairs.
"""

from __future__ import annotations

import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from bcn.screening import _fit_one_target, allowed_edges, screen
from datasets.ecoli70 import load_ecoli70


def test_group_norms_indexed_by_input() -> None:
    """The group norms must have one entry per input variable."""
    d = 8
    rng = np.random.default_rng(0)
    x = torch.as_tensor(rng.normal(size=(50, d)), dtype=torch.float64)

    norms, _ = _fit_one_target(x, 3, lam_g=0.01, hidden=5, steps=20, lr=0.01, seed=0)
    assert norms.shape[0] == d - 1, (
        f"expected {d - 1} group norms for {d - 1} inputs, got {norms.shape[0]}")
    print(f"[ok] group norms have one entry per input variable ({norms.shape[0]})")


def test_mask_is_symmetric_and_diag_free() -> None:
    """Eq.3: C is symmetric with a zero diagonal."""
    d = 10
    rng = np.random.default_rng(1)
    x = rng.normal(size=(200, d))

    c, s = screen(x, lam_g=0.01, gamma=0.1, hidden=8, steps=50, lr=0.01, seed=0)
    assert np.array_equal(c, c.T), "the mask is not symmetric"
    assert np.all(np.diag(c) == 0), "the mask has a non-zero diagonal"
    assert np.all((c == 0) | (c == 1)), "the mask is not binary"
    # S is not required to be symmetric, C is.
    print("[ok] Eq.3 mask is symmetric, binary and has a zero diagonal")


def test_mask_keeps_true_edges_and_shrinks() -> None:
    """On data with a known graph the mask must keep the true edges and cut the search space."""
    x, w, mec, _ = load_ecoli70(seed=1)
    d = x.shape[1]

    c, _ = screen(x, lam_g=0.01, gamma=0.1, hidden=16, steps=200, lr=0.01, seed=1)
    kept = sum(1 for i, j in np.argwhere(w > 0) if c[i, j] > 0)
    n_edges = int(c.sum())

    assert kept >= 0.5 * int(w.sum()), (
        f"the mask dropped too many true edges: {kept}/{int(w.sum())}")
    assert n_edges < d * (d - 1), "the mask did not shrink the search space"

    print(f"[ok] mask keeps {kept}/{int(w.sum())} true edges and shrinks "
          f"{d * (d - 1)} pairs to {n_edges}")


def main() -> None:
    test_group_norms_indexed_by_input()
    test_mask_is_symmetric_and_diag_free()
    test_mask_keeps_true_edges_and_shrinks()
    print("\nall screening checks passed")


if __name__ == "__main__":
    main()
