"""Pairwise comparison matrices: priorities, consistency and repair.

Every function accepts a stack of matrices, shape ``(..., n, n)``, unless noted.
"""

from __future__ import annotations

import numpy as np

SCALE_MAX = 9.0

# Saaty's random consistency index for n = 1..15.
RANDOM_INDEX = (0, 0, 0.58, 0.90, 1.12, 1.24, 1.32, 1.41, 1.45, 1.49, 1.51, 1.48, 1.56, 1.57, 1.59)


def matrix_from_judgments(upper, n: int) -> np.ndarray:
    """Build reciprocal matrices from upper-triangle judgments, row by row."""
    upper = np.asarray(upper, dtype=float)
    rows, cols = np.triu_indices(n, 1)
    if upper.shape[-1] != len(rows):
        raise ValueError(f"{n} items need {len(rows)} judgments, got {upper.shape[-1]}")
    if not (np.isfinite(upper).all() and (upper > 0).all()):
        raise ValueError("judgments must be positive, finite numbers")
    a = np.ones(upper.shape[:-1] + (n, n))
    a[..., rows, cols] = upper
    a[..., cols, rows] = 1 / upper
    return a


def priorities(a, tol: float = 1e-13, max_iter: int = 5000) -> np.ndarray:
    """Principal right eigenvector, normalised to sum 1 (power iteration)."""
    a = np.asarray(a, dtype=float)
    w = np.full(a.shape[:-1], 1 / a.shape[-1])
    for _ in range(max_iter):
        new = np.einsum("...ij,...j->...i", a, w)
        new /= new.sum(-1, keepdims=True)
        if np.abs(new - w).max() < tol:
            return new
        w = new
    raise RuntimeError("priorities did not converge")


def consistency_ratio(a) -> np.ndarray | float:
    """Saaty's consistency ratio; 0 when there are fewer than three items."""
    a = np.asarray(a, dtype=float)
    n = a.shape[-1]
    if n > len(RANDOM_INDEX):
        raise ValueError(f"consistency ratio is only tabulated up to {len(RANDOM_INDEX)} items")
    if n < 3:
        out = np.zeros(a.shape[:-2])
    else:
        w = priorities(a)
        lam = np.einsum("...ij,...j->...i", a, w).sum(-1)  # w sums to 1
        out = np.maximum((lam - n) / (n - 1) / RANDOM_INDEX[n - 1], 0)
    return float(out) if out.ndim == 0 else out


def repair_suggestions(a) -> list[dict]:
    """For one matrix, how much each single judgment contributes to inconsistency.

    Each judgment is dropped, the value implied by all the others is computed
    with Harker's method for incomplete matrices, and the consistency ratio is
    recomputed with that value in place. Largest improvement first.
    """
    a = np.asarray(a, dtype=float)
    if a.ndim != 2:
        raise ValueError("repair_suggestions takes a single matrix")
    n = len(a)
    if n < 3:
        return []
    before = consistency_ratio(a)
    out = []
    for i, j in zip(*np.triu_indices(n, 1)):
        h = a.copy()
        h[i, j] = h[j, i] = 0
        h[i, i] = h[j, j] = 2
        w = priorities(h)
        implied = float(np.clip(w[i] / w[j], 1 / SCALE_MAX, SCALE_MAX))
        fixed = a.copy()
        fixed[i, j], fixed[j, i] = implied, 1 / implied
        after = consistency_ratio(fixed)
        out.append(
            {"i": int(i), "j": int(j), "current": float(a[i, j]), "implied": implied,
             "cr_before": before, "cr_after": after}
        )
    return sorted(out, key=lambda r: r["cr_after"])
