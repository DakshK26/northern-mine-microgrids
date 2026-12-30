"""Pareto dominance for minimized objectives."""

from __future__ import annotations

import numpy as np


def non_dominated_mask(F: np.ndarray) -> np.ndarray:
    """Return boolean mask of truly non-dominated rows for minimization."""
    pts = np.asarray(F, dtype=float)
    n = len(pts)
    if n == 0:
        return np.zeros(0, dtype=bool)
    is_nd = np.ones(n, dtype=bool)
    for i in range(n):
        if not is_nd[i]:
            continue
        # Is row i dominated by any other row?
        dominated_by_other = np.all(pts <= pts[i], axis=1) & np.any(pts < pts[i], axis=1)
        if np.any(dominated_by_other):
            is_nd[i] = False
        else:
            # Mark any row strictly dominated by i as False
            dominates_other = np.all(pts[i] <= pts, axis=1) & np.any(pts[i] < pts, axis=1)
            is_nd[dominates_other] = False
    return is_nd
