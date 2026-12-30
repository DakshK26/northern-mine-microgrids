"""Non-dominated filter and discounted payback."""

from __future__ import annotations

import numpy as np

from mine_energy.analysis.pareto import non_dominated_mask


def test_non_dominated_mask_exact() -> None:
    """The filter must keep truly non-dominated points, not worst points."""
    pts = np.array(
        [
            [0.10, 10.0, 20.0],  # ND
            [0.20, 5.0, 25.0],   # ND
            [0.15, 12.0, 22.0],  # dominated by row 0
            [0.30, 30.0, 40.0],  # dominated by all above
        ]
    )
    mask = non_dominated_mask(pts)
    assert mask.tolist() == [True, True, False, False]


def test_discounted_payback_permanent_crossing() -> None:
    """Permanent discounted payback handles Year-16 BESS re-crossings and negative terminal NPV."""
    import math
    from mine_energy.economics import discounted_payback_year

    # Year-16 replacement pushes cumulative savings negative permanently -> must return inf
    pb_neg = discounted_payback_year(
        140e6, 10e6, 10e6, 25.5e6, timed_events_new=[(16.0, 250e6)]
    )
    assert math.isinf(pb_neg)

    # Year-16 replacement causes temporary re-crossing -> must return permanent crossing > 16 yr
    pb_recross = discounted_payback_year(
        140e6, 10e6, 10e6, 25.5e6, timed_events_new=[(16.0, 60e6)]
    )
    assert 16.0 < pb_recross < 30.0
