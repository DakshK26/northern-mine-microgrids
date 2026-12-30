"""Consistency of the saved results behind Section 5. The archive of raw runs is not needed."""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

TABLES = Path(__file__).resolve().parents[1] / "results"
SITES = ["CS1", "CS2", "CS3"]


def test_matched_comparison():
    pairs = pd.read_csv(TABLES / "matched_cost.csv")
    assert sorted(zip(pairs.site, pairs.seed)) == [(s, i) for s in SITES for i in range(1, 6)]
    assert pairs.eligible.between(1, pairs.candidates).all()
    for column in ("Emissions_gCO2e_per_kWh", "Social_Disagreement_%"):
        assert (pairs["expanded_" + column] <= pairs["restricted_" + column]).all()
    saving = 100 * (1 - pairs["expanded_LCOE_$/kWh"] / pairs["restricted_LCOE_$/kWh"])
    np.testing.assert_allclose(saving, pairs.saving_pct)
    assert (saving > 0).all()


def test_load_variations_preserve_consumption():
    from discussion import loads

    load = pd.read_csv(TABLES / "systems/CS3/hourly.csv").load_kw.to_numpy()
    cases = dict(loads(load))
    assert len(cases) == 26
    for label, values in cases.items():
        assert values.sum() == pytest.approx(load.sum())
        if label != "flat":
            np.testing.assert_allclose(values.reshape(-1, 24).sum(1), load.reshape(-1, 24).sum(1))
        if label.startswith("shift"):
            np.testing.assert_array_equal(np.sort(values), np.sort(load))
    np.testing.assert_array_equal(cases["shift_00"], load)
    assert cases["amplified"].max() > load.max()


@pytest.mark.parametrize("site", SITES)
def test_fixed_equipment_checks(site):
    def records(name):
        df = pd.read_csv(TABLES / f"{name}.csv")
        return df[df.site == site]

    pick = records("presented").iloc[0]
    months = records("seasonal_dispatch")
    assert sorted(months.month) == list(range(1, 13))
    supply = months[[k + "_gwh" for k in ("geo", "wind", "pv", "smr", "battery", "diesel")]]
    np.testing.assert_allclose(supply.sum(axis=1), months.demand_gwh)
    assert months.diesel_gwh.sum() == pytest.approx(pick.diesel_gwh)
    assert months.curtailed_gwh.sum() == pytest.approx(pick.curtailed_gwh)

    outages = records("unit_outage")
    demand = records("load_shape")
    assert sorted(outages.day) == list(range(1, 366))
    assert len(demand) == demand.case.nunique() == 26
    assert demand.query("case == 'shift_00'").required_diesel_pct.item() == pytest.approx(pick.diesel, abs=1e-7)
    for frame in (outages, demand):
        np.testing.assert_allclose(frame.backup_mw, pick.peak_diesel_mw)
        exceeds = frame.required_peak_mw > frame.backup_mw + 1e-9
        np.testing.assert_array_equal(exceeds, frame.uncovered_hours > 0)
        np.testing.assert_array_equal(exceeds, frame.uncovered_mwh > 1e-9)
        assert (frame.uncovered_mwh + 1e-9 >= frame.required_peak_mw - frame.backup_mw).all()

    ranked = records("ranking_precision").set_index("rule")
    assert set(ranked.index) == {"grid", "unrounded"}
    assert (ranked.loc["grid", "source"], ranked.loc["grid", "row"]) == (pick.source, pick.row)
    costs = records("discount_payback").set_index("discount_rate").sort_index()
    assert len(costs) == 6
    for col in ("savings_musd", "payback_yr"):
        assert costs.loc[0.0718, col] == pytest.approx(pick[col])
    assert costs.payback_yr.is_monotonic_increasing
    assert costs.savings_musd.is_monotonic_decreasing
