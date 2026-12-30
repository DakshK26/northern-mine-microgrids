"""Profile exchanges of Section 5.4 and Section S6.1. The archive of raw runs is not needed."""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

TABLES = Path(__file__).resolve().parents[1] / "results"


def test_wind_match_preserves_energy_and_calm_hours():
    from timing import match_wind_energy

    donor = np.array([0., 1., 2., 6.])
    # Uniform scaling to 11 kWh would exceed the receiving fleet's 5 kW rating.
    matched, factor = match_wind_energy(donor, 11., 5.)
    assert factor == pytest.approx(2.)
    np.testing.assert_allclose(matched, [0., 2., 4., 5.])
    np.testing.assert_allclose(match_wind_energy(donor, 4.5, 5.)[0], donor / 2)
    np.testing.assert_allclose(match_wind_energy(donor, 15., 5.)[0], [0., 5., 5., 5.])
    with pytest.raises(ValueError, match="positive wind hours"):
        match_wind_energy(donor, 15.1, 5.)


def test_wind_replays_match_four_criterion_runs():
    w = pd.read_csv(TABLES / "wind_timing.csv")
    picks = pd.read_csv(TABLES / "presented_by_seed.csv")
    picks = picks[picks.regime == "clock"]
    assert set(w.site) == {"CS1", "CS3"}
    assert (w.peak_wind_mw <= w.rated_mw + 1e-9).all()
    for site, group in w.groupby("site"):
        assert set(group.method) == {"single_design", "two_stage"}
        for method, rows in group.groupby("method"):
            assert set(rows.seed) == set(range(1, 6))
            for seed, pair in rows.groupby("seed"):
                assert sorted(pair.case) == ["other_timing", "own"]
                cols = ["row", "wind_gwh", "rated_mw", "battery_mw", "battery_mwh"]
                np.testing.assert_allclose(pair.iloc[0][cols].to_numpy(float), pair.iloc[1][cols].to_numpy(float),
                                           rtol=0, atol=1e-9)
                if method == "two_stage":
                    expected = picks[(picks.site == site) & (picks.seed == seed)].diesel.item()
                    assert pair[pair.case == "own"].diesel_pct.item() == pytest.approx(expected, abs=1e-6)


def test_solar_replays_match_pooled_systems():
    solar = pd.read_csv(TABLES / "solar_timing.csv")
    picks = pd.read_csv(TABLES / "presented.csv")
    assert set(solar.site) == {"CS1", "CS2", "CS3"}
    for site, rows in solar.groupby("site"):
        pick = picks[picks.site == site].iloc[0]
        assert sorted(rows.year) == list(range(2005, 2018))
        assert (rows.source == pick.source).all() and (rows.row == pick.row).all()
        np.testing.assert_allclose(rows.pv_gwh, rows.pv_gwh.iloc[0], atol=1e-9, rtol=0)
        assert rows[rows.baseline].diesel_pct.item() == pytest.approx(pick.diesel, abs=1e-6)
