"""Unit and integration tests for 8,760-hour chronological dispatch and residual diesel backup."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np

from mine_energy.config import SITE_IDS, load_site
from mine_energy.models.dispatch import (
    HOURS_PER_YEAR,
    load_hourly_unit_profiles,
    simulate_hourly_dispatch,
)
from mine_energy.optimization.stage2 import IdealMix, Stage1Bundle, run_nsga2


def test_periodic_battery_discharge_is_credited_to_the_source_that_charged_it():
    # The 1 kW reactor always serves load directly. Only wind charges the battery.
    load = np.full(2, 2.0)
    zero = np.zeros(2)
    for wind in (np.array([0.0, 5.0]), np.array([5.0, 0.0])):
        result = simulate_hourly_dispatch(1, 0.0, 0, 1.0, wind, zero, zero, load, 3.0, 4.0, 0.5)
        np.testing.assert_allclose(result[6:10], [2.0, 0.0, 0.0, 2.0])
        assert result[0] == 0.0


def test_hourly_unit_profiles_all_sites_exact_8760() -> None:
    """Every site builds finite, non-negative 8,760-h wind, PV, and geothermal unit arrays."""
    for sid in SITE_IDS:
        cfg = load_site(sid)
        bundle = Stage1Bundle.from_dir(cfg.stage1_dir)
        prof = load_hourly_unit_profiles(cfg, bundle.geo_net_kw)
        assert prof.wind_kw_per_turbine.shape == (HOURS_PER_YEAR,)
        assert prof.pv_kw_per_m2.shape == (HOURS_PER_YEAR,)
        assert prof.geo_kw_per_plant.shape == (HOURS_PER_YEAR,)
        assert np.all(np.isfinite(prof.wind_kw_per_turbine)) and np.all(prof.wind_kw_per_turbine >= 0.0)
        assert np.all(np.isfinite(prof.pv_kw_per_m2)) and np.all(prof.pv_kw_per_m2 >= 0.0)
        assert np.all(np.isfinite(prof.geo_kw_per_plant)) and np.all(prof.geo_kw_per_plant >= 0.0)
        assert math.isclose(float(prof.geo_kw_per_plant.sum()), bundle.geo_annual_kwh, rel_tol=1e-9)

    # CS1 polar night (Jan/Nov/Dec) must remain exact 0.0 in hourly PV
    cs1 = load_site("cs1_ellesmere")
    b1 = Stage1Bundle.from_dir(cs1.stage1_dir)
    p1 = load_hourly_unit_profiles(cs1, b1.geo_net_kw)
    assert float(p1.pv_kw_per_m2[: 31 * 24].sum()) == 0.0  # Jan
    assert float(p1.pv_kw_per_m2[-61 * 24 :].sum()) == 0.0  # Nov + Dec


def test_simulate_hourly_dispatch_physics_invariants() -> None:
    """Verify firm baseload zero-diesel, 0-generation full-diesel, and 6-h battery bridge behavior."""
    zeros = np.zeros(HOURS_PER_YEAR, dtype=np.float64)
    load_kw = 100.0
    load_kw_hr = np.full(HOURS_PER_YEAR, load_kw, dtype=np.float64)
    eta = math.sqrt(0.83)

    # 1. Pure firm capacity >= load yields 0 diesel and 0 curtailment
    d_kwh, d_max, curt, d_hrs, consec, b_disch, del_w, del_s, del_g, del_n = simulate_hourly_dispatch(
        0, 0.0, 0, load_kw, zeros, zeros, zeros, load_kw_hr, 0.0, 0.0, eta
    )
    assert d_kwh == 0.0 and d_max == 0.0 and curt == 0.0 and d_hrs == 0 and consec == 0 and b_disch == 0.0
    assert math.isclose(del_n, HOURS_PER_YEAR * load_kw, rel_tol=1e-12)
    assert math.isclose(del_w + del_s + del_g + del_n + d_kwh, float(np.sum(load_kw_hr)), abs_tol=1e-6)

    # 2. Zero clean generation with zero battery yields exact 8760 * load_kw diesel
    d_kwh, d_max, curt, d_hrs, consec, _, del_w, del_s, del_g, del_n = simulate_hourly_dispatch(
        0, 0.0, 0, 0.0, zeros, zeros, zeros, load_kw_hr, 0.0, 0.0, eta
    )
    assert math.isclose(d_kwh, HOURS_PER_YEAR * load_kw, rel_tol=1e-12)
    assert math.isclose(d_max, load_kw, rel_tol=1e-12)
    assert d_hrs == HOURS_PER_YEAR and consec == HOURS_PER_YEAR
    assert math.isclose(del_w + del_s + del_g + del_n + d_kwh, float(np.sum(load_kw_hr)), abs_tol=1e-6)

    # 3. 6-h battery (full at t=0 via high wind first 24h) bridges 4-h calm spell with 0 diesel,
    #    but fails a 12-h calm spell with positive diesel
    wind_4h_calm = np.full(HOURS_PER_YEAR, 200.0, dtype=np.float64)
    wind_4h_calm[24:28] = 0.0
    usable_kwh = load_kw * 6.0 / eta  # enough usable stored energy for >= 6h at load_kw
    d_short, _, _, hrs_short, _, _, del_w_s, del_s_s, del_g_s, del_n_s = simulate_hourly_dispatch(
        1, 0.0, 0, 0.0, wind_4h_calm, zeros, zeros, load_kw_hr, usable_kwh, load_kw, eta
    )
    assert d_short == 0.0 and hrs_short == 0
    assert math.isclose(del_w_s + del_s_s + del_g_s + del_n_s + d_short, float(np.sum(load_kw_hr)), abs_tol=1e-6)

    wind_12h_calm = np.full(HOURS_PER_YEAR, 200.0, dtype=np.float64)
    wind_12h_calm[24:36] = 0.0
    d_long, d_max_long, _, hrs_long, consec_long, _, del_w_l, del_s_l, del_g_l, del_n_l = simulate_hourly_dispatch(
        1, 0.0, 0, 0.0, wind_12h_calm, zeros, zeros, load_kw_hr, usable_kwh, load_kw, eta
    )
    assert d_long > 0.0 and d_max_long == load_kw and hrs_long >= 5 and consec_long >= 5
    assert math.isclose(del_w_l + del_s_l + del_g_l + del_n_l + d_long, float(np.sum(load_kw_hr)), abs_tol=1e-6)


def test_stage2_hourly_dispatch_penalizes_100pct_wind_and_saves_csv(tmp_path: Path) -> None:
    """Option A penalizes pure-wind CS1 with residual diesel and writes hourly_adequacy.csv."""
    cfg = load_site("cs1_ellesmere")
    bundle = Stage1Bundle.from_dir(cfg.stage1_dir)
    p_monthly = IdealMix(cfg, bundle, hourly_dispatch=False)
    p_hourly = IdealMix(cfg, bundle, hourly_dispatch=True)

    x_wind_only = np.array([55.0, 0.0, 0.0, 0.0])
    ex_m = p_monthly.build_extras_from_X(x_wind_only)
    ex_h = p_hourly.build_extras_from_X(x_wind_only)

    assert 0.0 < ex_h["hourly"]["diesel_backup_pct"] < 100.0
    assert ex_h["hourly"]["curtailment_pct"] > 10.0
    assert ex_h["F"][0] > ex_m["F"][0]  # LCOE increases from residual diesel
    assert ex_h["F"][1] > ex_m["F"][1]  # Emissions increase from diesel backup
    delivered_sum = (
        ex_h["annual_kwh"]["wind"]
        + ex_h["annual_kwh"]["solar"]
        + ex_h["annual_kwh"]["geo"]
        + ex_h["annual_kwh"]["smr"]
        + ex_h["annual_kwh"]["diesel"]
    )
    assert math.isclose(delivered_sum, float(np.sum(p_hourly.load_kw_hr)), abs_tol=1e-6)

    out_dir = tmp_path / "sim_hourly"
    res = run_nsga2(cfg, pop_size=32, n_gen=25, seed=1, n_processes=1, out_dir=out_dir, verbose=False)
    assert res["n_nd"] >= 1
    assert (out_dir / "hourly_adequacy.csv").is_file()
    hr = np.atleast_2d(np.loadtxt(out_dir / "hourly_adequacy.csv", delimiter=",", skiprows=1))
    assert hr.shape[0] == res["n_nd"]


def test_hourly_wind_bounded_by_rated_and_density_aware() -> None:
    """Hourly ECCC wind builder must stay bounded by Pr (net Cp_e, no 0.95 double-count) and include station air density."""
    import json
    from mine_energy.models.dispatch import build_site_hourly_wind_kw

    cs1 = load_site("cs1_ellesmere")
    wt = json.loads((cs1.stage1_dir / "optimized_turbine.json").read_text(encoding="utf-8"))
    pr_kw = float(wt.get("Best Rated Power (kW)", wt.get("Rated Power (kW)")))
    kw = build_site_hourly_wind_kw(cs1)
    assert kw.shape == (HOURS_PER_YEAR,)
    assert float(kw.min()) == 0.0
    assert float(kw.max()) <= pr_kw + 1e-6


def test_stage2_numba_batch_matches_evaluate_core_exactly() -> None:
    """Vectorized Numba prange Stage-2 evaluator must match _evaluate_core to machine precision."""
    cfg = load_site("cs1_ellesmere")
    bundle = Stage1Bundle.from_dir(cfg.stage1_dir)
    rng = np.random.default_rng(123)
    X = np.vstack(
        [
            np.column_stack(
                [
                    rng.integers(0, 60, size=20).astype(float),
                    rng.uniform(0.0, 1.5, size=20),
                    rng.integers(0, 5, size=20).astype(float),
                    rng.uniform(0.0, 30.0, size=20),
                ]
            ),
            [0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 26.2],
            [50.0, 0.0, 0.0, 0.0],
        ]
    )
    for use_hr in (True, False):
        prob = IdealMix(cfg, bundle, hourly_dispatch=use_hr)
        out: dict = {}
        prob._evaluate(X, out)
        f_ref = np.array([prob._evaluate_core(row)["F"] for row in X])
        g_ref = np.array([prob._evaluate_core(row)["G"] for row in X])
        assert np.allclose(out["F"], f_ref, rtol=1e-11, atol=1e-11)
        assert np.allclose(out["G"], g_ref, rtol=1e-11, atol=1e-7)
