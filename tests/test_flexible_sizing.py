"""SMR load following, free battery sizing and the cost factors used in the sensitivity cases."""
import numpy as np
import pandas as pd
import pytest

from mine_energy.analysis.sensitivity import NORTHERN_CAPEX_MULTIPLIERS, NORTHERN_OM_MULTIPLIERS, SENSITIVITY_SCENARIOS
from mine_energy.config import load_site
from mine_energy.models import nuclear
from mine_energy.models.dispatch import simulate_hourly_dispatch
from mine_energy.optimization.joint_stage2 import JointIdealMix
from mine_energy.optimization.stage2 import HardwareMenu, IdealMix, Stage1Bundle, model_for_saved_row, run_nsga2

ROWS = np.array([[4, .05, 1, 10, 6.3, 4.], [6, 0, 0, 15, 0, 2], [0, .02, 2, 0, 20, 12], [9, .1, 0, 5, 1.5, 24]], float)


def model(code="cs3", **options):
    site = load_site(code)
    return IdealMix(site, Stage1Bundle.from_dir(site.stage1_dir), screen_emissions=True, max_diesel_backup_frac=.03, **options)


def test_smr_follows_load_between_its_limits():
    load, wind, zero = np.array([10., 10., 10., 10.]), np.array([0., 3., 7., 12.]), np.zeros(4)
    trace = np.empty((4, 8))
    out = simulate_hourly_dispatch(1, 0., 0, 8., wind, zero, zero, load, 0., 0., .9, trace, .5)
    # Reactor output by hand: 8 (full), 7 (follows), 4 (minimum), 4 (minimum, 6 kW of wind spilled)
    np.testing.assert_allclose(trace[:, 1], [8., 10., 11., 16.])
    assert out[0] == pytest.approx(2.) and out[2] == pytest.approx(1. + 6.)
    assert out[9] == pytest.approx(8 + 7 + 4 + 4) and out[6] == pytest.approx(0 + 3 + 6 + 6)
    fixed = simulate_hourly_dispatch(1, 0., 0, 8., wind, zero, zero, load, 0., 0., .9)
    assert out[0] == fixed[0] and out[2] < fixed[2] and out[6] > fixed[6]


def test_full_minimum_output_reproduces_constant_operation():
    rng = np.random.default_rng(3)
    load, wind = 10 + rng.random(8760), 12 * rng.random(8760)
    zero = np.zeros(8760)
    args = (1, 0., 0, 6., wind, zero, zero, load, 20., 5., .91)
    assert simulate_hourly_dispatch(*args) == simulate_hourly_dispatch(*args, None, 1.)


@pytest.mark.parametrize("minimum", [.2, .5, 1.])
def test_periodic_year_and_energy_balance_with_battery_and_flexible_smr(minimum):
    rng = np.random.default_rng(7)
    load, wind = 10 + rng.random(8760), 15 * rng.random(8760)
    zero, trace = np.zeros(8760), np.empty((8760, 8))
    out = simulate_hourly_dispatch(1, 0., 0, 6., wind, zero, zero, load, 30., 5., .91, trace, minimum)
    q, clean, start, charge, discharge, diesel, spill, end = trace.T
    np.testing.assert_allclose(q + charge + spill, clean + discharge + diesel, atol=1e-9)
    np.testing.assert_allclose(start, np.roll(end, 1), atol=1e-8)
    assert out[0] + sum(out[6:]) == pytest.approx(load.sum(), rel=1e-12)
    reactor = clean - wind
    assert reactor.min() >= 6 * minimum - 1e-9 and reactor.max() <= 6 + 1e-9
    assert not np.any((diesel > 1e-9) & (reactor < 6 - 1e-9))


@pytest.mark.parametrize("options", [{}, dict(smr_min_frac=1.), dict(om_multipliers=NORTHERN_OM_MULTIPLIERS | dict(smr_fuel=2.5),
                                                                     capex_multipliers=NORTHERN_CAPEX_MULTIPLIERS)])
def test_kernel_matches_detailed_model_with_free_battery(options):
    problem = model(free_storage=True, **options)
    f, g = problem.evaluate(ROWS, return_values_of=["F", "G"])
    for i, row in enumerate(ROWS):
        detail = problem.build_extras_from_X(row)
        np.testing.assert_allclose(detail["F"], f[i], rtol=1e-10)
        np.testing.assert_allclose(detail["G"], g[i], rtol=1e-8, atol=1e-10)
    menu = HardwareMenu(problem, problem.site.stage1_dir, types_per_technology=2)
    wide = np.array([[r[0], 0, r[1], r[2], 0, r[3], 0, 0, 0, 0, r[4], r[5]] for r in ROWS])
    np.testing.assert_allclose(menu.evaluate(wide, return_values_of=["F"]), f, rtol=1e-12)


def test_free_battery_at_the_rule_size_reproduces_the_rule():
    rule, free = model(), model(free_storage=True)
    x = np.array([[4, .05, 1, 5]], float)
    size = rule.build_extras_from_X(x[0])["power_ratings_kw"]
    same = np.array([[*x[0], size["batt"] / 1000, size["batt_duration_h"]]])
    np.testing.assert_allclose(free.evaluate(same, return_values_of=["F"]), rule.evaluate(x, return_values_of=["F"]), rtol=1e-12)
    none = free.build_extras_from_X(np.array([4, .05, 1, 5, 0, 2], float))
    assert none["costs"]["capex"]["batt"] == none["costs"]["annual_om"]["batt"] == none["emissions_g_per_year"]["batt"] == 0


def test_joint_model_uses_the_same_reactor_and_battery_rules():
    site = load_site("cs3")
    problem = JointIdealMix(site, max_diesel_backup_frac=.03, screen_emissions=True, n_processes=1, free_storage=True)
    try:
        w = [55., 3500., 90.]
        rows = np.array([[5, .02, 0, 10, *w, 0, 4500, 60, .5, 6.3, 4.], [3, 0, 0, 15, *w, 0, 4500, 60, .5, 0, 2.]], float)
        f = problem.evaluate(rows, return_values_of=["F"])
        for i, row in enumerate(rows):
            detail = problem.build_extras_from_X(row)
            np.testing.assert_allclose(detail["F"], f[i], rtol=1e-9)
            assert detail["power_ratings_kw"]["batt_energy_mwh"] == pytest.approx(row[11] * row[12])
        rigid = JointIdealMix(site, max_diesel_backup_frac=.03, n_processes=1, free_storage=True, smr_min_frac=1.)
        assert detail["hourly"]["curtailed_kwh"] < rigid.build_extras_from_X(rows[1])["hourly"]["curtailed_kwh"]
        rigid.close()
    finally:
        problem.close()


def test_saved_front_keeps_its_battery_sizes(tmp_path):
    site = load_site("cs3")
    run_nsga2(site, out_dir=tmp_path, pop_size=60, n_gen=40, n_processes=2, verbose=False, max_diesel_backup_frac=.03)
    front, battery = pd.read_csv(tmp_path / "pareto_front.csv"), pd.read_csv(tmp_path / "battery_sizes.csv")
    assert battery.batt_MW.between(0, 40).all() and battery.batt_h.between(2, 24).all() and battery.batt_h.nunique() > 5
    np.testing.assert_allclose(battery.batt_MW * 10, (battery.batt_MW * 10).round(), atol=1e-6)
    for i in (0, len(front) - 1):
        saved = model_for_saved_row(model(), site.stage1_dir, tmp_path, i)
        np.testing.assert_allclose(saved.build_extras_from_X(front.iloc[i, :4].to_numpy(float))["F"], front.iloc[i, 4:7].to_numpy(float), rtol=1e-8)


def test_smr_cost_cases_keep_their_published_values():
    def smr(key):
        return model(capex_multipliers=SENSITIVITY_SCENARIOS[key].capex_multipliers).build_extras_from_X(
            np.array([0, 0, 0, 20.]))["costs"]["capex"]["smr"] / 20000
    usd = nuclear.CPI_2018_2024 / nuclear.CAD_PER_USD_2018
    assert smr("capex_smr_roadmap_median") == pytest.approx(13565 * usd)
    assert smr("northern_costs_all") == pytest.approx(13565 * usd)
    assert smr("capex_smr_darlington") == pytest.approx(18738)
    assert smr("capex_smr_UAMPS") == pytest.approx(20130)
    x = np.array([0, 0, 0, 20.])
    fuel = [model(om_multipliers=SENSITIVITY_SCENARIOS[k].om_multipliers).build_extras_from_X(x)["costs"]["annual_om"]["smr"]
            for k in ("smr_fuel_butcher_low", "smr_fuel_butcher_high")]
    assert (fuel[1] - fuel[0]) / (20 * 8760 * .9) == pytest.approx(12 * usd)
