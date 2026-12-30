"""Stage 1 size classes and Stage 2 portfolios with up to two turbine and two plant types."""
import dataclasses
import json
import shutil

import numpy as np
import pandas as pd
import pytest

from mine_energy.config import load_site
from mine_energy.models import geothermal as geo_mod
from mine_energy.optimization import stage1_geothermal, stage1_wind
from mine_energy.optimization.stage2 import (
    HardwareMenu, IdealMix, Stage1Bundle, model_for_saved_row, run_nsga2,
)
from mine_energy.optimization.stage2_bundle import IntegerColumnsRepair


@pytest.fixture(scope="module")
def stage1_dir(tmp_path_factory):
    """Class turbines from the real search and three scaled copies of the archived plant."""
    site = load_site("cs3")
    out = tmp_path_factory.mktemp("classes") / "stage1"
    shutil.copytree(site.stage1_dir, out)
    stage1_wind.optimize_site_turbine(dataclasses.replace(site, stage1_dir_override=out), threads=2, seed=1,
                                      use_empirical_hourly=True)
    path = out / "test_geo_ideal.json"
    plant = json.loads(path.read_text())
    plant.pop("alternatives", None)
    others = []
    for size, cost in ((.6, .7), (.3, .5)):
        other = dict(plant, annual_generation=plant["annual_generation"] * size, capex=plant["capex"] * cost,
                     operations_maintenance=plant["operations_maintenance"] * cost)
        # A flatter output curve makes each size a distinct hourly profile.
        kw = np.array([m["net_kW"] for m in plant["monthly_profile"]])
        flat = size * (kw + kw.mean()) / 2
        other["monthly_profile"] = [dict(m, net_kW=float(v), monthly_kwh=m["monthly_kwh"] * float(v) / m["net_kW"])
                                    for m, v in zip(plant["monthly_profile"], flat)]
        others.append(other)
    path.write_text(json.dumps(dict(plant, alternatives=others)))
    return out


def menu(stage1_dir, k, **options):
    site = load_site("cs3")
    base = IdealMix(site, Stage1Bundle.from_dir(stage1_dir), stage1_dir=stage1_dir, screen_emissions=True,
                    max_diesel_backup_frac=.03, capex_multipliers=dict(wind=1.2, geo=.9))
    return HardwareMenu(base, stage1_dir, types_per_technology=k, **options)


def test_turbine_classes_keep_the_global_optimum_and_trade_cost_for_capacity_factor(stage1_dir):
    best = json.loads((stage1_dir / "optimized_turbine.json").read_text())
    designs = [best, *best["alternatives"]]
    lcoe = [d["Levelized Cost of Energy (USD/kWh)"] for d in designs]
    assert lcoe == sorted(lcoe)
    for name, (lo, hi) in stage1_wind.RATED_POWER_CLASSES_KW.items():
        group = sorted((d for d in designs if d["Rated Power Class"] == name), key=lambda d: d["Capacity Factor Level"])
        assert group
        assert all(lo - 1e-6 <= d["Best Rated Power (kW)"] <= hi + 1e-6 for d in group)
        cf = [d["Capacity Factor"] for d in group]
        assert cf == sorted(cf)
        assert np.all(np.diff([d["Levelized Cost of Energy (USD/kWh)"] for d in group]) > 0)
    for i, a in enumerate(designs):
        assert not any(stage1_wind._same_turbine(a, b) for b in designs[:i])


def test_net_capacity_class_limits_bind_on_peak_monthly_output():
    site = load_site("cs2")
    plant = geo_mod.GeothermalPlantModel.from_site(site.geothermal, site.temp_data_dir / "monthly_mean_temp.csv")
    x = np.array([[.5, 4800., 140.]])
    _, monthly, _ = plant.annual_power_by_month("Butane", 4800., 140., p3_frac=.5)
    peak = max(m["net_kW"] for m in monthly) / 1000
    free = stage1_geothermal._GeoOptProblem(plant, "Butane").evaluate(x, return_values_of=["F", "G"])
    f, g = stage1_geothermal._GeoOptProblem(plant, "Butane", net_capacity_class_mw=(3., 6.)).evaluate(
        x, return_values_of=["F", "G"])
    assert f == pytest.approx(free[0])
    np.testing.assert_allclose(g[0], [*free[1][0], 3. - peak, peak - 6.])


def test_repair_gives_each_portfolio_one_encoding_within_the_total_limits(stage1_dir):
    problem = menu(stage1_dir, 2)
    repair = IntegerColumnsRepair(int_cols=(0, 1, 3, 4, 6, 7, 8, 9), step_cols={5: 5.}, types_per_technology=2)
    rows = np.array([[60, 70, 0, 10, 9, 7, 1, 2, 0, 1],      # above both total limits
                     [2, 3, 0, 1, 2, 0, 4, 4, 1, 1],         # same design twice
                     [0, 5, 0, 0, 2, 0, 1, 3, 0, 2],         # empty first slot
                     [2, 3, 0, 1, 2, 0, 3, 1, 2, 0]], float)  # reversed order
    out = repair._do(problem, rows)
    np.testing.assert_array_equal(out[0, [0, 1, 3, 4]], [60, 40, 10, 5])
    np.testing.assert_array_equal(out[1, [0, 1, 3, 4]], [5, 0, 3, 0])
    np.testing.assert_array_equal(out[2, [0, 1, 6, 3, 4, 8]], [5, 0, 3, 2, 0, 2])
    np.testing.assert_array_equal(out[3, [0, 1, 6, 7, 3, 4, 8, 9]], [3, 2, 1, 3, 2, 1, 0, 2])
    np.testing.assert_array_equal(repair._do(problem, out), out)


def test_two_type_kernel_matches_one_type_search_and_detailed_model(stage1_dir):
    one, two = menu(stage1_dir, 1), menu(stage1_dir, 2)
    single = np.array([[4, .05, 1, 5, 2, 1], [0, .02, 2, 0, 0, 2], [7, 0, 0, 10, 5, 0]], float)
    split = np.array([[4, 0, .05, 1, 0, 5, 2, 0, 1, 0], [0, 0, .02, 1, 1, 0, 0, 0, 2, 2], [3, 4, 0, 0, 0, 10, 5, 5, 0, 0]], float)
    for key in ("F", "G"):
        np.testing.assert_allclose(two.evaluate(split, return_values_of=[key]), one.evaluate(single, return_values_of=[key]), rtol=1e-12)
    mixed = np.array([[3, 2, .04, 1, 2, 5, 0, 6, 0, 2], [1, 6, 0, 1, 1, 0, 3, 4, 1, 2]], float)
    f, g = two.evaluate(mixed, return_values_of=["F", "G"])
    for i, row in enumerate(mixed):
        detail = two.build_extras_from_X(row)
        np.testing.assert_allclose(detail["F"], f[i], rtol=1e-12)
        np.testing.assert_allclose(detail["G"], g[i], rtol=1e-9, atol=1e-12)
        assert detail["X"][0] == row[0] + row[1] and detail["X"][2] == row[3] + row[4]


def test_saved_mixed_front_rebuilds_from_total_counts(stage1_dir, tmp_path):
    site = load_site("cs3")
    run_nsga2(site, stage1_dir=stage1_dir, out_dir=tmp_path, pop_size=60, n_gen=60, n_processes=2, verbose=False,
              max_diesel_backup_frac=.03)
    front, types = pd.read_csv(tmp_path / "pareto_front.csv"), pd.read_csv(tmp_path / "hardware_designs.csv")
    assert (types[["n_wind_1", "n_wind_2"]].sum(axis=1) == front.n_turbines).all()
    assert (types[["n_geo_1", "n_geo_2"]].sum(axis=1) == front.n_geoplants).all()
    mixed = types.index[(types.n_wind_2 > 0) | (types.n_geo_2 > 0)]
    assert len(mixed)
    base = IdealMix(site, Stage1Bundle.from_dir(stage1_dir), stage1_dir=stage1_dir, screen_emissions=True, max_diesel_backup_frac=.03)
    for i in (mixed[0], mixed[-1]):
        model = model_for_saved_row(base, stage1_dir, tmp_path, i)
        detail = model.build_extras_from_X(front.iloc[i, :4].to_numpy(float))
        np.testing.assert_allclose(detail["F"], front.iloc[i, 4:7].to_numpy(float), rtol=1e-8)


def test_resampled_wind_reaches_every_turbine_option(stage1_dir):
    calm = {m: np.zeros(31 * 24) for m in range(1, 13)}
    problem = menu(stage1_dir, 2, wind_speeds_override=calm)
    hourly = problem._wind_table[-1]
    assert hourly.shape[0] == len(problem.wind) > 3
    # The first row comes from the base model, which run_nsga2 builds with the same weather.
    assert np.all(hourly[1:] == 0)
