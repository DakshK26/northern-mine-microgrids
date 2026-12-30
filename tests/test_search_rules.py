"""Boundary cases for cyclic storage, diesel screens and the three-site fluid decision."""
import json

import numpy as np
import pandas as pd
import pytest

from mine_energy.config import SITE_IDS, load_site
from mine_energy.models.dispatch import simulate_hourly_dispatch
from mine_energy.optimization.stage2 import IdealMix, Stage1Bundle
from scripts.run_experiments import decide


@pytest.mark.parametrize("net,expected_soc", [(-0.01, 0.0), (0.01, 100.0)])
def test_cyclic_dispatch_with_slow_annual_drift(net, expected_soc):
    # Neither starting at 50% nor three warm-up years reaches the fixed point.
    load = np.full(24, 2.)
    wind = load + net
    zero = np.zeros_like(load)
    trace = np.empty((len(load), 8))
    result = simulate_hourly_dispatch(1, 0., 0, 0., wind, zero, zero, load, 100., 5., .9, trace)
    assert trace[0, 2] == pytest.approx(expected_soc)
    assert trace[-1, 7] == pytest.approx(trace[0, 2])
    np.testing.assert_allclose(trace[:, 1] + trace[:, 4] + trace[:, 5],
                               trace[:, 0] + trace[:, 3] + trace[:, 6])
    assert trace[:, 5].sum() == pytest.approx(result[0])


def test_cost_premium_only_relaxes_cost():
    cfg = load_site("cs2")
    bundle = Stage1Bundle.from_dir(cfg.stage1_dir)
    # Oversizing can send both physical objectives over their diesel references.
    x = np.array([[50, 600., 10, 40.]])
    for multiple in (1., 1.1, 1.25):
        problem = IdealMix(cfg, bundle, diesel_cost_multiple=multiple, screen_emissions=True)
        f, g = problem.evaluate(x, return_values_of=["F", "G"])
        assert g[0, 0] == pytest.approx(f[0, 0] - multiple * problem.diesel_lcoe)
        assert g[0, -1] == pytest.approx(f[0, 1] - problem.diesel_intensity)
        assert g[0, -1] > 0
        np.testing.assert_allclose(g[0], problem.build_extras_from_X(x[0])["G"])


@pytest.mark.parametrize("unit,system,feasible,passes",
                         [(1.05, 1.05, True, True), (1.051, 1., True, False),
                          (1., 1.051, True, False), (1., 1., False, False)])
def test_fluid_decision_requires_both_thresholds_at_active_sites(tmp_path, unit, system, feasible, passes):
    for i, site in enumerate(SITE_IDS):
        path = tmp_path / "fluids" / site
        path.mkdir(parents=True)
        frame = pd.DataFrame(dict(policy=["all", "restricted"], geo_count=[int(i > 0), int(i > 0)],
                                  geo_unit_aep_kwh=[100., 100. if feasible else 0.],
                                  geo_unit_lcoe=[1., 2. if i == 0 else unit],
                                  system_lcoe=[1., system]))
        frame.to_csv(path / "comparison.csv", index=False)
    decide(tmp_path)
    report = json.loads((tmp_path / "fluid_policy.json").read_text())
    assert report["sites"][0]["passes"]
    assert report["exclude_high_gwp"] is passes
