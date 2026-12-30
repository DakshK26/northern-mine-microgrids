"""Integration and smoke tests across all three sites (CS1, CS2, CS3)."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

from burnup_figure import plot_burnup_figure
from mine_energy.config import SITE_IDS, load_site
from mine_energy.models import nuclear as nuclear_mod
from mine_energy.optimization.stage2 import IdealMix, Stage1Bundle, run_nsga2


@pytest.mark.parametrize("site_id", SITE_IDS)
def test_site_loads_and_evaluates_cleanly(site_id: str) -> None:
    """Every site loads its config, Stage 1 bundle, and evaluates feasible SMR-only point."""
    cfg = load_site(site_id)
    bundle = Stage1Bundle.from_dir(cfg.stage1_dir)
    prob = IdealMix(cfg, bundle)

    # Pure SMR at minimum feasible discrete 5 MWe module count (20 MW for 119.73 GWh/yr Victor profile)
    min_smr_mw = (
        math.ceil((prob.peak_demand_kw / (1000.0 * nuclear_mod.OPERATIONAL_FRACTION)) / nuclear_mod.SMR_MODULE_MW)
        * nuclear_mod.SMR_MODULE_MW
    )
    ex = prob.build_extras_from_X(np.array([0.0, 0.0, 0.0, min_smr_mw]))
    lcoe, intensity, social_dis = ex["F"]
    g_lcoe, g_clean, g_diesel_frac = ex["G"]
    assert g_lcoe <= 0.0
    assert g_clean <= 0.0
    assert g_diesel_frac <= 0.0
    assert 0.0 < lcoe < prob.diesel_lcoe
    assert 0.0 < intensity < prob.diesel_intensity
    assert 0.0 <= social_dis <= 100.0


def test_stage2_nsga2_smoke_run(tmp_path: Path) -> None:
    """Fast NSGA-II smoke test (pop=32, n_gen=25) verifies integer repair and CSV export."""
    cfg = load_site("cs1_ellesmere")
    out_dir = tmp_path / "sim"
    res = run_nsga2(cfg, pop_size=32, n_gen=25, seed=1, n_processes=1, out_dir=out_dir, verbose=False)

    assert res["n_nd"] >= 1
    assert (out_dir / "pareto_front.csv").is_file()
    assert (out_dir / "cost_inputs.csv").is_file()
    assert (out_dir / "best_so_far_history.csv").is_file()

    # Check integer decision columns (n_turbines, n_geoplants) and discrete 5 MWe SMR modules
    pf = np.loadtxt(out_dir / "pareto_front.csv", delimiter=",", skiprows=1)
    pf = np.atleast_2d(pf)
    assert pf.shape[1] == 12
    assert np.allclose(pf[:, 0], np.rint(pf[:, 0]))
    assert np.allclose(pf[:, 2], np.rint(pf[:, 2]))
    assert np.allclose(pf[:, 3], np.rint(pf[:, 3] / 5.0) * 5.0)


def test_burnup_figure_generator(tmp_path: Path) -> None:
    """The burnup figure is written as a PDF."""
    paths = plot_burnup_figure(tmp_path / "BurnupFig", formats=(".pdf",))
    assert len(paths) == 1 and paths[0].is_file() and paths[0].stat().st_size > 0
