"""The optional diesel budget must refer to annual delivered energy in every search."""
import numpy as np
import pytest

from mine_energy.config import load_site
from mine_energy.optimization.joint_stage2 import JointIdealMix
from mine_energy.analysis.monte_carlo import run_site_monte_carlo


def test_joint_diesel_constraint_matches_dispatch():
    cfg = load_site("cs1")
    problem = JointIdealMix(cfg, max_diesel_backup_frac=.03, screen_emissions=True, n_processes=1)
    try:
        x = np.array([[0, 0., 0, mw, 50., 2500., 100., 0., 4000., 90., .5] for mw in (5., 20.)])
        _, g = problem.evaluate(x, return_values_of=["F", "G"])
        assert g.shape == (2, 9)
        assert g[0, 7] > 0
        assert g[1, 7] == pytest.approx(-.03)
        for row, constraints in zip(x, g):
            detail = problem.build_extras_from_X(row)
            assert constraints[7] == pytest.approx(detail["annual_kwh"]["diesel"] / problem.annual_demand - .03)
            np.testing.assert_allclose(constraints, detail["G"], atol=1e-7)
    finally:
        problem.close()


def test_mc_policy_protects_checkpoints(tmp_path):
    run_site_monte_carlo("cs1", out_dir=tmp_path, end_idx=0, max_diesel_backup_frac=.03)
    with pytest.raises(ValueError, match="design differs"):
        run_site_monte_carlo("cs1", out_dir=tmp_path, end_idx=0)
