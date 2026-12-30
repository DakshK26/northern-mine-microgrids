"""The unrestricted representation retains the existing fleet and physical limits."""
import json
import shutil

import numpy as np
import pytest

from mine_energy.config import load_site
from mine_energy.models.lithium import POWER_STEP_MW
from mine_energy.optimization.stage2 import HardwareMenu, IdealMix, Stage1Bundle
from mine_energy.optimization.stage2_bundle import IntegerColumnsRepair


@pytest.mark.parametrize("storage", [False, True])
def test_direct_counts_and_total_limits(tmp_path, storage):
    site = load_site("cs3")
    directory = tmp_path / "stage1"
    shutil.copytree(site.stage1_dir, directory)
    # Repeating the same unit data in separate slots gives a known total profile.
    for name, copies in (("optimized_turbine", 4), ("test_geo_ideal", 3)):
        path = directory / f"{name}.json"
        unit = json.loads(path.read_text())
        path.write_text(json.dumps(dict(unit, alternatives=[unit] * (copies-1))))
    base = IdealMix(site, Stage1Bundle.from_dir(directory), stage1_dir=directory, free_storage=storage)
    p = HardwareMenu(base, directory, types_per_technology=None)
    assert p.n_var == 9 + 2*storage
    tail = [14 * POWER_STEP_MW, 4.] if storage else []
    x = np.array([[1, 2, 1, 3, .05, 1, 1, 1, 5, *tail],
                  [100, 50, 40, 20, .02, 9, 9, 5, 10, *tail]], float)
    repair = IntegerColumnsRepair(int_cols=(0, 1, 2, 3, 5, 6, 7), types_per_technology=None,
                                  step_cols={8: 5.}, storage_col=9 if storage else None)
    y = repair._do(p, x)
    np.testing.assert_array_equal(y[0], x[0])
    np.testing.assert_array_equal(repair._do(p, y), y)
    assert y[1, :4].sum() == 100 and y[1, 5:8].sum() == 15
    f, g = p.evaluate(y, return_values_of=["F", "G"])
    for i, row in enumerate(y):
        e = p.build_extras_from_X(row)
        np.testing.assert_allclose(e["F"], f[i], rtol=1e-9)
        np.testing.assert_allclose(e["G"], g[i], rtol=1e-9, atol=1e-8)
        assert e["hardware"]["n_geo_3"] > 0 and e["hardware"]["n_wind_4"] > 0
    ref = base.build_extras_from_X(np.array([7, .05, 3, 5, *tail]))
    np.testing.assert_allclose(ref["F"], f[0], rtol=1e-9)
