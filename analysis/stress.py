"""Selected systems against diesel-only supply when the installed equipment cannot be changed.

Usage: python analysis/stress.py <run archive> [results folder]
Run records.py first. Writes three tables. No search is repeated, so nothing here is screened against diesel.
stress_draws.csv     the 500 joint draws of the uncertainty analysis. The diesel-only reference uses the same draw.
stress_resource.csv  LCOE in the wind loss, icing, snow and reservoir temperature cases
stress_breakeven.csv how far one input must move before the system costs as much as diesel
Resampled wind keeps the reference hub-height adjustment. In the sizing runs it was refitted in every draw.
"""
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import brentq

from compare import CODES, OBJ, RESULTS, slots
from mine_energy.analysis.monte_carlo import sample_lhs_priors
from mine_energy.analysis.sensitivity import SENSITIVITY_SCENARIOS, _resolve_geo_temp_shift, build_wind_bootstrap_pool, select_wind_bootstrap_quantile
from mine_energy.config import load_site
from mine_energy.models.dispatch import HourlyUnitProfiles, build_site_hourly_wind_kw
from records import colder_plants
from systems import REFERENCE, SIZES, load, repriced

TECHS = {"wind": "wind", "solar": "solar", "geo": "geo", "battery": "batt", "smr": "smr"}


def site_tables(root, out, sid):
    code, cfg, shown = CODES[sid], load_site(sid), pd.read_csv(out / "presented.csv")
    pick = shown[shown.site == code].iloc[0]
    front = pd.read_csv(out / f"{code}_two_stage.csv")
    regime, method, seed = pick.source.split("/")
    r = front[(front.regime == regime) & (front.method == method) & (front.seed == int(seed)) & (front.row == pick.row)].iloc[0]
    m, x, s1 = load(root, sid, r), r[SIZES].to_numpy(float), root / "benchmark" / sid / regime / method / seed / "stage1"
    p, unit = m.hourly_profiles, json.loads((s1 / "optimized_turbine.json").read_text())
    designs = [unit, *unit.get("alternatives", [])]
    turbines = [(designs[int(r[f"wind_index_{k}"])], r[f"n_wind_{k}"]) for k in slots(r.index, "wind") if r[f"n_wind_{k}"] > 0]

    def wind(speeds=None):
        if not turbines:
            return p.wind_kw_per_turbine
        return sum(n * build_site_hourly_wind_kw(cfg, s1, design=d, wind_speeds_override=speeds) for d, n in turbines) / x[0]

    def geo(shift):
        return colder_plants(cfg, r, shift) / x[2] if x[2] else p.geo_kw_per_plant

    def result(s, w=None, g=None, pv=1.):
        profiles = HourlyUnitProfiles(*map(np.ascontiguousarray, (p.wind_kw_per_turbine if w is None else w, p.pv_kw_per_m2 * pv, p.geo_kw_per_plant if g is None else g)))
        model = repriced(m, s, hourly_profiles=profiles)
        e, e0 = model.build_extras_from_X(x), 100 * (1 - model.social_weights["diesel"])
        cost, emissions, disagreement = e["F"]
        return dict(zip(OBJ, e["F"])) | dict(
            diesel_pct=e["hourly"]["diesel_backup_pct"], diesel_lcoe=model.diesel_lcoe, lcoe_cut_pct=100 * (1 - cost / model.diesel_lcoe),
            emissions_cut_pct=100 * (1 - emissions / model.diesel_intensity), social_cut_pp=e0 - disagreement)

    np.testing.assert_allclose([result(REFERENCE, wind(), geo(0.))[k] for k in OBJ], pick[OBJ].to_numpy(float), rtol=1e-6)
    pool = build_wind_bootstrap_pool(cfg, block_hours=168, n_boot=1000, seed=42, ref_stage1_dir=s1) if turbines else None
    draws = []
    for d in sample_lhs_priors(500, 42):
        s = replace(REFERENCE, discount_rate=d["discount_rate"], diesel_price_usd_per_l=d["diesel_price"],
                    capex_multipliers={k: d[f"{v}_capex_mult"] for k, v in TECHS.items()},
                    social_weights={k: d[f"acc_{k}"] for k in ("wind", "solar", "geo", "nuclear", "diesel")})
        speeds = select_wind_bootstrap_quantile(pool, d["wind_boot_q"]) if turbines else None
        draws.append(dict(site=code, **d) | result(s, wind(speeds), geo(d["geo_temp_shift_c"])))

    resource = []
    for key, s in SENSITIVITY_SCENARIOS.items():
        shift = 0. if s.geo_egs_mode or not x[2] else _resolve_geo_temp_shift(cfg, s)
        if shift or s.wind_loss_fraction or s.solar_snow_loss_frac:
            resource.append(dict(site=code, scenario=key, shift_C=shift) | result(
                REFERENCE, p.wind_kw_per_turbine * (1 - s.wind_loss_fraction), geo(shift), 1 - s.solar_snow_loss_frac))

    def margin(**changes):
        return result(replace(REFERENCE, **changes))["lcoe_cut_pct"]
    tests = dict(all_capital_costs=(lambda v: margin(capex_multipliers=dict.fromkeys(TECHS, v)), 1, 20),
                 diesel_price_usd_per_l=(lambda v: margin(diesel_price_usd_per_l=v), .01, 1.13),
                 discount_rate=(lambda v: margin(discount_rate=v), .0718, .9))
    tests |= {f"{t}_capital_cost": (lambda v, t=t: margin(capex_multipliers={t: v}), 1, 20)
              for t, used in (("wind", x[0]), ("solar", x[1] > .001), ("geo", x[2]), ("smr", x[3])) if used}
    breakeven = [dict(site=code, input=k, value=brentq(f, lo, hi, xtol=1e-4) if f(lo) * f(hi) < 0 else np.nan) for k, (f, lo, hi) in tests.items()]
    return draws, resource, breakeven


def main(root, out=RESULTS):
    os.environ["MINE_FLUID_POLICY"] = str(root / "fluid_policy.json")
    with ProcessPoolExecutor(3) as pool:
        parts = list(pool.map(site_tables, [root] * 3, [out] * 3, CODES))
    for name, rows in zip(("draws", "resource", "breakeven"), zip(*parts)):
        pd.DataFrame([r for part in rows for r in part]).to_csv(out / f"stress_{name}.csv", index=False)


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
