"""Rebuild a saved system and replay it with other prices or hourly profiles. Imported by the other scripts."""
from dataclasses import replace

import numpy as np

from compare import DEMAND
from mine_energy.analysis.sensitivity import SensitivityScenario
from mine_energy.config import load_site
from mine_energy.economics import DEFAULT_DISCOUNT_RATE
from mine_energy.models import dispatch, lithium, nuclear
from mine_energy.optimization.stage2 import IdealMix, Stage1Bundle, model_for_saved_row

SIZES = ["n_turbines", "pv_km2", "n_geoplants", "smr_MW"]
REFERENCE = SensitivityScenario("reference", "", "", "")


def load(root, sid, r):
    run = root / "benchmark" / sid / r.regime / r.method / str(r.seed)
    s1 = run / "stage1"
    base = IdealMix(load_site(sid), Stage1Bundle.from_dir(s1), stage1_dir=s1, screen_emissions=True, max_diesel_backup_frac=.03)
    return model_for_saved_row(base, s1, run / "cur_sim", int(r.row))


def repriced(model, s, **changes):
    """The same equipment under a scenario's prices, polling values and reactor limits."""
    price = s.diesel_price_usd_per_l or model.site.demand.diesel_price_usd_per_litre
    site = replace(model.site, demand=replace(model.site.demand, diesel_price_usd_per_litre=price))
    options = dict(hourly_profiles=model.hourly_profiles, storage=model.storage, discount_rate=s.discount_rate or DEFAULT_DISCOUNT_RATE,
                   capex_multipliers=s.capex_multipliers, om_multipliers=s.om_multipliers, smr_min_frac=s.smr_min_frac,
                   social_weights=s.social_weights, max_diesel_backup_frac=.03, screen_emissions=True)
    return IdealMix(site, model.bundle, **options | changes)


def reprices(s):
    return bool(s.discount_rate or s.diesel_price_usd_per_l or s.capex_multipliers or s.om_multipliers or s.social_weights
                or s.smr_min_frac != nuclear.MIN_OUTPUT_FRACTION)


def replay(model, x, battery, wind_scale=1.0, wind_kw=None, pv_scale=1.0, geo_kw=None, pv_kw_per_m2=None):
    p = model.hourly_profiles
    out = dispatch.simulate_hourly_dispatch(
        1, x[1] * 1e6, 1, x[3] * 1000 * nuclear.OPERATIONAL_FRACTION,
        (p.wind_kw_per_turbine * x[0] if wind_kw is None else wind_kw) * wind_scale,
        (p.pv_kw_per_m2 if pv_kw_per_m2 is None else pv_kw_per_m2) * pv_scale,
        p.geo_kw_per_plant * x[2] if geo_kw is None else geo_kw,
        model.load_kw_hr, battery["batt_energy_mwh"] * 1e3 * lithium.BatteryModel.secondary_dod, battery["batt"],
        lithium.BatteryModel.charge_discharge_efficiency, None, model.smr_min_frac)
    np.testing.assert_allclose(out[0] + sum(out[6:]), DEMAND, atol=.01, rtol=0)
    return dict(diesel_pct=100 * out[0] / DEMAND, peak_diesel_mw=out[1] / 1e3, curtailed_gwh=out[2] / 1e6)
