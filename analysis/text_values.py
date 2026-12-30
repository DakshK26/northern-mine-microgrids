"""Values quoted in Sections 5.2-5.4 and Supplementary Sections S4.2 and S5.1 that no table lists.

Usage: python analysis/text_values.py <run archive> [results folder]
Run compare.py and records.py first. Writes text_values.csv with the section, site, quantity and value.
"""
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from compare import CODES, DEMAND, ENERGY, NAMES, OBJ, RESULTS, read
from mine_energy.config import SITE_IDS, load_site
from mine_energy.models import geothermal_constants, lithium, nuclear
from mine_energy.models.dispatch import simulate_hourly_dispatch
from mine_energy.optimization.stage2 import IdealMix, Stage1Bundle, model_for_saved_row
from records import TRACE, WEIGHTS, closeness, first_ranked
from systems import SIZES
from timing import match_wind_energy, reconstruct


def scenario_system(root, code, case, weights=WEIGHTS):
    """First-ranked system of one single-search run, rebuilt with its own Stage 1 designs and replayed."""
    run = root / "oat" / case / code
    meta = json.loads((run / "summary.json").read_text())
    f = pd.read_csv(run / "pareto_front.csv")
    f[NAMES] = 100 * f[ENERGY].to_numpy() / DEMAND
    i = int(np.argmax(closeness(f, weights)))
    site = load_site(dict(zip(CODES.values(), SITE_IDS))[code])
    base = IdealMix(site, Stage1Bundle.from_dir(run / "stage1"), stage1_dir=run / "stage1",
                    screen_emissions=True, max_diesel_backup_frac=meta["max_diesel_backup_frac"])
    model, x = model_for_saved_row(base, run / "stage1", run, i), f.loc[i, SIZES].to_numpy(float)
    trace = np.empty((8760, 8))
    e = model.build_extras_from_X(x, trace=trace)
    np.testing.assert_allclose(e["F"], f.loc[i, OBJ].to_numpy(float), rtol=1e-6)
    return dict(row=f.loc[i], x=x, extras=e, profiles=model.hourly_profiles, hours=pd.DataFrame(trace, columns=TRACE))


def component_design(root):
    """Section 5.2: reference and locally optimized equipment, one search each."""
    for code in CODES.values():
        for label, case in (("reference", "ablation_both_generic"), ("optimized", "baseline")):
            s = scenario_system(root, code, case)
            geo, wind, costs = s["profiles"].geo_kw_per_plant * s["x"][2], s["profiles"].wind_kw_per_turbine * s["x"][0], s["extras"]["costs"]
            yield "5.2", code, f"{label}: initial investment (million USD)", costs["capex0"]["total"] / 1e6
            yield "S5.1", code, f"{label}: capital including discounted replacements (million USD)", costs["capex"]["total"] / 1e6
            yield "S5.1", code, f"{label}: annual operating cost (million USD)", costs["annual_om"]["total"] / 1e6
            if s["x"][2]:
                yield "5.2", code, f"{label}: geothermal output before curtailment (GWh)", geo.sum() / 1e6
                yield "5.2", code, f"{label}: geothermal initial investment (million USD)", costs["capex0"]["geo"] / 1e6
                yield "5.2", code, f"{label}: sum of peak net plant output (MW)", geo.max() / 1e3 / geothermal_constants.OPERATIONAL_FRACTION
            if s["x"][0]:
                calm = wind == 0
                yield "5.2", code, f"{label}: hours without wind output", int(calm.sum())
                if s["x"][2]:
                    load = s["hours"].load_kw.to_numpy()
                    yield "5.2", code, f"{label}: geothermal share of demand in hours without wind (%)", 100 * np.minimum(geo, load)[calm].sum() / load[calm].sum()


def retained_designs(root):
    """Section 5.3: least-cost design against two different plants at Mayo, medians over five 900 s searches."""
    for method in ("single_design", "one_type", "two_stage"):
        rows = []
        for seed in range(1, 6):
            r = first_ranked(read(root / "benchmark" / "cs2_mayo" / "clock" / method / str(seed)), WEIGHTS)
            model, x, _ = reconstruct(root, "cs2_mayo", r)
            assert x[0] == x[1] == x[3] == 0  # geothermal plants only
            surplus = model.hourly_profiles.geo_kw_per_plant * x[2] - model.load_kw_hr
            rows.append((surplus.sum() / 1e6, surplus.min(), model.hourly_profiles.geo_kw_per_plant.max() * x[2] / 1e3 / geothermal_constants.OPERATIONAL_FRACTION))
        for name, value in zip(("curtailment (GWh)", "smallest hourly surplus (kW)", "sum of peak net plant output (MW)"), np.median(rows, axis=0)):
            yield "5.3", "CS2", f"{method}: {name}", value


def lowest_disagreement(root):
    """Below Table S4.3: systems with the least disagreement at Fort Smith, medians over five 900 s searches."""
    for method in ("single_design", "two_stage"):
        rows = []
        for seed in range(1, 6):
            f = pd.read_csv(root / "benchmark" / "cs3_fort_smith" / "clock" / method / str(seed) / "cur_sim/pareto_front.csv")
            r = f.loc[f[OBJ[2]].idxmin()]
            rows.append((100 * r[OBJ[0]], r[OBJ[1]], 100 * r.kWh_diesel / DEMAND))
        for name, value in zip(("LCOE (US cents/kWh)", "emissions (g CO2e/kWh)", "diesel share of demand (%)"), np.median(rows, axis=0)):
            yield "S4.2", "CS3", f"{method}: {name} at the lowest disagreement", value


def wind_exchange(root):
    """Section 5.4: energy displaced when lowest-LCOE systems adopt the wind profile of the proposed framework."""
    names = ("diesel", "wind", "pv", "geo", "nuclear")
    for sid in ("cs1_ellesmere", "cs3_fort_smith"):
        rows = []
        for seed in range(1, 6):
            fronts = [read(root / "benchmark" / sid / "clock" / m / str(seed)) for m in ("single_design", "two_stage")]
            r = first_ranked(fronts[0], WEIGHTS)
            model, x, battery = reconstruct(root, sid, r)
            donor, dx, _ = reconstruct(root, sid, first_ranked(fronts[1], WEIGHTS))
            p, own = model.hourly_profiles, model.hourly_profiles.wind_kw_per_turbine * x[0]
            swapped, _ = match_wind_energy(donor.hourly_profiles.wind_kw_per_turbine * dx[0], own.sum(), r.n_wind_1 * r.wind_Pr_kW_1)
            out = []
            for wind in (own, swapped):
                trace = np.empty((8760, 8))
                a = simulate_hourly_dispatch(1, x[1] * 1e6, x[2], x[3] * 1000 * nuclear.OPERATIONAL_FRACTION, wind, p.pv_kw_per_m2, p.geo_kw_per_plant,
                                             model.load_kw_hr, battery["batt_energy_mwh"] * 1e3 * lithium.BatteryModel.secondary_dod, battery["batt"],
                                             lithium.BatteryModel.charge_discharge_efficiency, trace, model.smr_min_frac)
                charge, discharge = trace[:, 3].sum(), trace[:, 4].sum()
                out.append([a[0], *a[6:], a[2], charge - discharge])
            rows.append(np.subtract(*out[::-1]) / 1e6)
        for name, value in zip((*names, "curtailment", "storage losses"), np.median(rows, axis=0)):
            yield "5.4", CODES[sid], f"change in {name} after the exchange (GWh)", value


def longest(mask):
    best = run = 0
    for v in mask:
        run = run + 1 if v else 0
        best = max(best, run)
    return best


def hourly_supply(out):
    """Section 5.4: the selected systems, and the 168 hours with the most diesel at the three sites (Fig. 4)."""
    hours = {code: pd.read_csv(out / "systems" / code / "hourly.csv") for code in CODES.values()}
    diesel = pd.Series(sum(h.diesel_kw.to_numpy() for h in hours.values()))
    start = int(diesel.rolling(168).sum().shift(-167).idxmax())
    winter = np.r_[0:59 * 24, 334 * 24:8760]
    for code, h in hours.items():
        short, week = (h.load_kw - h.clean_kw).clip(lower=0), h.iloc[start:start + 168]
        yield "5.4", code, "hours with non-diesel generation below demand", int((short > 1e-7).sum())
        yield "5.4", code, "of these, hours covered by the battery alone", int(((short > 1e-7) & (h.diesel_kw <= 1e-7)).sum())
        yield "5.4", code, "annual shortfall before storage (GWh)", short.sum() / 1e6
        if h.diesel_kw.sum():
            yield "5.4", code, "diesel generation in December-February (%)", 100 * h.diesel_kw[winter].sum() / h.diesel_kw.sum()
            yield "5.4", code, "Fig. 4 week: hour of the year before the start", start
            yield "5.4", code, "Fig. 4 week: consecutive hours of shortfall from the start", int(np.argmax(np.r_[(week.clean_kw >= week.load_kw), True]))
            yield "5.4", code, "Fig. 4 week: longest diesel operation (h)", longest(week.diesel_kw > 1e-7)
            yield "5.4", code, "Fig. 4 week: hours of battery charging", int((week.charge_kw > 1e-7).sum())
            yield "5.4", code, "Fig. 4 week: battery discharge (MWh)", week.discharge_kw.sum() / 1e3


def main(root, out=RESULTS):
    os.environ["MINE_FLUID_POLICY"] = str(root / "fluid_policy.json")
    rows = [*component_design(root), *retained_designs(root), *lowest_disagreement(root), *wind_exchange(root), *hourly_supply(out)]
    table = pd.DataFrame(rows, columns=["section", "site", "quantity", "value"])
    table.to_csv(out / "text_values.csv", index=False)
    print(table.round(3).to_string(index=False))


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
