"""Tests of the selected systems with the equipment fixed: load shape, unit outages, monthly balance and discount rate.

Usage: python analysis/discussion.py <run archive> [results folder]
Run records.py first. Also writes matched_cost.csv, the LCOE saving of the two-stage search at equal or lower
emissions and disagreement, and ranking_precision.csv, the selection with unrounded survey weights.
"""
import json
import os
from pathlib import Path
import sys

import numpy as np
import pandas as pd

from compare import CODES, DEMAND, NAMES, OBJ, RESULTS, read, slots
from records import WEIGHTS, first_ranked
from timing import reconstruct
from mine_energy.economics import HOURS_ARRAY, crf, discounted_payback_year, pv_cumulative_cost_curve
from mine_energy.models import dispatch, lithium, nuclear
from mine_energy.optimization.stage2_io import build_timed_events_from_extras


def matched_cost(root, sid, seed):
    """Post-process observed 900 s fronts without reranking or relaxing either ceiling."""
    frames = []
    for method in ("single_design", "two_stage"):
        folder = root / "benchmark" / sid / "clock" / method / str(seed)
        meta = json.loads((folder / "result.json").read_text())
        assert (meta["site"], meta["seed"], meta["budget_seconds"], meta["method"]) == (sid, seed, 900, method)
        frames.append(read(folder))
    restricted, expanded = frames
    cost, ghg, social = OBJ
    base = restricted.loc[restricted[cost].idxmin()]
    eligible = expanded[(expanded[ghg] <= base[ghg]) & (expanded[social] <= base[social])]
    result = dict(site=CODES[sid], seed=seed, candidates=len(expanded), eligible=len(eligible))
    for label, row in [("restricted", base), ("expanded", eligible.loc[eligible[cost].idxmin()] if len(eligible) else None)]:
        if row is not None:
            result.update({f"{label}_{key}": row[key] for key in ["row", *OBJ]})
    result["saving_pct"] = 100 * (1 - eligible[cost].min() / base[cost])
    return result


def loads(load):
    """Preserve daily energy in rotations and amplitude test. Flat profile preserves annual energy."""
    daily = load.reshape(-1, 24)
    for offset in range(24):
        yield f"shift_{offset:02d}", np.roll(daily, offset, axis=1).ravel()
    mean = daily.mean(axis=1, keepdims=True)
    yield "amplified", (mean + 1.5 * (daily - mean)).ravel()
    yield "flat", np.full_like(load, load.mean())


def discount_checks(model, x, code, out):
    """Revalue the same expenditure schedule and reconcile against the fixed-system LCOEs."""
    t = build_timed_events_from_extras(model.build_extras_from_X(x))
    checks = pd.read_csv(out / "presented_cost.csv")
    checks = checks[(checks.site == code) & checks.scenario.str.startswith("discount_")]
    assert len(checks) == 6
    for _, case in checks.iterrows():
        rate = float(case.scenario.removeprefix("discount_").replace("p", ".")) / 100
        costs = np.array([pv_cumulative_cost_curve(model.lifetime, t[f"{k}_capex0"], t[f"{k}_om"],
                          discount=rate, timed_events=t[f"timed_events_{k}"])[-1] for k in ("sol", "diesel")])
        np.testing.assert_allclose(costs * crf(rate, model.lifetime) / DEMAND, [case[OBJ[0]], case.diesel_lcoe], atol=1e-7)
        years = discounted_payback_year(t["sol_capex0"], t["diesel_capex0"], t["sol_om"], t["diesel_om"],
                                        r=rate, lifetime=model.lifetime, timed_events_new=t["timed_events_sol"],
                                        timed_events_baseline=t["timed_events_diesel"])
        yield dict(site=code, discount_rate=rate, payback_yr=years, savings_musd=(costs[1]-costs[0])/1e6)


def operation(root, sid, row, out):
    code = CODES[sid]
    model, x, batt = reconstruct(root, sid, row)
    p, load = model.hourly_profiles, model.load_kw_hr
    wind, solar, geo = p.wind_kw_per_turbine * x[0], p.pv_kw_per_m2 * (x[1] * 1e6), p.geo_kw_per_plant * x[2]
    smr = x[3] * 1000 * nuclear.OPERATIONAL_FRACTION
    storage = (batt["batt_energy_mwh"] * 1000 * lithium.BatteryModel.secondary_dod,
               batt["batt"], lithium.BatteryModel.charge_discharge_efficiency)

    def simulate(q, w=wind, pv=solar, g=geo, reactor=smr):
        trace = np.empty((len(q), 8))
        dispatch.simulate_hourly_dispatch(1, 1., 1, reactor, w, pv, g, q, *storage, trace, model.smr_min_frac)
        return trace

    trace = simulate(load)
    np.testing.assert_allclose(trace, pd.read_csv(out / "systems" / code / "hourly.csv").to_numpy(), atol=1e-5)
    cap = trace[:, 5].max()
    def metrics(t):
        q, clean, start, charge, discharge, diesel, spill, end = t.T
        np.testing.assert_allclose(q + charge + spill, clean + discharge + diesel, atol=1e-5, rtol=0)
        np.testing.assert_allclose(start, np.roll(end, 1), atol=1e-5, rtol=0)
        np.testing.assert_allclose(q.sum(), DEMAND, atol=1e-5, rtol=0)
        gap = np.maximum(0., diesel - cap)
        return dict(site=code, load_peak_mw=q.max()/1000, required_diesel_pct=100*diesel.sum()/DEMAND,
                    required_peak_mw=diesel.max()/1000, backup_mw=cap/1000, uncovered_mwh=gap.sum()/1000,
                    uncovered_hours=int((gap > 1e-6).sum()), discharge_gwh=discharge.sum()/1e6, spill_gwh=spill.sum()/1e6)

    demand = [dict(case=name, **metrics(simulate(q))) for name, q in loads(load)]
    # Monthly balance before storage. Separate battery output prevents double counting.
    direct = np.minimum(trace[:, 1], load)
    base = geo + smr * model.smr_min_frac
    fraction = np.minimum(1., np.maximum(load - base, 0.) / np.maximum(wind + solar, 1e-12))
    direct_geo = np.minimum(load, geo)
    assert not (smr and x[2])  # no selected system has both
    direct_smr = direct - direct_geo - (wind + solar) * fraction
    assert direct_smr.min() > -1e-6 and direct_smr.max() <= smr + 1e-6
    series = dict(demand=load, wind=wind*fraction, pv=solar*fraction, geo=direct_geo, smr=np.maximum(0., direct_smr),
                  battery=trace[:, 4], diesel=trace[:, 5], curtailed=trace[:, 6], charging=trace[:, 3])
    cuts = np.cumsum(HOURS_ARRAY.astype(int))[:-1]
    monthly = [dict(site=code, month=i+1) for i in range(12)]
    for name, values in series.items():
        for month, block in zip(monthly, np.split(values, cuts)):
            month[name+"_gwh"] = block.sum()/1e6

    # The controller sets reactor output before storage, independently of battery charge.
    # Stitch the affected day's pre-storage generation into the reference year, then
    # rerun cyclic storage dispatch. Use unrounded Table 7 capacity to measure shortage.
    if smr:
        loss = nuclear.SMR_MODULE_MW * 1000 * nuclear.OPERATIONAL_FRACTION
        failed = simulate(load, reactor=smr-loss)
        unit = "one_smr_module"
    else:
        source = root / "benchmark" / sid / row.regime / row.method / str(row.seed) / "stage1"
        g = json.loads((source / "test_geo_ideal.json").read_text())
        designs = [g, *g["alternatives"]]
        plants = [dispatch.build_site_hourly_geo_kw(np.array([m["net_kW"] for m in designs[int(row[f"geo_index_{i}"])]["monthly_profile"]]))
                  for i in slots(row.index, "geo") if row[f"n_geo_{i}"] > 0 for _ in range(int(row[f"n_geo_{i}"]))]
        np.testing.assert_allclose(sum(plants), geo)
        failed = simulate(load, g=geo-max(plants, key=np.max))
        unit = "larger_geothermal_plant"
    zeros = np.zeros_like(load)
    def redispatch(clean):
        return simulate(load, zeros, zeros, np.ascontiguousarray(clean), 0.)
    for t in (trace, failed):
        np.testing.assert_allclose(redispatch(t[:, 1]), t, atol=1e-5)
    events = []
    for day in range(365):
        window = slice(day*24, (day+1)*24)
        clean = trace[:, 1].copy()
        clean[window] = failed[window, 1]
        events.append(dict(day=day+1, unavailable=unit, **metrics(redispatch(clean))))
    return demand, monthly, events, discount_checks(model, x, code, out)


def main(root, out=RESULTS):
    os.environ["MINE_FLUID_POLICY"] = str(root / "fluid_policy.json")
    picks = pd.read_csv(out / "presented.csv").set_index("site")
    paired, rankings, demand, monthly, outages, costs = [], [], [], [], [], []
    for sid, code in CODES.items():
        paired.extend(matched_cost(root, sid, seed) for seed in range(1, 6))
        pooled = pd.read_csv(out / f"{code}_two_stage.csv")
        base = first_ranked(pooled, WEIGHTS)
        assert f"{base.regime}/{base.method}/{base.seed}" == picks.loc[code, "source"] and base.row == picks.loc[code, "row"]
        for rule, weights in [("grid", WEIGHTS), ("unrounded", (468, 70, 107, 202))]:
            r = first_ranked(pooled, weights)
            rankings.append(dict(site=code, rule=rule, source=f"{r.regime}/{r.method}/{r.seed}", row=r.row,
                                 **r[OBJ + NAMES]))
        for target, records in zip((demand, monthly, outages, costs), operation(root, sid, base, out), strict=True):
            target.extend(records)
    for name, rows in [("matched_cost", paired), ("ranking_precision", rankings), ("load_shape", demand),
                       ("seasonal_dispatch", monthly), ("unit_outage", outages), ("discount_payback", costs)]:
        pd.DataFrame(rows).to_csv(out / f"{name}.csv", index=False)


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
