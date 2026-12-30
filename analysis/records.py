"""Select one system per site and collect the tables behind the results sections.

Usage: python analysis/records.py <run archive> [results folder]
Run compare.py first. The archive must hold the output of `scripts/run_experiments.py summarize` for each site.

The selected system ranks first when supply diversity joins the three objectives as a fourth criterion, with
WEIGHTS. Diversity is one minus the Herfindahl-Hirschman index of delivered wind, PV, geothermal and SMR energy.
An off-grid mine has no other supply to fall back on, and diversity has represented supply security as a TOPSIS
criterion before (Koutsandreas et al., 2026, https://doi.org/10.1016/j.renene.2025.124622).
Jing et al. (2021, https://doi.org/10.1016/j.apenergy.2020.116222) use the same index for resilience.
diversity.csv varies the diversity weight and weight_grid.csv varies all four weights.
"""
import json
import os
import sys
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd

from compare import CODES, DEMAND, ENERGY, NAMES, OBJ, RESULTS, mix, slots
from mine_energy.analysis.sensitivity import SENSITIVITY_SCENARIOS, STORAGE_DIAGNOSTIC_HOURS, _resolve_geo_temp_shift
from mine_energy.config import load_site
from mine_energy.economics import crf, discounted_payback_year, pv_cumulative_cost_curve
from mine_energy.models import lithium, social
from mine_energy.models.dispatch import build_site_hourly_geo_kw
from mine_energy.models.geothermal import GeothermalPlantModel, krr_rmse_metrics
from mine_energy.optimization.stage2_io import DEFAULT_TOPSIS_ANCHOR_HI, build_timed_events_from_extras
from systems import REFERENCE, SIZES, load, replay, repriced, reprices

TRACE = "load_kw clean_kw initial_soc_kwh charge_kw discharge_kw diesel_kw curtailed_kw final_soc_kwh".split()


# Cost, emissions, social disagreement, supply diversity. Four mining corporations gave economic, environmental,
# social and technical criteria 55%, 8%, 13% and 24% of the weight (sums of Table VI in Votteler and Brent, 2017,
# https://doi.org/10.17159/2411-9717/2017/v117n3a11). These are the closest weights in steps of 5%.
WEIGHTS = (.55, .10, .10, .25)


def concentration(front):
    """Herfindahl-Hirschman index of non-diesel supply, scaled to 0 (four equal sources) and 1 (one source)."""
    p = front[NAMES[:4]].to_numpy(float)
    p = p / p.sum(axis=1, keepdims=True)
    return ((p ** 2).sum(axis=1) - .25) / .75


def closeness(front, weights):
    """TOPSIS closeness on four criteria, all minimized, with the fixed anchors of topsis_scores."""
    w = np.asarray(weights) / np.sum(weights)
    v = w * np.column_stack([np.clip(front[OBJ].to_numpy(float) / DEFAULT_TOPSIS_ANCHOR_HI, 0, 1), concentration(front)])
    best, worst = np.linalg.norm(v, axis=1), np.linalg.norm(w - v, axis=1)
    return worst / (best + worst)


def first_ranked(front, weights):
    return front.iloc[int(np.argmax(closeness(front, weights)))]


def colder_plants(site, r, shift_c):
    """Hourly output of the installed plants if the whole temperature profile were `shift_c` degrees different."""
    plant = GeothermalPlantModel.from_site(site.geothermal, site.temp_data_dir / "monthly_mean_temp.csv", temp_shift_c=shift_c)
    total = np.zeros(8760)
    for k in slots(r.index, "geo"):
        if r.get(f"n_geo_{k}", 0) > 0:
            _, months, _ = plant.annual_power_by_month(r[f"geo_fluid_{k}"], r[f"geo_depth_m_{k}"], r[f"geo_mdot_kgs_{k}"], p3_frac=r[f"geo_p3_frac_{k}"])
            total += r[f"n_geo_{k}"] * build_site_hourly_geo_kw(np.array([m["net_kW"] for m in months]))
    return total


def benchmarks(root):
    """Matched-seed run times and hypervolumes, and how much each search still changed late on."""
    pairs, late = [], []
    for sid, code in CODES.items():
        base = root / "benchmark" / sid
        ends = pd.read_csv(base / "endpoints.csv")
        methods = list(ends.method.unique())
        assert not ends.duplicated(["method", "regime", "seed"]).any() and len(ends) == 2 * 5 * len(methods)
        assert ends.query("regime == 'evaluations'").n_eval.eq(3600000).all()
        assert (ends.query("regime == 'clock'").seconds <= 900).all()
        for (regime, seed), g in ends.groupby(["regime", "seed"]):
            g = g.set_index("method")
            for other in methods:
                if other != "two_stage":
                    a, b = g.loc["two_stage"], g.loc[other]
                    pairs.append(dict(site=code, regime=regime, seed=seed, other=other,
                                      time_saved_pct=100 * (1 - a.total_seconds / b.total_seconds),
                                      hv_gain_pct=100 * (a.hv / b.hv - 1) if b.hv else np.nan,
                                      lcoe_gap_pct=100 * (a.topsis_lcoe / b.topsis_lcoe - 1),
                                      two_stage_seconds=a.total_seconds, other_seconds=b.total_seconds,
                                      two_stage_evals=a.n_eval, other_evals=b.n_eval))
        checks = pd.read_csv(base / "convergence.csv").query("regime == 'evaluations'")
        for (method, seed), g in checks.groupby(["method", "seed"]):
            g = g.set_index("generation")
            window = g.loc[9000:12000].hv
            late.append(dict(site=code, method=method, seed=seed, final_hv=g.hv.loc[12000],
                             hv_change_pct=100 * (g.hv.loc[12000] / g.hv.loc[9000] - 1), late_hv_range=window.max() - window.min()))
    return pd.DataFrame(pairs), pd.DataFrame(late)


def portfolios(root, out):
    systems, costs, resources, storage, by_diversity, grid = [], [], [], [], [], []
    for sid, code in CODES.items():
        front = pd.read_csv(out / f"{code}_two_stage.csv")
        dest = out / "systems" / code
        dest.mkdir(parents=True, exist_ok=True)
        cfg = load_site(sid)
        # The other three weights keep their proportions while the diversity weight varies.
        others = np.array(WEIGHTS[:3]) / sum(WEIGHTS[:3])
        for w in np.arange(0, .501, .01):
            r = first_ranked(front, [*((1 - w) * others), w])
            by_diversity.append(dict(site=code, diversity_weight=w, rank=r["rank"], system=r.system, **r[OBJ], **r[NAMES]))
        for a, b, c in product(range(21), repeat=3):
            if a + b + c <= 20:
                w = np.array([a, b, c, 20 - a - b - c]) / 20
                r = first_ranked(front, w)
                grid.append(dict(site=code, **dict(zip(("cost", "emissions", "social", "diversity"), w)), mix=r["mix"], system=r.system, **r[OBJ], **r[NAMES]))
        r = first_ranked(front, WEIGHTS)
        m, x = load(root, sid, r), r[SIZES].to_numpy(float)
        trace = np.empty((8760, 8))
        e = m.build_extras_from_X(x, trace=trace)
        np.testing.assert_allclose(e["F"], r[OBJ].to_numpy(float), rtol=1e-6)
        assert max(e["G"]) < 1e-6
        q, clean, start, charge, discharge, diesel, spill, end = trace.T
        np.testing.assert_allclose(q + charge + spill, clean + discharge + diesel, atol=1e-5, rtol=0)
        np.testing.assert_allclose(start, np.roll(end, 1), atol=1e-5, rtol=0)
        t, b = build_timed_events_from_extras(e), e["power_ratings_kw"]
        curve = pd.DataFrame({k: pv_cumulative_cost_curve(m.lifetime, t[f"{k}_capex0"], t[f"{k}_om"], timed_events=t[f"timed_events_{k}"])
                              for k in ("sol", "diesel")})
        np.testing.assert_allclose(curve.iloc[-1] * crf() / DEMAND, [e["F"][0], m.diesel_lcoe], atol=1e-7, rtol=0)
        curve.rename_axis("year").to_csv(dest / "discounted_usd.csv")
        pd.DataFrame(trace, columns=TRACE).to_csv(dest / "hourly.csv", index=False)
        systems.append(dict(
            site=code, front=len(front), rank=r["rank"], score=r.topsis, mix=r["mix"], system=r.system, source=f"{r.regime}/{r.method}/{r.seed}", row=r.row,
            **r[SIZES], **r[OBJ], **r[NAMES], battery_mwh=b["batt_energy_mwh"], battery_mw=b["batt"] / 1e3, peak_diesel_mw=diesel.max() / 1e3,
            diesel_hours=int((diesel > 1e-7).sum()), diesel_gwh=diesel.sum() / 1e6, curtailed_gwh=spill.sum() / 1e6,
            capex_musd=t["sol_capex0"] / 1e6, om_musd_yr=t["sol_om"] / 1e6, diesel_capex_musd=t["diesel_capex0"] / 1e6, diesel_om_musd_yr=t["diesel_om"] / 1e6,
            payback_yr=discounted_payback_year(t["sol_capex0"], t["diesel_capex0"], t["sol_om"], t["diesel_om"],
                                               timed_events_new=t["timed_events_sol"], timed_events_baseline=t["timed_events_diesel"]),
            savings_musd=(curve.diesel.iloc[-1] - curve.sol.iloc[-1]) / 1e6, diesel_lcoe=m.diesel_lcoe,
            lcoe_cut_pct=100 * (1 - e["F"][0] / m.diesel_lcoe), emissions_cut_pct=100 * (1 - e["F"][1] / m.diesel_intensity),
            social_cut_pp=100 * (1 - social.ACCEPTANCE["diesel"]) - e["F"][2]))
        resources.append(dict(site=code, scenario="reference", **replay(m, x, b)))
        if x[1]:
            resources.append(dict(site=code, scenario="without_pv", **replay(m, x, b, pv_scale=0.)))
        if x[2]:
            np.testing.assert_allclose(colder_plants(cfg, r, 0.), m.hourly_profiles.geo_kw_per_plant * x[2], rtol=1e-6)
        for key, s in SENSITIVITY_SCENARIOS.items():
            shift = _resolve_geo_temp_shift(cfg, s)
            if x[2] and shift and not s.geo_egs_mode:
                resources.append(dict(site=code, scenario=key, shift_C=shift, **replay(m, x, b, geo_kw=colder_plants(cfg, r, shift))))
            if s.solar_snow_loss_frac or s.wind_loss_fraction:
                resources.append(dict(site=code, scenario=key, **replay(m, x, b, 1 - s.wind_loss_fraction, pv_scale=1 - s.solar_snow_loss_frac)))
            if reprices(s):
                res = repriced(m, s)
                alt = res.build_extras_from_X(x)
                costs.append(dict(site=code, scenario=key, **dict(zip(OBJ, alt["F"])), diesel_lcoe=res.diesel_lcoe, passes=max(alt["G"]) <= 1e-6))
        for hours in STORAGE_DIAGNOSTIC_HOURS:
            size = m.storage[0], lithium.smoothing_duration_hours(hours)
            alt = repriced(m, REFERENCE, storage=size).build_extras_from_X(x)
            storage.append(dict(site=code, smoothing_h=hours, battery_mwh=alt["power_ratings_kw"]["batt_energy_mwh"], **dict(zip(OBJ, alt["F"])), **alt["hourly"]))
    return dict(presented=systems, presented_cost=costs, presented_resource=resources, presented_storage=storage, diversity=by_diversity, weight_grid=grid)


def ceilings(root):
    rows = []
    for sid, code in CODES.items():
        base = root / "premiums" / sid
        table = pd.read_csv(base / "comparison.csv")
        for multiple, g in table.groupby("cost_multiple"):
            ref = json.loads((base / f"{multiple:.2f}/diesel_reference.json").read_text())
            f = pd.read_csv(base / f"{multiple:.2f}/pareto_front.csv")
            assert ref["cost_multiple"] == multiple and f[OBJ[0]].max() <= multiple * ref["lcoe"] + 1e-8
            rows += [dict(site=code, designs=len(f), above_diesel_cost_pct=100 * (f[OBJ[0]] > ref["lcoe"]).mean(), **r)
                     for r in g.drop(columns="site").to_dict("records")]
    return rows


def seeds(root):
    """The four-criterion ranking applied to each two-stage search alone."""
    rows = []
    for sid, code in CODES.items():
        for cur in sorted((root / "benchmark" / sid).glob("*/two_stage/*/cur_sim")):
            f = pd.read_csv(cur / "pareto_front.csv")
            f[NAMES] = 100 * f[ENERGY].to_numpy() / DEMAND
            r = first_ranked(f, WEIGHTS)
            rows.append(dict(site=code, regime=cur.parts[-4], seed=int(cur.parts[-2]), mix=mix(r.to_frame().T)[0], **r[OBJ], **r[NAMES]))
    return rows


def fluids(root):
    """First-ranked systems with every working fluid allowed and with the restricted list."""
    return [r for sid, code in CODES.items() for r in pd.read_csv(root / "fluids" / sid / "comparison.csv").assign(site=code).to_dict("records")]


def inventory(root):
    """Every Stage 1 option offered to the search, and the fit quality of the resource models behind them."""
    units, fits = [], []
    for sid, code in CODES.items():
        s1, g = root / "premiums" / sid / "stage1", load_site(sid).geothermal
        for tech, name in (("pv", "unit_panel"), ("wind", "optimized_turbine"), ("geo", "test_geo_ideal")):
            unit = json.loads((s1 / f"{name}.json").read_text())
            for i, v in enumerate([unit, *unit.get("alternatives", [])]):
                units.append(dict(site=code, technology=tech, option=i, **{k: a for k, a in v.items() if not isinstance(a, (dict, list))}))
        wind, sun = (pd.read_csv(s1 / f"{n}_parameters_summary.csv") for n in ("weibull", "irradiance"))
        assert wind.Month.nunique() == sun.Month.nunique() == 12
        ks = wind["KS D-statistic"]
        fits.append(dict(site=code, KSmin=ks.min(), KSmax=ks.max(),
                         **krr_rmse_metrics(np.array(g.depths_m), np.array(g.temperatures_c), alpha=g.krr_alpha, gamma=g.krr_gamma, n_constraints=g.krr_n_constraints)))
    return units, fits


def scenarios(root):
    """Lowest-LCOE Stage 1 units and first-ranked systems in every one-at-a-time case."""
    rows = []
    for path in sorted((root / "oat").glob("*/*/summary.json")):
        meta, cur = json.loads(path.read_text()), path.parent
        s, code = SENSITIVITY_SCENARIOS.get(meta["setting"]), meta["site"]
        wind, geo, pv = (json.loads((cur / "stage1" / f"{n}.json").read_text()) for n in ("optimized_turbine", "test_geo_ideal", "unit_panel"))
        temperature = meta["setting"].startswith(("geo_krr", "geo_temp"))
        output = geo["annual_generation"] or np.nan
        row = dict(site=code, scenario=meta["setting"], group=s.group if s else "design_choice", status=meta["search_status"],
                   geo_shift_C=_resolve_geo_temp_shift(load_site(code.lower()), s) if temperature else 0. if meta["setting"] == "baseline" else np.nan,
                   unit_geo_GWh=output / 1e6, unit_geo_cents=100 * geo["LCOE"] if np.isfinite(output) else np.nan,
                   unit_geo_depth_m=geo["ideal_depth"] if np.isfinite(output) else np.nan,
                   unit_wind_GWh=wind["Annual Energy (kWh)"] / 1e6, unit_wind_cents=100 * wind["Levelized Cost of Energy (USD/kWh)"],
                   pv_kWh_m2=pv["Annual Energy Output (kWh)"], pv_cents=100 * pv["Levelized Cost of Energy (USD/kWh)"],
                   wind_options=1 + len(wind.get("alternatives", [])), geo_options=1 + len(geo.get("alternatives", [])) if np.isfinite(output) else 0)
        if meta["search_status"] == "feasible":
            f = pd.read_csv(cur / "pareto_front.csv")
            f[NAMES] = 100 * f[ENERGY].to_numpy() / DEMAND
            capex = pd.read_csv(cur / "cost_inputs.csv").set_index("id").capex0_total_usd / 1e6
            assert capex.index.equals(f.index)
            i = int(np.argmax(closeness(f, WEIGHTS)))
            r = f.loc[i]
            row.update(front=len(f), system_CAPEX_musd=capex[i], system_cents=100 * r[OBJ[0]], system_gCO2e=r[OBJ[1]], system_disagreement=r[OBJ[2]], **r[NAMES])
        rows.append(row)
    return rows


def main(root, out=RESULTS):
    os.environ["MINE_FLUID_POLICY"] = str(root / "fluid_policy.json")
    tables = dict(zip(("benchmark_pairs", "late_convergence"), benchmarks(root)))
    tables |= portfolios(root, out) | dict(ceilings=ceilings(root), fluids=fluids(root), scenario_units=scenarios(root))
    tables |= dict(zip(("components", "resource_fits"), inventory(root)))
    tables["presented_by_seed"] = seeds(root)
    tables = {k: pd.DataFrame(v) for k, v in tables.items()}
    for name, table in tables.items():
        table.to_csv(out / f"{name}.csv", index=False)
    pd.set_option("display.width", 250, "display.max_colwidth", 140, "display.max_columns", 40)
    print(tables["benchmark_pairs"].groupby(["regime", "other", "site"])[["time_saved_pct", "hv_gain_pct", "two_stage_seconds", "other_seconds"]].median().round(1).to_string())
    print(tables["late_convergence"].groupby(["site", "method"])[["final_hv", "hv_change_pct"]].agg(["median", "min", "max"]).round(3).to_string())
    print(tables["presented"].drop(columns=["source", "row", *SIZES]).round(3).to_string(index=False))
    print(tables["presented_cost"].groupby("site").passes.agg(["sum", "size"]).to_string())
    print(tables["presented_by_seed"].drop(columns=["seed"]).groupby(["site", "regime", "mix"]).agg(["size"]).iloc[:, :1].to_string())
    print(tables["ceilings"].round(4).to_string(index=False))


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
