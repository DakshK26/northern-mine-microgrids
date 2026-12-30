"""Write the numbers of every computed table in the article and supplement, one CSV per table.

Usage: python analysis/tables.py <run archive> [results folder]
Run the other analysis scripts first. Files go to <results folder>/tables and are named after the table numbers.
Values are not rounded. Tables of inputs and constants (2, S1.1, S3.2, S3.4-S3.10, S3.12, S3.13, S4.1, S4.2 and S6.4)
have no file here. docs/EXHIBITS.md lists the code or data that holds each of them.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from compare import CODES, NAMES, OBJ, RESULTS, slots
from mine_energy.config import SHARED_DATA_DIR, load_site
from mine_energy.economics import MONTH_ABBR, MONTHS_ORDERED
from mine_energy.models import lithium, nuclear, wind
from mine_energy.models.dispatch import _select_median_ghi_file
from mine_energy.models.geothermal import DRILL_MOBILIZATION_USD
from mine_energy.models.geothermal_costs import fit_drilling_cost_quadratic, labor_costs, predict_well_drilling_musd
from mine_energy.models.solar import load_site_hourly_irradiance

COST, GHG, SOCIAL = OBJ
SITES = {code: sid for sid, code in CODES.items()}
BATTERY = lithium.BatteryModel


def speeds(sid):
    folder = load_site(sid).wind_months_dir
    return np.concatenate([wind.load_speeds_from_eccc_csv(folder / f"{MONTH_ABBR[m]}.csv") for m in range(1, 13)])


class Tables:
    def __init__(self, root, results):
        self.root, self.results = root, results
        self.presented = self.read("presented").set_index("site")
        self.fronts = {c: self.read(f"{c}_two_stage") for c in SITES}
        self.selected = {}  # the row of the pooled front behind each selected system
        for code, pick in self.presented.iterrows():
            regime, method, seed = pick.source.split("/")
            f = self.fronts[code]
            self.selected[code] = f[(f.regime == regime) & (f.method == method) & (f.seed == int(seed)) & (f.row == pick.row)].iloc[0]

    def read(self, name):
        return pd.read_csv(self.results / f"{name}.csv")

    def stage1(self, code, name):
        """Stage 1 output of the search that produced the selected system."""
        path = self.root / "benchmark" / SITES[code] / self.presented.loc[code, "source"] / "stage1" / name
        return pd.read_csv(path) if name.endswith(".csv") else json.loads(path.read_text())

    def installed(self, code, tech):
        """{design index: units} of the selected system."""
        r = self.selected[code]
        return {int(r[f"{tech}_index_{k}"]): int(r[f"n_{tech}_{k}"]) for k in slots(r.index, tech) if r[f"n_{tech}_{k}"] > 0}

    def hourly(self, code):
        return self.read(f"systems/{code}/hourly")

    # Article

    def table_3(self):
        """Site resource characteristics."""
        for code, sid in SITES.items():
            v, cfg = speeds(sid), load_site(sid)
            assert cfg.geothermal.depths_m[0] == 3500
            yield dict(site=code, mean_wind_m_s=v.mean(), calm_pct=100 * (v == 0).mean(),
                       mean_ghi_w_m2=load_site_hourly_irradiance(cfg).ghi.mean(), temperature_3500m_c=cfg.geothermal.temperatures_c[0])

    def table_4(self):
        """Selected systems."""
        for code, p in self.presented.iterrows():
            r = self.selected[code]
            size = lambda tech, unit: sum(r[f"n_{tech}_{k}"] * r[f"{tech}_{unit}_{k}"] for k in slots(r.index, tech) if r[f"n_{tech}_{k}"] > 0) / 1e3
            yield dict(site=code, wind_mw=size("wind", "Pr_kW"), pv_m2=p.pv_km2 * 1e6, geothermal_mw=size("geo", "peak_net_kW"), smr_mw=p.smr_MW,
                       battery_mw=p.battery_mw, battery_mwh=p.battery_mwh, **p[NAMES], lcoe_cents=100 * p[COST], ghg_g_kwh=p[GHG], disagreement_pct=p[SOCIAL])

    def table_5(self):
        """Reference equipment against locally optimized equipment."""
        s = self.read("sensitivity").set_index(["site", "scenario"])
        for code in SITES:
            for label, case in (("reference", "ablation_both_generic"), ("optimized", "baseline")):
                r = s.loc[(code, case)]
                source = r[NAMES[:4]].astype(float).idxmax()
                yield dict(site=code, designs=label, main_source=source, share_pct=r[source], lcoe_cents=100 * r[COST], ghg_g_kwh=r[GHG], disagreement_pct=r[SOCIAL])

    def table_S5_1(self):
        """Diesel share before and after exchanging wind profiles, by seed."""
        t = self.read("wind_timing").pivot(index=["site", "method", "seed"], columns="case", values=["wind_gwh", "diesel_pct", "scale"]).reset_index()
        assert len(t) == 20
        return pd.DataFrame(dict(site=t.site, method=t.method, seed=t.seed, wind_gwh=t["wind_gwh", "own"], scale=t["scale", "other_timing"],
                                 original_pct=t["diesel_pct", "own"], exchanged_pct=t["diesel_pct", "other_timing"]))

    def table_6(self):
        """Medians of Table S5.1. The change is taken within each pair first."""
        t = self.table_S5_1()
        return t.assign(change_pp=t.exchanged_pct - t.original_pct).groupby(["site", "method"], as_index=False)[["wind_gwh", "original_pct", "exchanged_pct", "change_pp"]].median()

    def table_7(self):
        """Annual electricity balance."""
        for code, p in self.presented.iterrows():
            h = self.hourly(code)
            gwh = h.sum() / 1e6
            unserved = (h.load_kw - np.minimum(h.clean_kw, h.load_kw) - h.discharge_kw - h.diesel_kw).clip(lower=0)
            yield dict(site=code, non_diesel_generation_gwh=gwh.clean_kw, direct_supply_gwh=np.minimum(h.clean_kw, h.load_kw).sum() / 1e6, charging_gwh=gwh.charge_kw,
                       curtailment_gwh=gwh.curtailed_kw, discharge_gwh=gwh.discharge_kw, diesel_gwh=gwh.diesel_kw, unserved_gwh=unserved.sum() / 1e6,
                       diesel_hours=p.diesel_hours, peak_diesel_mw=h.diesel_kw.max() / 1e3)

    def table_8(self):
        """Costs and reductions relative to diesel."""
        return self.presented.reset_index()[["site", "capex_musd", "om_musd_yr", "payback_yr", "savings_musd", "lcoe_cut_pct", "emissions_cut_pct", "social_cut_pp"]]

    def table_9(self):
        """How often the selected generation mix is kept."""
        grid, mc = self.read("weight_grid"), self.read("mc_draws")
        for code, p in self.presented.iterrows():
            q = mc[mc.site == code]
            lo, mid, hi = 100 * q[COST].quantile([.05, .5, .95])
            yield dict(site=code, mix=p["mix"], reranking=(grid[grid.site == code]["mix"] == p["mix"]).sum(), resizing=(q["mix"] == p["mix"]).sum(),
                       lcoe_p05_cents=lo, lcoe_median_cents=mid, lcoe_p95_cents=hi)

    def table_A1(self):
        """The selected Ellesmere Island system under four dispatch rules."""
        t = self.read("design_dispatch/CS1_dispatch")
        return t[t.selected][["rule", "diesel_gwh", "peak_mw", "spill_gwh", "lcoe", "wind", "pv"]].assign(lcoe=lambda d: 100 * d.lcoe).rename(columns=dict(lcoe="lcoe_cents", spill_gwh="curtailment_gwh"))

    def table_B1(self):
        """Hypervolume gain from more designs per technology at fixed unit counts."""
        for code in SITES:
            hv = self.read(f"design_dispatch/{code}_limits").set_index("cap").hv
            hv.index = hv.index.astype(str)
            yield dict(site=code, allocations=self.read(f"design_dispatch/{code}_counts").tested.sum(),
                       up_to_three_pct=100 * (hv["3"] / hv["2"] - 1), all_designs_pct=100 * (hv["all"] / hv["2"] - 1))

    # Supplement

    def table_S1_2(self):
        """Wind records and largest monthly Kolmogorov-Smirnov distance."""
        for code, sid in SITES.items():
            v, cfg, fit = speeds(sid), load_site(sid), self.stage1(code, "weibull_parameters_summary.csv")
            worst = fit.loc[fit["KS D-statistic"].idxmax()]
            yield dict(site=code, station=cfg.wind.station_name, climate_id=cfg.wind.climate_id, valid_hours=len(v), mean_m_s=v.mean(), calm_pct=100 * (v == 0).mean(),
                       max_ks=worst["KS D-statistic"], month=worst.Month)

    def table_S1_3(self):
        """Mean irradiance and the year used for dispatch."""
        for code, sid in SITES.items():
            cfg = load_site(sid)
            h, path = load_site_hourly_irradiance(cfg), _select_median_ghi_file(cfg)
            yield dict(site=code, hours=len(h), ghi_w_m2=h.ghi.mean(), june_ghi_w_m2=h.ghi[h.month == 6].mean(),
                       dispatch_year=int(path.stem[-4:] if cfg.solar.data_format == "cweeds" else path.name.split("_")[3][:4]))

    def table_S1_4(self):
        """Parameters and errors of the temperature regression."""
        fits = self.read("resource_fits").set_index("site")
        for code, sid in SITES.items():
            g = load_site(sid).geothermal
            yield dict(site=code, alpha=g.krr_alpha, gamma=g.krr_gamma, **fits.loc[code, ["train_rmse", "loocv_rmse", "interior_loocv_rmse"]])

    def table_S1_5(self):
        """Monthly wind and solar statistics."""
        for code in SITES:
            w, s = self.stage1(code, "weibull_parameters_summary.csv"), self.stage1(code, "irradiance_parameters_summary.csv")
            assert list(w.Month) == list(s.Month) == list(MONTHS_ORDERED)
            for (_, a), (_, b) in zip(w.iterrows(), s.iterrows()):
                yield dict(site=code, month=a.Month, mean_wind_m_s=a["Mean (m/s)"], calm_pct=100 * a["Calm Fraction"], k0=a.k, c0_m_s=a.c, ks=a["KS D-statistic"],
                           ghi_w_m2=b["Mean GHI (W/m2)"], poa_w_m2=b["Mean POA (W/m2)"], pv_yield_kwh_m2=b["Monthly Yield (kWh/m2)"])

    def table_S2_1(self):
        """Chebyshev coefficients of the power coefficient."""
        a, b = wind.load_chebyshev_coeffs()
        return pd.DataFrame(dict(j=range(len(a)), A=a, B=b))

    def table_S2_2(self):
        """Retained turbines."""
        for code in SITES:
            first, units = self.stage1(code, "optimized_turbine.json"), self.installed(code, "wind")
            for i, d in enumerate([first, *first["alternatives"]]):
                yield dict(site=code, id=i, radius_m=d["Best Radius (m)"], rating_mw=d["Best Rated Power (kW)"] / 1e3, height_m=d["Hub Height (m)"],
                           hourly_gwh=d["Empirical Hourly AEP (kWh)"] / 1e6, weibull_gwh=d["Weibull AEP (kWh)"] / 1e6,
                           lcoe_cents=100 * d["Levelized Cost of Energy (USD/kWh)"], units=units.get(i, 0))

    def table_S2_3(self):
        """PV systems of 100,000 m2. This step has no random search, so every run of a site has the same file."""
        for code, sid in SITES.items():
            p = json.loads((load_site(sid).stage1_dir / "big_panel.json").read_text())
            assert p["Ideal Area (m2)"] == 100_000
            yield dict(site=code, tilt_deg=p["Optimal Tilt (deg)"], yield_kwh_m2=p["Annual Energy Output (kWh)"] / 1e5, generation_gwh=p["Annual Energy Output (kWh)"] / 1e6,
                       lcoe_cents=100 * p["Levelized Cost of Energy (USD/kWh)"], ghg_g_kwh=p["Emissions Intensity (g CO2e/kWh)"])

    def table_S2_4(self):
        """SMR performance and cost."""
        for mw in (10., 15., 20.):
            r = nuclear.evaluate_smr_reference(mw)
            top = mw * nuclear.OPERATIONAL_FRACTION
            yield dict(rating_mw=mw, min_output_mw=top * nuclear.MIN_OUTPUT_FRACTION, max_output_mw=top, annual_gwh=r["Annual Energy (kWh)"] / 1e6,
                       batch_kgu=r["Fuel Mass per Refuel Cycle (kg)"], capital_musd=r["Initial Capital Cost (USD)"] / 1e6,
                       annual_cost_musd=r["Annual Cost (USD/year)"] / 1e6, lcoe_cents=100 * r["Levelized Cost of Energy (USD/kWh)"])

    def table_S2_5(self):
        """Battery capacity, use and cost."""
        for code, p in self.presented.iterrows():
            row = dict(site=code, power_mw=p.battery_mw, installed_mwh=p.battery_mwh)
            if p.battery_mw > 0:
                b, h = BATTERY(duration=p.battery_mwh / p.battery_mw, rating=1e3 * p.battery_mw), self.hourly(code).sum() / 1e6
                deliverable = p.battery_mwh * b.secondary_dod * b.charge_discharge_efficiency
                row.update(duration_h=b.duration, deliverable_mwh=deliverable, charge_gwh=h.charge_kw, discharge_gwh=h.discharge_kw, losses_gwh=h.charge_kw - h.discharge_kw,
                           cycles_per_year=1e3 * h.discharge_kw / deliverable, investment_usd=b.capex(), replacement_pv_usd=b.pv_capex_with_replacements() - b.capex(),
                           om_usd_yr=b.yearly_cost())
            yield row

    def plants(self, code):
        first = self.stage1(code, "test_geo_ideal.json")
        return [first, *first["alternatives"]]

    def table_S2_6(self):
        """Retained geothermal plants."""
        for code in SITES:
            units = self.installed(code, "geo")
            for i, d in enumerate(self.plants(code)):
                yield dict(site=code, id=i, fluid=d["ideal_fluid"], f3=d["ideal_p3_frac"], depth_m=d["ideal_depth"], flow_kg_s=d["ideal_flow_rate"],
                           output_gwh=d["annual_generation"] / 1e6, lcoe_cents=100 * d["LCOE"], ghg_g_kwh=d["Emissions Intensity (g CO2e/kWh)"], units=units.get(i, 0))

    def table_S3_1(self):
        """Fitted battery cost coefficients and their errors over the PNNL observations."""
        capital, om = lithium.load_installed_cost_params(), lithium.load_om_cost_params()
        data = pd.read_csv(SHARED_DATA_DIR / "LFP_Costs_2023.csv")
        for name, symbols, params, model, column in (("installed_usd_kwh", ("A", "B", "C_inf", "F", "H", "J"), capital, lithium.installed_cost_formula_mw, 2), ("fixed_om_usd_kw_yr", ("C", "D", "q"), om, lithium.om_cost_formula_mw, 3)):
            fit = np.array([model(h, mw, params) for mw, h in data.iloc[:, :2].to_numpy(float)])
            rmse = np.sqrt(np.mean((fit - data.iloc[:, column].to_numpy(float)) ** 2))
            for symbol, v in zip(symbols, params, strict=True):
                yield dict(regression=name, coefficient=symbol, value=v, rmse=rmse)

    def table_S3_3(self):
        """Wind emissions intensity."""
        for code in SITES:
            d = self.stage1(code, "optimized_turbine.json")
            yield dict(site=code, mean_speed_50m_m_s=d["Mean Wind Speed 50m (m/s)"], ghg_g_kwh=d["Emissions Intensity (g CO2e/kWh)"])

    def table_S3_11(self):
        """Costs of the lowest-LCOE and installed geothermal plants."""
        curve = fit_drilling_cost_quadratic()
        for code in SITES:
            for i, d in enumerate(self.plants(code)):
                if i == 0 or i in self.installed(code, "geo"):
                    drilling = 2 * predict_well_drilling_musd(d["ideal_depth"], curve) - DRILL_MOBILIZATION_USD / 1e6
                    yield dict(site=code, fluid=d["ideal_fluid"], depth_m=d["ideal_depth"], drilling_musd=drilling, well_equipment_musd=d["geo_wellfield_capex"] / 1e6 - drilling,
                               orc_musd=d["orc_surface_capex"] / 1e6, capital_musd=d["capex"] / 1e6, labor_musd_yr=labor_costs(d["P_ORC_kW"] / 1e3) / 1e6,
                               om_musd_yr=d["operations_maintenance"] / 1e6)

    def table_S4_3(self):
        """Median over five seeds of the lowest value of each objective found in 900 s."""
        for code, sid in SITES.items():
            for method in ("single_design", "one_type", "two_stage", "joint"):
                best = [pd.read_csv(self.root / "benchmark" / sid / "clock" / method / str(s) / "cur_sim/pareto_front.csv")[OBJ].min() for s in range(1, 6)]
                cost, ghg, social = np.median(best, axis=0)
                yield dict(site=code, search=method, lcoe_cents=100 * cost, ghg_g_kwh=ghg, disagreement_pct=social)

    def table_S4_4(self):
        """Two-stage searches with one or up to two designs against joint optimization."""
        p = self.read("benchmark_pairs")
        runs = {(r, m): pd.concat([pd.read_csv(self.root / "benchmark" / sid / "endpoints.csv").assign(site=code) for code, sid in SITES.items()]).query("regime == @r and method == @m").set_index(["site", "seed"])
                for r in ("evaluations", "clock") for m in ("one_type", "two_stage", "joint")}
        for code in SITES:
            row = dict(site=code)
            for m in ("one_type", "two_stage"):
                time = 100 * (1 - runs["evaluations", m].total_seconds / runs["evaluations", "joint"].total_seconds)
                hv = 100 * (runs["clock", m].hv / runs["clock", "joint"].hv - 1)
                row |= {f"time_saved_{m}_pct": time[code].median(), f"hv_change_{m}_pct": hv[code].median()}
            q = p[(p.site == code) & (p.other == "joint")]
            np.testing.assert_allclose([row["time_saved_two_stage_pct"], row["hv_change_two_stage_pct"]],
                                       [q[q.regime == "evaluations"].time_saved_pct.median(), q[q.regime == "clock"].hv_gain_pct.median()])
            yield row

    def table_S5_2(self):
        """Diesel requirements and unserved energy with the installed backup."""
        shape, outage = self.read("load_shape"), self.read("unit_outage")
        for code in SITES:
            q, o = shape[shape.site == code].set_index("case"), outage[outage.site == code]
            shifts = q[q.index.str.startswith("shift_")]
            assert len(shifts) == 24 and len(o) == 365
            yield dict(site=code, shift_diesel_min_pct=shifts.required_diesel_pct.min(), shift_diesel_max_pct=shifts.required_diesel_pct.max(),
                       shifts_above_backup=(shifts.uncovered_mwh > 1e-6).sum(), shift_max_unserved_mwh=shifts.uncovered_mwh.max(),
                       annual_mean_unserved_mwh=q.uncovered_mwh["flat"], larger_variation_unserved_mwh=q.uncovered_mwh["amplified"],
                       outage_dates=(o.uncovered_mwh > 1e-6).sum(), outage_median_mwh=o.uncovered_mwh.median(), outage_max_mwh=o.uncovered_mwh.max(),
                       outage_max_diesel_mw=o.required_peak_mw.max())

    def table_S6_1(self):
        """Fort Smith dispatch with alternative solar years."""
        t = self.read("solar_timing")
        return t[t.site == "CS3"][["year", "diesel_pct", "peak_diesel_mw", "curtailed_gwh"]]

    def table_S6_2(self):
        """Battery sizing rules."""
        s = self.read("sensitivity").set_index(["scenario", "site"])
        for case in ("baseline", "storage_rule", "batt_dur_4h", "batt_dur_6h", "batt_dur_12h", "batt_dur_24h"):
            yield dict(case=case) | {f"{code}_{k}": f * s.loc[(case, code), c] for code in SITES for k, c, f in (("lcoe_cents", COST, 100), ("diesel_pct", "diesel", 1))}

    def table_S6_3(self):
        """Generation mixes over the weight grid and the diversity test."""
        grid, line = self.read("weight_grid"), self.read("diversity")
        # diversity.csv has no mix column, so the mix is found again from the shares.
        line["mix"] = ["+".join(n for n in NAMES[:4] if r[n] >= 5) for _, r in line.iterrows()]
        for code in SITES:
            weights = line[line.site == code].groupby("mix").diversity_weight.agg(["min", "max", "size"])
            for name, g in sorted(grid[grid.site == code].groupby("mix"), key=lambda t: -len(t[1])):
                row = dict(site=code, mix=name, count=len(g))
                for k, c, f in (("lcoe_cents", COST, 100), ("ghg_g_kwh", GHG, 1), ("disagreement_pct", SOCIAL, 1)):
                    row |= {f"{k}_min": f * g[c].min(), f"{k}_max": f * g[c].max()}
                if name in weights.index:
                    lo, hi, n = weights.loc[name]
                    assert round(100 * (hi - lo)) + 1 == n  # one unbroken range
                    row |= dict(diversity_weight_min_pct=100 * lo, diversity_weight_max_pct=100 * hi)
                yield row

    def table_S6_5(self):
        """Cases that keep the generation mix of the baseline search."""
        s = self.read("sensitivity")
        s["base"] = s.site.map(s[s.scenario == "baseline"].set_index("site")["mix"])
        s = s[s.scenario != "baseline"]
        s["row"] = [assumption(k) for k in s.scenario]
        kept = (s["mix"] == s.base).groupby([s.row, s.site]).sum().unstack()
        kept.insert(0, "tests", s.groupby("row").scenario.nunique())
        kept = kept.reindex(list(ASSUMPTIONS))
        assert kept.tests.sum() == 110
        kept.loc["Total"] = kept.sum()
        return kept.astype(int).rename_axis("assumption").reset_index()


# Rows of Table S6.5 and the scenario names that they cover
ASSUMPTIONS = {
    "Delivered diesel price": ["diesel_0", "diesel_1", "diesel_2"],
    "Real discount rate": ["discount_"],
    "Capital cost by technology": ["capex_"],
    "Polling inputs": ["social_", "polling_profile_", "tier2_"],
    "Weibull fit and resampled winds": ["wind_weibull", "wind_boot"],
    "Geothermal temperature shifts": ["geo_krr", "geo_temp"],
    "Carbon price": ["carbon_"],
    "SMR fuel cost": ["smr_fuel"],
    "Northern costs across technologies": ["northern_"],
    "Wind shear, icing and other losses": ["wind_empirical", "wind_ice", "wind_loss"],
    "PV snow, degradation and albedo": ["solar_"],
    "Enhanced geothermal system": ["geo_getem"],
    "Reference equipment": ["ablation_"],
    "Technology exclusions": ["wind_zero", "pv_zero", "geo_zero", "smr_zero"],
    "Design classes and number of designs": ["classes_", "one_type_each"],
    "Annual diesel limit": ["diesel_cap", "diesel_uncapped"],
    "Removal of the cost ceiling": ["no_diesel_ceiling"],
    "Battery sizing": ["batt_dur", "storage_rule"],
    "Minimum reactor output": ["smr_constant", "smr_min"],
}


def assumption(scenario):
    match = [name for name, prefixes in ASSUMPTIONS.items() if scenario.startswith(tuple(prefixes))]
    assert len(match) == 1, scenario
    return match[0]


def main(root, results=RESULTS):
    tables, out = Tables(root, results), results / "tables"
    out.mkdir(exist_ok=True)
    pd.set_option("display.width", 250, "display.max_columns", 40, "display.max_rows", 100)
    for name in [m for m in dir(Tables) if m.startswith("table_")]:
        method = getattr(tables, name)
        rows = method()
        table = rows if isinstance(rows, pd.DataFrame) else pd.DataFrame(list(rows))
        table.to_csv(out / f"{name}.csv", index=False)
        print(f"\n{name}  {method.__doc__}\n{table.round(4).to_string(index=False)}")


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
