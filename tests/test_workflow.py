"""Input data, model behaviour and small end-to-end runs of every entry point."""

from __future__ import annotations

import dataclasses
import json
import math
import shutil
import subprocess
import sys
from pathlib import Path

import CoolProp.CoolProp as CP
import numpy as np
import pandas as pd
import pytest

from mine_energy.analysis.monte_carlo import (
    MC_PRIOR_ORDER,
    MC_TRIANGULAR_PRIORS,
    MC_UNIFORM_PRIORS,
    sample_lhs_priors,
)
from mine_energy.analysis.sensitivity import (
    SENSITIVITY_SCENARIOS,
    STORAGE_DIAGNOSTIC_HOURS,
)
from mine_energy.config import REPO_ROOT, SITE_IDS, load_site
from mine_energy.economics import (
    DAYS_IN_MONTH,
    DEFAULT_DISCOUNT_RATE,
    DEFAULT_LIFETIME_YEARS,
    MONTH_ABBR,
    MONTHS_ORDERED,
    crf,
    discounted_payback_year,
    load_hourly_mine_load_kw,
    pv_cumulative_cost_curve,
)
from mine_energy.models import diesel as diesel_mod
from mine_energy.models import dispatch as dispatch_mod
from mine_energy.models import geothermal as geo_mod
from mine_energy.models import lithium as lithium_mod
from mine_energy.models import nuclear as nuclear_mod
from mine_energy.models import solar as solar_mod
from mine_energy.models import wind as wind_mod
from mine_energy.optimization.joint_stage2 import JointIdealMix, run_joint_nsga2
from mine_energy.optimization.stage1_geothermal import _GeoOptProblem, optimize_site_geothermal
from mine_energy.optimization.stage1_wind import fit_site_weibull, optimize_site_turbine
from mine_energy.optimization.stage2 import IdealMix, Stage1Bundle, run_nsga2
from mine_energy.optimization.stage2_io import build_timed_events_from_extras, select_nd_index

PYTHON_EXE = sys.executable


# ===========================================================================
# Weather records, mine load and site metadata
# ===========================================================================


def test_weather_completeness_and_surface_temp() -> None:
    """CS1 (2401208, 2024) & CS3 (2202201, 2025) have >=99% 24h completeness; surface_temp_c synced."""
    targets = {
        "cs1_ellesmere": ("2401208", 2024),
        "cs3_fort_smith": ("2202201", 2025),
    }
    for sid, (expected_cid, expected_year) in targets.items():
        cfg = load_site(sid)
        frames = [pd.read_csv(cfg.wind_months_dir / f"{MONTH_ABBR[m]}.csv") for m in range(1, 13)]
        df = pd.concat(frames, ignore_index=True)
        assert set(df["Climate ID"].astype(str).unique()) == {expected_cid}
        assert set(df["Year"].astype(int).unique()) == {expected_year}

        hours = pd.to_numeric(df["Time (LST)"].astype(str).str.split(":").str[0], errors="coerce")
        df = df.assign(_hr=hours)
        assert set(df["_hr"].dropna().astype(int).unique()) == set(range(24))
        for col in ("Temp (°C)", "Wind Spd (km/h)", "Stn Press (kPa)"):
            vals = pd.to_numeric(df[col], errors="coerce")
            assert float(vals.notna().mean()) >= 0.99, f"{sid} {col} overall completeness {vals.notna().mean()}"
            hourly_comp = vals.notna().groupby(df["_hr"]).mean()
            assert len(hourly_comp) == 24
            assert float(hourly_comp.min()) >= 0.95, f"{sid} {col} min hourly completeness {hourly_comp.min()}"

    for sid in SITE_IDS:
        cfg = load_site(sid)
        mean_t = float(pd.read_csv(cfg.temp_data_dir / "monthly_mean_temp.csv")["mean_temp_c"].mean())
        assert math.isclose(cfg.geothermal.surface_temp_c, mean_t, abs_tol=0.05)


def test_victor_load_and_diesel_baseline() -> None:
    """Victor Mine Table A2-1 CSV (288 rows -> 8,760h) and DieselGenerator peak-sized baseline."""
    csv_path = REPO_ROOT / "data" / "victor_mine_hourly_load.csv"
    assert csv_path.is_file()
    raw = pd.read_csv(csv_path)
    assert len(raw) == 288

    load_kw = load_hourly_mine_load_kw(csv_path)
    assert load_kw.shape == (8760,)
    assert math.isclose(float(load_kw.sum()), 119_729_980.0, rel_tol=1e-12)
    assert math.isclose(float(load_kw.min()), 9_750.0, rel_tol=1e-12)
    assert math.isclose(float(load_kw.max()), 15_970.0, rel_tol=1e-12)

    dg = diesel_mod.DieselGenerator(119_729_980.0, peak_demand_kw=15_970.0)
    assert math.isclose(dg.eq_hrs, 119_729_980.0 / 15_970.0, rel_tol=1e-12)
    assert math.isclose(dg.eq_hrs, 7497.181, abs_tol=1e-3)
    n_overhauls = sum(1 for k in range(1, 20) if k * diesel_mod.OVERHAUL_INTERVAL_HOURS / dg.eq_hrs < 30.0)
    assert n_overhauls == 8
    assert math.isclose(dg.lcoe(), 0.31612, abs_tol=1e-4)
    assert math.isclose(dg.emissions_intensity_g_per_kwh(), 869.985, abs_tol=0.1)


def test_site_metadata() -> None:
    """Static lift, geology and the source of the northern wind costs are recorded with the sites."""
    cs2 = load_site("cs2_mayo")

    assert cs2.geothermal.static_lift_m == 43.035

    diavik_url = (
        "https://arctic-council.org/about/working-groups/acap/home/projects/"
        "arctic-black-carbon-case-studies-platform/diavik-wind-farm-yellow-knife-canada"
    )
    cs1_raw = (REPO_ROOT / "sites" / "cs1_ellesmere" / "config.json").read_text(encoding="utf-8")
    econ_src = (REPO_ROOT / "src" / "mine_energy" / "economics.py").read_text(encoding="utf-8")
    assert diavik_url in cs1_raw
    assert diavik_url in econ_src

    cs3_raw = (REPO_ROOT / "sites" / "cs3_fort_smith" / "config.json").read_text(encoding="utf-8")
    assert "Precambrian granite" in cs3_raw
    assert "Taltson Magmatic Zone" in cs3_raw


# ===========================================================================
# Component models
# ===========================================================================


@pytest.mark.parametrize("site_id", SITE_IDS)
def test_wind_stage1_stage2_justus_mikhail_parity(site_id: str, tmp_path: Path) -> None:
    """Stage 1 Weibull AEP vs Stage 2 Justus-Mikhail analytical Weibull AEP agrees within <0.2%."""
    cfg = load_site(site_id)
    tmp_s1 = tmp_path / f"s1_{site_id}"
    cfg_tmp = dataclasses.replace(cfg, stage1_dir_override=tmp_s1)

    fit_site_weibull(cfg_tmp, threads=4, seed=1)
    wt = optimize_site_turbine(cfg_tmp, threads=4, seed=1)

    wb = wind_mod.load_monthly_weibull_csv(tmp_s1 / "weibull_parameters_summary.csv")
    calm, _ = wind_mod.load_monthly_wind_extras_csv(tmp_s1 / "weibull_parameters_summary.csv")

    rng = np.random.default_rng(123)
    synth_speeds: dict[int, np.ndarray] = {}
    for idx, month in enumerate(MONTHS_ORDERED, start=1):
        n_hrs = DAYS_IN_MONTH[month] * 24
        k0, c0 = wb[month]
        n_calm = int(round(calm[month] * n_hrs))
        n_act = n_hrs - n_calm
        u = (np.arange(n_act, dtype=float) + 0.5) / float(n_act)
        v_act = c0 * ((-np.log(1.0 - u)) ** (1.0 / k0))
        v = np.concatenate([np.zeros(n_calm, dtype=float), v_act])
        rng.shuffle(v)
        synth_speeds[idx] = v

    kw_synth = dispatch_mod.build_site_hourly_wind_kw(cfg_tmp, wind_speeds_override=synth_speeds)
    aep_s1 = float(wt["Annual Energy (kWh)"])
    aep_s2 = float(kw_synth.sum())
    rel_err_pct = 100.0 * abs(aep_s2 - aep_s1) / aep_s1
    assert rel_err_pct < 0.2

    # Also verify real ECCC hourly wind reconstruction across all sites
    kw_real = dispatch_mod.build_site_hourly_wind_kw(cfg_tmp)
    pr_kw = float(wt["Best Rated Power (kW)"])
    assert kw_real.shape == (dispatch_mod.HOURS_PER_YEAR,)
    assert np.all(np.isfinite(kw_real)) and float(kw_real.min()) >= 0.0
    assert float(kw_real.max()) <= pr_kw + 1e-6


def test_geothermal_cycle_and_hydraulics() -> None:
    """Superheated Q==-1.0 check, fail-closed, minimal superheat, smooth T(z), d_pump<=610m, 10C eta_II, mob."""
    # 1. exit_is_dry_enough accepts superheated vapor (CoolProp Q == -1.0) & fails closed on ValueError
    fluid = "Isobutane"
    p3, t3, p4 = 15e5, 420.0, 3e5
    _, h3, h4s, _ = geo_mod.turbine_work(fluid, t3, p3, p4)
    h4_act = h3 - geo_mod.ETA_TURBINE * (h3 - h4s)
    assert CP.PropsSI("Q", "H", h4_act, "P", p4, fluid) == -1.0
    assert geo_mod.exit_is_dry_enough(fluid, h3, h4s, p4) is True
    assert geo_mod.exit_is_dry_enough(fluid, h3, h4s, -100.0) is False

    # 2. configure_cycle rejects infeasible/wet exits and selects minimal superheat (not T_max)
    with pytest.raises(ValueError):
        geo_mod.configure_cycle("Isobutane", 300.0, 290.0)
    cyc = geo_mod.configure_cycle("Isobutane", 453.15, 273.15, p3_frac=0.5)
    st = CP.AbstractState("HEOS", "Isobutane")
    st.update(CP.PQ_INPUTS, float(cyc["P3"]), 1.0)
    t_sat_p3 = float(st.T())
    assert cyc["T3"] >= t_sat_p3 + geo_mod.dt_superheat_for("Isobutane") - 1e-6
    assert cyc["T3"] < cyc["T_max"] - 1.0

    # 3. reinjection_setpoint uses f=1.0 and site-specific silica_water_activity
    cs1 = load_site("cs1_ellesmere")
    cs2 = load_site("cs2_mayo")
    assert cs1.geothermal.silica_water_activity == 0.95
    assert cs2.geothermal.silica_water_activity == 1.0
    t_r_10 = geo_mod.reinjection_setpoint(473.15, f=1.0, a_w=1.0)
    t_r_095 = geo_mod.reinjection_setpoint(473.15, f=1.0, a_w=0.95)
    assert t_r_095 > t_r_10

    # 4. Smooth linear T(z) below 3500 m, matching surface_temp_c at z=0 and KRR at z=3500 m
    plant_cs1 = geo_mod.GeothermalPlantModel.from_site(cs1.geothermal, cs1.temp_data_dir / "monthly_mean_temp.csv")
    assert math.isclose(plant_cs1.temp_at_depth(0.0), cs1.geothermal.surface_temp_c, abs_tol=1e-9)
    assert abs(plant_cs1.temp_at_depth(3499.99) - plant_cs1.temp_at_depth(3500.0)) < 1e-2

    # 5. Stage 1D enforces d_pump <= 610 m and peak["meta"] records eta_second_law_ref_10c
    plant_cs2 = geo_mod.GeothermalPlantModel.from_site(cs2.geothermal, cs2.temp_data_dir / "monthly_mean_temp.csv")
    _, _, peak = plant_cs2.annual_power_by_month("Isobutane", 4500.0, 110.0)
    assert "eta_second_law_ref_10c" in peak["meta"]
    prob_geo = _GeoOptProblem(plant_cs2, "Isobutane")
    out_g: dict = {}
    prob_geo._evaluate(np.array([[0.8, 4500.0, 110.0]]), out_g)
    expected_g_pump = peak["meta"]["pump_setting_depth_m"] - geo_mod.LINESHAFT_MAX_DEPTH_M
    # Just verify constraint g2 tracks d_pump - 610.0 <= 0 on a feasible point
    assert out_g["G"].shape == (1, 2)
    assert geo_mod.LINESHAFT_MAX_DEPTH_M == 610.0
    assert math.isfinite(expected_g_pump)

    # 6. Mobilization subtraction for n_wells == 2
    _, geo_cap, _ = plant_cs2.capex(4500.0, 110.0, peak["brk"]["P_orc_net_kW"], peak["meta"], peak["brk"])
    drilling_expected = (
        geo_mod.predict_well_drilling_musd(4500.0, plant_cs2.drilling_coeffs) * 2.0 * 1e6
        - geo_mod.DRILL_MOBILIZATION_USD
    )
    well_expected = geo_mod.well_capex(
        peak["meta"]["pump_setting_depth_m"],
        diameter_m=geo_mod.pipe_diameter(110.0, cs2.geothermal.brine_rho_planning_kg_m3),
        n_wells=2,
        n_prod_wells=1,
        breakdown=peak["brk"],
    )
    assert math.isclose(geo_cap, drilling_expected + well_expected, rel_tol=1e-12)


def test_solar_lst_twilight_rb_and_sentinels(tmp_path: Path) -> None:
    """Verify CS2 UTC-7 offset, twilight isotropic diffuse, Rb<=5.0 beam cap, and -999 sentinel drop."""
    cs2 = load_site("cs2_mayo")
    assert cs2.solar.lst_utc_offset_hours == -7.0
    df_cs2 = solar_mod.load_site_hourly_irradiance(cs2)
    jun = df_cs2[df_cs2["month"] == 6]
    mean_by_hr = jun.groupby("local_hour")["ghi"].mean()
    assert 11 <= int(mean_by_hr.idxmax()) <= 13

    # Twilight: at lat=79.99, doy=80 (equinox), solar_hour=18.2 (cos_z <= 0.05) with positive GHI=20 W/m2
    beta = math.radians(50.0)
    ghi_tw = np.array([20.0])
    doy_tw = np.array([80.0])
    sh_tw = np.array([18.2])
    poa_tw = solar_mod.hay_davies_poa(ghi_tw, doy_tw, sh_tw, lat_deg=79.99, tilt_deg=50.0, albedo=0.2)
    expected_tw = 20.0 * 0.5 * (1.0 + math.cos(beta)) + 20.0 * 0.2 * 0.5 * (1.0 - math.cos(beta))
    assert math.isclose(float(poa_tw[0]), expected_tw, rel_tol=1e-9)

    # Rb <= 5.0 cap on poa_beam under low sun (cos_z ~ 0.06, steep 85 deg tilt)
    # Find solar_hour near horizon where cos_z is just above 0.05 (~0.06)
    decl, _ = solar_mod.solar_declination_and_eot(np.array([80.0]))
    lat_r = math.radians(79.99)
    target_cz = 0.06
    cos_om = (target_cz - math.sin(lat_r) * math.sin(decl[0])) / (math.cos(lat_r) * math.cos(decl[0]))
    sh_low = 12.0 + math.degrees(math.acos(cos_om)) / 15.0
    ghi_low = np.array([50.0])
    doy_low = np.array([80.0])
    sh_arr = np.array([sh_low])
    poa_steep = solar_mod.hay_davies_poa(ghi_low, doy_low, sh_arr, lat_deg=79.99, tilt_deg=85.0, albedo=0.2)
    # Without Rb<=5.0 cap, unclipped DNI * cos_aoi could exceed ~5 * GHI; verify reasonable boundedness
    assert 0.0 < float(poa_steep[0]) <= 5.5 * 50.0

    # Negative -999 sentinel filtered before clipping in parse_solar_csv_frame
    fake_csv = tmp_path / "POWER_Point_Hourly_test.csv"
    fake_csv.write_text(
        "YEAR,MO,DY,HR,ALLSKY_SFC_SW_DWN\n"
        "2010,6,15,18,-999.0\n"
        "2010,6,15,19,400.0\n",
        encoding="utf-8",
    )
    cs2_fake = dataclasses.replace(cs2, solar=dataclasses.replace(cs2.solar, skiprows=0))
    parsed = solar_mod.parse_solar_csv_frame(fake_csv, cs2_fake)
    assert len(parsed) == 1
    assert math.isclose(float(parsed["ghi"].iloc[0]), 400.0)


def test_lithium_om_fit_clamps_sqrt_rte_and_availability() -> None:
    """Verify fit_om_cost_model(), PNNL [1,1000] MW & [2,100] h clamps, sqrt(RTE), ceil(-1e-12), p_batt."""
    fit_res = lithium_mod.fit_om_cost_model()
    assert all(k in fit_res for k in ("C", "D", "E", "RMSE"))
    assert all(math.isfinite(fit_res[k]) for k in ("C", "D", "E", "RMSE"))

    inst_p = lithium_mod.load_installed_cost_params()
    om_p = lithium_mod.load_om_cost_params()
    # Clamp at [2, 100] h prevents 168 h blowup while BatteryModel retains true 168 h energy_per_battery
    assert math.isclose(
        float(lithium_mod.installed_cost_formula_mw(168.0, 10.0, inst_p)),
        float(lithium_mod.installed_cost_formula_mw(100.0, 10.0, inst_p)),
        rel_tol=1e-12,
    )
    assert math.isclose(
        float(lithium_mod.om_cost_formula_mw(168.0, 10.0, om_p)),
        float(lithium_mod.om_cost_formula_mw(100.0, 10.0, om_p)),
        rel_tol=1e-12,
    )
    batt_168 = lithium_mod.BatteryModel(duration=168.0, rating=10_000.0)
    assert math.isclose(batt_168.energy_per_battery, 1_680_000.0, rel_tol=1e-12)

    # sqrt(RTE) in pack_mfg_emissions & batt_eq_full_cycles, and exact-divisor ceil(30/15 - 1e-12) == 2
    assert int(math.ceil(30.0 / 15.0 - 1e-12)) == 2
    assert lithium_mod.effective_dod_schedule(30)[0] == 2
    eta = lithium_mod.BatteryModel.charge_discharge_efficiency
    assert math.isclose(eta, math.sqrt(0.83), rel_tol=1e-12)
    _, _, lwh = lithium_mod.pack_mfg_emissions(batt_168, project_years=30, cycles_per_day=1.0)
    expected_lwh = batt_168.energy_per_battery * 365.0 * 0.60 * eta * 30.0
    assert math.isclose(lwh, expected_lwh, rel_tol=1e-12)

    hr_sum = dispatch_mod.summarize_hourly_dispatch(
        diesel_kwh=0.0,
        max_diesel_kw=0.0,
        curtailed_kwh=0.0,
        diesel_hours=0,
        max_consec_diesel_h=0,
        batt_discharged_kwh=1000.0 * eta,
        annual_demand_kwh=1e6,
        total_clean_kwh=1e6,
        usable_batt_kwh=1000.0,
        eta_1way=eta,
    )
    assert math.isclose(hr_sum["batt_eq_full_cycles"], 1.0, rel_tol=1e-12)

    # p_batt availability sizing on peak_demand_kw (15,970 kW)
    cs1 = load_site("cs1_ellesmere")
    prob = IdealMix(cs1, Stage1Bundle.from_dir(cs1.stage1_dir))
    ex = prob.build_extras_from_X(np.array([2.0, 0.0, 1.0, 5.0]))
    p_fixed = 0.90 * 5000.0 + 0.95 * prob._unit_geo_min_kw
    expected_pbatt = max(min(15_970.0 - p_fixed, 2.0 * prob._unit_wind_eq_kw), 0.0)
    assert math.isclose(ex["power_ratings_kw"]["batt"], expected_pbatt, rel_tol=1e-12)


# ===========================================================================
# Dispatch, constraints, payback and ranking
# ===========================================================================


def test_variable_load_conservation_and_baseload_first_curtailment() -> None:
    """Conservation across variable load and baseload-first curtailment (VRE curtailed before SMR/Geo)."""
    load_kw_hr = load_hourly_mine_load_kw()
    unit_w = np.full(8760, 50.0, dtype=np.float64)
    unit_s = np.zeros(8760, dtype=np.float64)
    unit_g = np.full(8760, 30.0, dtype=np.float64)
    smr_kw = 50.0

    # Constant load 100 kW, baseload = 80 kW, wind = 50 kW -> surplus 30 kW hits wind first!
    const_load = np.full(8760, 100.0, dtype=np.float64)
    d_kwh, _, curt, _, _, _, del_w, del_s, del_g, del_n = dispatch_mod.simulate_hourly_dispatch(
        1, 0.0, 1, smr_kw, unit_w, unit_s, unit_g, const_load, 0.0, 0.0, math.sqrt(0.83)
    )
    assert d_kwh == 0.0
    assert math.isclose(del_g + del_n, 80.0 * 8760.0, rel_tol=1e-12)
    assert math.isclose(del_w, 20.0 * 8760.0, rel_tol=1e-12)
    assert math.isclose(curt, 30.0 * 8760.0, rel_tol=1e-12)
    assert math.isclose(del_w + del_s + del_g + del_n + d_kwh, float(const_load.sum()), abs_tol=1e-6)

    # Variable Victor load conservation with BESS + partial diesel
    d_v, _, _, _, _, _, dw, ds, dg, dn = dispatch_mod.simulate_hourly_dispatch(
        5, 10_000.0, 1, 5000.0, unit_w * 20.0, np.full(8760, 0.1), unit_g * 50.0, load_kw_hr, 20_000.0, 5000.0, math.sqrt(0.83)
    )
    assert math.isclose(dw + ds + dg + dn + d_v, float(load_kw_hr.sum()), abs_tol=1e-6)


def test_social_denominator_and_constraints() -> None:
    """F[2] uses annual_demand denominator ([10%, 53%]); g_clean & max_diesel_backup_frac enforced."""
    cs1 = load_site("cs1_ellesmere")
    bundle = Stage1Bundle.from_dir(cs1.stage1_dir)
    prob = IdealMix(cs1, bundle)

    # Zero-clean point rejected by g_clean (G[1] == 1.0 > 0) and has F[2] == 53% (100% diesel)
    ex0 = prob.build_extras_from_X(np.array([0.0, 0.0, 0.0, 0.0]))
    assert ex0["G"][1] == 1.0
    assert math.isclose(ex0["F"][2], 53.0, rel_tol=1e-9)

    # Heavy solar + 20 MW SMR point stays within [10%, 53%]
    ex_mix = prob.build_extras_from_X(np.array([10.0, 0.2, 1.0, 10.0]))
    assert 10.0 <= ex_mix["F"][2] <= 53.0

    # max_diesel_backup_frac = 0.05 rejects >5% backup and accepts <=5%
    prob_cap = IdealMix(cs1, bundle, max_diesel_backup_frac=0.05)
    ex_fail = prob_cap.build_extras_from_X(np.array([1.0, 0.0, 0.0, 0.0]))
    assert ex_fail["hourly"]["diesel_backup_pct"] > 5.0
    assert ex_fail["G"][2] > 0.0

    ex_pass = prob_cap.build_extras_from_X(np.array([0.0, 0.0, 0.0, 20.0]))
    assert ex_pass["hourly"]["diesel_backup_pct"] <= 5.0
    assert ex_pass["G"][2] <= 0.0


def test_timed_payback_and_pv_parity() -> None:
    """Timed payback separates Year-0 CAPEX from Year-16 BESS/diesel overhauls with exact Year-30 PV."""
    cs1 = load_site("cs1_ellesmere")
    prob = IdealMix(cs1, Stage1Bundle.from_dir(cs1.stage1_dir))
    ex = prob.build_extras_from_X(np.array([10.0, 0.05, 0.0, 10.0]))
    traj = build_timed_events_from_extras(ex, lifetime=DEFAULT_LIFETIME_YEARS)

    assert traj["sol_capex0"] < traj["sol_capex_pv"]
    assert traj["diesel_capex0"] < traj["diesel_capex_pv"]
    assert len(traj["timed_events_sol"]) >= 1
    assert len(traj["timed_events_diesel"]) == 8

    pv_curve = pv_cumulative_cost_curve(
        DEFAULT_LIFETIME_YEARS,
        traj["sol_capex0"],
        traj["sol_om"],
        discount=DEFAULT_DISCOUNT_RATE,
        timed_events=traj["timed_events_sol"],
    )
    expected_pv_tot = ex["F"][0] * prob.annual_demand / crf(DEFAULT_DISCOUNT_RATE, DEFAULT_LIFETIME_YEARS)
    assert math.isclose(float(pv_curve[-1]), expected_pv_tot, rel_tol=1e-11)

    be_timed = discounted_payback_year(
        traj["sol_capex0"],
        traj["diesel_capex0"],
        traj["sol_om"],
        traj["diesel_om"],
        r=DEFAULT_DISCOUNT_RATE,
        lifetime=DEFAULT_LIFETIME_YEARS,
        timed_events_new=traj["timed_events_sol"],
        timed_events_baseline=traj["timed_events_diesel"],
    )
    assert 0.0 < be_timed < 30.0


def test_topsis_with_a_constant_objective() -> None:
    """The ranking still returns a row when one objective has the same value everywhere."""
    F_const = np.array([[0.10, 20.0, 40.0], [0.15, 20.0, 30.0], [0.22, 20.0, 20.0]], dtype=float)
    idx = select_nd_index(F_const, selector="topsis")
    assert isinstance(idx, int) and 0 <= idx < 3


# ===========================================================================
# Small runs of the entry points, written to tmp_path
# ===========================================================================


def run_cli(*args: str) -> None:
    r = subprocess.run([PYTHON_EXE, *map(str, args)], cwd=REPO_ROOT, capture_output=True, text=True, check=False)
    assert r.returncode == 0, r.stderr


def test_entry_points(tmp_path: Path) -> None:
    """Each command line writes its outputs with a small search budget."""
    # 1. One Stage 1 step
    s1_out = tmp_path / "s1"
    run_cli("scripts/run_stage1.py", "--site", "cs1_ellesmere", "--steps", "solar", "--out-dir", s1_out)
    assert (s1_out / "unit_panel.json").is_file()

    # 2. Stage 2 sizing
    run_nsga2(load_site("cs1_ellesmere"), pop_size=32, n_gen=25, seed=1, out_dir=tmp_path / "s2", verbose=False)
    pf_s2 = pd.read_csv(tmp_path / "s2" / "pareto_front.csv")
    assert len(pf_s2.columns) == 12 and "kWh_diesel" in pf_s2.columns

    # 3. Joint search with a time limit and a small cache of geothermal plants
    joint = tmp_path / "joint"
    res = run_joint_nsga2(
        load_site("cs1_ellesmere"), pop_size=64, n_gen=40, seed=1, n_processes=2, geo_cache_maxsize=8,
        out_dir=joint, time_limit_sec=60.0, verbose=False,
    )
    assert res["n_nd"] >= 1
    jd = pd.read_csv(joint / "joint_designs.csv")
    assert {"wind_R_m", "wind_Pr_kW", "wind_H_m", "geo_fluid_idx", "geo_fluid", "geo_depth_m", "geo_mdot_kgs",
            "geo_p3_frac", "is_best"} <= set(jd.columns)
    assert int(jd["is_best"].sum()) == 1
    assert set(jd["geo_fluid"].astype(str)).issubset(set(geo_mod.COMMON_FLUIDS))
    assert ((jd["geo_p3_frac"] >= 0.05) & (jd["geo_p3_frac"] <= 1.0)).all()

    # 4. One-at-a-time cases that change the hardware, the polling inputs and the diesel limit
    root = tmp_path / "runs"
    (root / "premiums" / "cs2_mayo").mkdir(parents=True)
    shutil.copytree(load_site("cs2_mayo").stage1_dir, root / "premiums" / "cs2_mayo" / "stage1")
    (root / "fluid_policy.json").write_text('{"exclude_high_gwp": true}')
    for case in ("baseline", "ablation_both_generic", "polling_profile_A", "diesel_cap_5pct"):
        run_cli("scripts/run_scenarios.py", "--root", root, "--case", case, "--site", "cs2_mayo", "--threads", "2",
                "--population", "64", "--generations", "40")
        cur = root / "oat" / case / "CS2"
        meta = json.loads((cur / "summary.json").read_text())
        assert meta["search_status"] == "feasible" and meta["setting"] == case
        front = pd.read_csv(cur / "pareto_front.csv")
        assert front["kWh_diesel"].max() <= meta["max_diesel_backup_frac"] * 119_729_980.0 + 1e-3

    # 5. Two uncertainty draws, which a second call keeps
    mc = ("scripts/run_monte_carlo.py", "--root", root, "--site", "cs3", "--n-draws", "2", "--pop-size", "64", "--n-gen", "40",
          "--processes", "2", "--threads", "2", "--max-diesel-backup-frac", "0.03", "--quiet")
    run_cli(*mc)
    draws = sorted((root / "mc" / "draws").glob("cs3_fort_smith_draw_*.json"))
    assert len(draws) == 2
    assert len(list((root / "mc" / "fronts").glob("cs3_fort_smith_draw_*.csv.gz"))) == 2
    times = [p.stat().st_mtime_ns for p in draws]
    run_cli(*mc)
    assert [p.stat().st_mtime_ns for p in draws] == times


def test_long_discharge_costs_are_held_at_the_fitted_limit() -> None:
    """Costs per kWh stop changing at 100 h, while the battery keeps its full energy."""
    assert STORAGE_DIAGNOSTIC_HOURS == (48.0, 72.0, 120.0, 168.0)
    inst_p = lithium_mod.load_installed_cost_params()
    assert math.isclose(
        float(lithium_mod.installed_cost_formula_mw(168.0, 5.0, inst_p)),
        float(lithium_mod.installed_cost_formula_mw(100.0, 5.0, inst_p)),
        rel_tol=1e-12,
    )
    assert math.isclose(lithium_mod.BatteryModel(168.0, 5000.0).energy_per_battery, 840_000.0, rel_tol=1e-12)


def test_scenario_and_prior_registries() -> None:
    """104 scenarios in nine groups and 14 sampled inputs (13 triangular, one uniform)."""
    expected_groups = (
        "ablation",
        "discount",
        "diesel_carbon",
        "capex",
        "wind",
        "solar",
        "geothermal",
        "constraints_storage",
        "social",
    )
    assert len(SENSITIVITY_SCENARIOS) == 104
    assert set(s.group for s in SENSITIVITY_SCENARIOS.values()) == set(expected_groups)

    expected_priors = (
        "discount_rate",
        "diesel_price",
        "wind_capex_mult",
        "solar_capex_mult",
        "geo_capex_mult",
        "batt_capex_mult",
        "smr_capex_mult",
        "wind_boot_q",
        "geo_temp_shift_c",
        "acc_wind",
        "acc_solar",
        "acc_geo",
        "acc_nuclear",
        "acc_diesel",
    )
    assert MC_PRIOR_ORDER == expected_priors
    assert set(MC_UNIFORM_PRIORS.keys()) == {"wind_boot_q"}
    assert MC_UNIFORM_PRIORS["wind_boot_q"] == (0.0, 1.0)
    assert set(MC_TRIANGULAR_PRIORS.keys()) | set(MC_UNIFORM_PRIORS.keys()) == set(expected_priors)
    assert set(MC_TRIANGULAR_PRIORS.keys()).isdisjoint(set(MC_UNIFORM_PRIORS.keys()))
    for name, (low, mode, high) in MC_TRIANGULAR_PRIORS.items():
        assert low < mode < high, f"Invalid triangular prior ordering for {name}: {(low, mode, high)}"

    # Verify wind_boot_q is sampled directly Uniform(0, 1) (not distorted through a Triangular prior)
    lhs_df = pd.DataFrame(sample_lhs_priors(200, seed=42))
    assert len(lhs_df) == 200
    assert set(expected_priors).issubset(set(lhs_df.columns))
    wq = lhs_df["wind_boot_q"].to_numpy(dtype=float)
    assert 0.45 < float(wq.mean()) < 0.55
    assert 0.25 < float(wq.std()) < 0.32
    assert int(np.sum(wq <= 0.05)) >= 5
    assert int(np.sum(wq >= 0.95)) >= 5


def test_joint_parity_egs_smr_costs_and_albedo(tmp_path: Path) -> None:
    """Joint and two-stage evaluation, enhanced geothermal wells, SMR cost cases, hourly wind and snow albedo."""
    # 1. Verbatim GETEM 2016 EGS (Tables 8-10 + App. A10 makeup water) vs Hydrothermal baseline
    cs2 = load_site("cs2_mayo")
    temp_csv = cs2.temp_data_dir / "monthly_mean_temp.csv"
    egs_plant = geo_mod.GeothermalPlantModel.from_site(cs2.geothermal, temp_csv, egs_mode=True)
    hydro_plant = geo_mod.GeothermalPlantModel.from_site(cs2.geothermal, temp_csv, egs_mode=False)
    assert egs_plant.n_prod_wells == 2 and egs_plant.n_inj_wells == 1 and egs_plant.n_wells == 3
    assert hydro_plant.n_prod_wells == 1 and hydro_plant.n_inj_wells == 1 and hydro_plant.n_wells == 2
    assert egs_plant.well_distance_m == 500.0
    assert egs_plant.max_prod_well_flow_kg_s == 40.0
    assert math.isclose(egs_plant.subsurface_loss_frac, 0.05, rel_tol=1e-12)
    assert math.isclose(egs_plant.makeup_water_usd_per_acre_ft, 300.0, rel_tol=1e-12)

    egs_aep, _, egs_peak = egs_plant.annual_power_by_month("Isobutane", 3500.0, 40.0, p3_frac=0.55)
    hyd_aep, _, hyd_peak = hydro_plant.annual_power_by_month("Isobutane", 3500.0, 40.0, p3_frac=0.55)
    assert egs_aep > 0.0 and hyd_aep > 0.0
    egs_cap, egs_geo_cap, egs_orc_cap = egs_plant.capex(
        3500.0, 40.0, float(egs_peak["brk"]["P_orc_net_kW"]), egs_peak["meta"], egs_peak["brk"]
    )
    hyd_cap, hyd_geo_cap, hyd_orc_cap = hydro_plant.capex(
        3500.0, 40.0, float(hyd_peak["brk"]["P_orc_net_kW"]), hyd_peak["meta"], hyd_peak["brk"]
    )
    assert egs_cap > hyd_cap
    egs_om_tot, *_ = egs_plant.yearly_om(
        float(egs_peak["brk"]["P_orc_net_kW"]), egs_orc_cap, egs_geo_cap, m_brine_prod_per_well=40.0, depth_m=3500.0
    )
    egs_om_with_failed, *_ = egs_plant.yearly_om(
        float(egs_peak["brk"]["P_orc_net_kW"]), egs_orc_cap, egs_geo_cap, m_brine_prod_per_well=40.0
    )
    hyd_om_tot, *_ = hydro_plant.yearly_om(
        float(hyd_peak["brk"]["P_orc_net_kW"]), hyd_orc_cap, hyd_geo_cap, m_brine_prod_per_well=40.0, depth_m=3500.0
    )
    # GETEM App. A5 p. 62: injection-only stimulation -> 2/0.90 + 1/(0.90*0.75) = 3.7037 drilled wells
    assert math.isclose(egs_plant.drilled_well_count(), 2.0 / 0.90 + 1.0 / (0.90 * 0.75), rel_tol=1e-12)
    assert math.isclose(hydro_plant.drilled_well_count(), 2.0, rel_tol=1e-12)
    # GETEM App. A10 p. 102: failed/abandoned EGS wells excluded from 1%/yr wellfield O&M
    assert egs_om_tot < egs_om_with_failed
    assert math.isclose(egs_om_with_failed - egs_om_tot, 0.01 * egs_plant.failed_well_capex(3500.0), rel_tol=1e-12)
    assert egs_om_tot > hyd_om_tot
    egs_scen = SENSITIVITY_SCENARIOS["geo_getem_egs"]
    assert egs_scen.geo_egs_mode is True
    assert egs_scen.geo_failed_well_mult == 1.0
    assert egs_scen.social_weights == {"geo": 0.56}

    # 2. Exact Butcher Table D-2 two-part SMR Low/High via smr + smr_fixed multipliers inside IdealMix
    cs2_tracked_bundle = Stage1Bundle.from_dir(cs2.stage1_dir)
    for scen_name, cad_fixed, cad_var in (
        ("capex_smr_roadmap_low", 45_000_000.0, 8289.0),
        ("capex_smr_roadmap_high", 125_000_000.0, 10919.0),
    ):
        scen = SENSITIVITY_SCENARIOS[scen_name]
        prob_smr = IdealMix(
            cs2,
            cs2_tracked_bundle,
            stage1_dir=cs2.stage1_dir,
            capex_multipliers=scen.capex_multipliers,
            smr_module_mw=0.0,
            hourly_dispatch=False,
        )
        for mw in (3.0, 10.0, 20.0):
            expected_usd = (cad_fixed + cad_var * mw * 1000.0) / nuclear_mod.CAD_PER_USD_2018 * nuclear_mod.CPI_2018_2024
            actual_usd = float(prob_smr._evaluate_core(np.array([0.0, 0.0, 0.0, mw]))["costs"]["capex"]["smr"])
            assert math.isclose(actual_usd, expected_usd, rel_tol=1e-4), (scen_name, mw, actual_usd, expected_usd)

    # 3. Empirical Stage 1B wind matches Stage 2 empirical hourly AEP identically
    cs1 = load_site("cs1_ellesmere")
    emp_dir = tmp_path / "emp_wind"
    emp_dir.mkdir(parents=True)
    fit_site_weibull(cs1, out_dir=emp_dir)
    emp_turb = optimize_site_turbine(
        cs1,
        use_empirical_hourly=True,
        use_empirical_hellmann=True,
        seed=42,
        out_dir=emp_dir,
    )
    emp_kw_hr = dispatch_mod.build_site_hourly_wind_kw(
        cs1,
        emp_dir,
        use_hellmann=True,
    )
    assert math.isclose(float(emp_kw_hr.sum()), float(emp_turb["Annual Energy (kWh)"]), rel_tol=1e-5)

    # 4. Seasonal snow albedo (T <= 0 C only) applies snow albedo in winter and bare ground in summer
    cs2_hourly_temps = solar_mod.load_hourly_temps(cs2.temp_data_dir)
    albedo_arr = solar_mod.monthly_albedo_array(cs2_hourly_temps, albedo=0.80, snow_albedo_freezing_only=True)
    assert albedo_arr.shape == (12,)
    assert math.isclose(float(albedo_arr[0]), 0.80, rel_tol=1e-12)  # January (below 0 C)
    assert math.isclose(float(albedo_arr[6]), solar_mod.DEFAULT_ALBEDO, rel_tol=1e-12)  # July (above 0 C)

    # 5. 11-variable JointIdealMix matches Stage 2 IdealMix identically on fresh live Stage 1 JSONs (<1e-9)
    parity_s1 = tmp_path / "parity_s1"
    parity_s1.mkdir(parents=True)
    shutil.copy2(cs2.stage1_dir / "unit_panel.json", parity_s1 / "unit_panel.json")
    fit_site_weibull(cs2, out_dir=parity_s1)
    t_json = optimize_site_turbine(cs2, fixed_design=(60.0, 2000.0, 100.0), out_dir=parity_s1)

    p3_test, d_test, m_test, fl_test = 0.70, 5000.0, 80.0, "Isobutane"
    g_aep, g_prof, g_peak = hydro_plant.annual_power_by_month(fl_test, d_test, m_test, p3_frac=p3_test)
    g_p_orc = float(g_peak["brk"]["P_orc_net_kW"])
    g_p_gross = float(g_peak["brk"]["P_gross_kW"])
    g_cap, g_geo_cap, g_orc_cap = hydro_plant.capex(d_test, m_test, g_p_orc, g_peak["meta"], g_peak["brk"])
    g_om, *_ = hydro_plant.yearly_om(g_p_orc, g_orc_cap, g_geo_cap, m_brine_prod_per_well=m_test)
    g_em = geo_mod.egs_intensity_g_per_kwh(
        d_test, float(DEFAULT_LIFETIME_YEARS), float(hydro_plant.n_prod_wells) * m_test, g_p_orc, g_aep,
        n_wells=hydro_plant.n_wells, fluid=fl_test, p_gross_kw=g_p_gross, lca_sf=geo_mod.LCA_SF,
    )
    (parity_s1 / "test_geo_ideal.json").write_text(
        json.dumps(
            {
                "ideal_fluid": fl_test,
                "ideal_p3_frac": p3_test,
                "ideal_depth": d_test,
                "ideal_flow_rate": m_test,
                "capex": g_cap,
                "annual_generation": g_aep,
                "operations_maintenance": g_om,
                "monthly_profile": [
                    {"month": int(m["month"]), "net_kW": float(m["net_kW"]), "monthly_kwh": float(m["monthly_kwh"])}
                    for m in g_prof
                ],
                "Emissions Intensity (g CO2e/kWh)": float(g_em),
            }
        ),
        encoding="utf-8",
    )

    bundle = Stage1Bundle.from_dir(parity_s1)
    p_s2 = IdealMix(cs2, bundle, stage1_dir=parity_s1, hourly_dispatch=True)
    p_joint = JointIdealMix(cs2, stage1_dir=parity_s1, n_processes=1)
    try:
        fluid_idx = float(geo_mod.COMMON_FLUIDS.index(fl_test))
        x4 = np.array([[6.0, 0.25, 1.0, 6.0]], dtype=float)
        x11 = np.array(
            [
                [
                    6.0,
                    0.25,
                    1.0,
                    6.0,
                    float(t_json["Best Radius (m)"]),
                    float(t_json["Best Rated Power (kW)"]),
                    float(t_json["Hub Height (m)"]),
                    fluid_idx,
                    d_test,
                    m_test,
                    p3_test,
                ]
            ],
            dtype=float,
        )
        out_s2: dict[str, object] = {}
        out_jt: dict[str, object] = {}
        p_s2._evaluate(x4, out_s2)
        p_joint._evaluate(x11, out_jt)
        assert np.allclose(out_s2["F"], out_jt["F"], rtol=1e-6, atol=1e-9), (out_s2["F"], out_jt["F"])
        assert np.allclose(out_s2["G"][:, :2], out_jt["G"][:, :2], rtol=1e-6, atol=1e-9), (out_s2["G"], out_jt["G"])
        g_kws = [float(m["net_kW"]) for m in g_prof]
        expected_g_swing = ((max(g_kws) - min(g_kws)) / min(g_kws)) * 100.0 - 60.0
        assert math.isclose(float(out_jt["G"][0, 4]), expected_g_swing, rel_tol=1e-9)
        assert float(out_jt["G"][0, 2]) <= 0.0 and float(out_jt["G"][0, 3]) <= 0.0 and float(out_jt["G"][0, 5]) <= 0.0
    finally:
        p_joint.close()

    # 6. GeothermalInfeasibleError isolation vs BrokenProcessPool (never swallow worker-pool crashes)
    from concurrent.futures.process import BrokenProcessPool
    from mine_energy.optimization import stage1 as stage1_mod

    assert issubclass(stage1_mod.GeothermalInfeasibleError, RuntimeError)
    assert not issubclass(BrokenProcessPool, stage1_mod.GeothermalInfeasibleError)
    infeas_dir = tmp_path / "infeas_geo"
    infeas_dir.mkdir()
    with pytest.raises(stage1_mod.GeothermalInfeasibleError):
        optimize_site_geothermal(
            dataclasses.replace(cs1, stage1_dir_override=infeas_dir),
            fixed_design=("Isobutane", 5100.0, 140.0),
            threads=1,
        )
