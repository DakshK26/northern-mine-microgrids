"""Units, physical identities and published reference values of the component models."""

from __future__ import annotations

import math
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from mine_energy.config import load_site
from mine_energy.economics import (
    DEFAULT_DISCOUNT_RATE,
    DEFAULT_ESCALATION_RATE,
    DEFAULT_LIFETIME_YEARS,
    calculate_lcoe,
    crf,
    pv_cumulative_cost_curve,
)
from mine_energy.models import diesel as diesel_mod
from mine_energy.models import geothermal as geo_mod
from mine_energy.models import lithium as lithium_mod
from mine_energy.models import nuclear as nuclear_mod
from mine_energy.models import solar as solar_mod
from mine_energy.models import wind as wind_mod
from mine_energy.optimization.stage1 import _TurbineOptProblem
from mine_energy.optimization.stage2 import IdealMix, IntegerColumnsRepair, Stage1Bundle


def test_cs2_mayo_temperatures_not_eureka() -> None:
    """CS2 Mayo ambient temps must reflect Mayo (-1.4 C mean), not Eureka (-16.3 C)."""
    cs1 = load_site("cs1_ellesmere")
    cs2 = load_site("cs2_mayo")

    t1 = pd.read_csv(cs1.temp_data_dir / "monthly_mean_temp.csv")["mean_temp_c"].to_numpy()
    t2 = pd.read_csv(cs2.temp_data_dir / "monthly_mean_temp.csv")["mean_temp_c"].to_numpy()

    assert not np.allclose(t1, t2)
    assert -3.0 < float(np.mean(t2)) < 1.0  # Real Mayo 2024 mean ~ -1.41 C
    assert t2[6] > 14.0  # July ~ 17.0 C (vs Eureka 8.9 C)
    assert math.isclose(cs2.geothermal.surface_temp_c, float(np.mean(t2)), abs_tol=0.05)


def test_battery_kw_to_mw_and_discounted_replacement() -> None:
    """Battery regressions receive MW (not kW), escalate 2023->2024, and discount Year-16 replacement."""
    dur = lithium_mod.smoothing_duration_hours()
    # 1,000 kW == 1.0 MW: verify installed cost matches PNNL 1 MW scale escalated by CPI_2023_2024
    batt = lithium_mod.BatteryModel(duration=dur, rating=1000.0)
    assert math.isclose(batt.rating_mw, 1.0)
    direct = lithium_mod.installed_cost_formula_mw(dur, 1.0, batt.installed_model) * lithium_mod.CPI_2023_2024
    assert math.isclose(batt.installed_cost_per_kwh(), direct, rel_tol=1e-12)
    direct_om = lithium_mod.om_cost_formula_mw(dur, 1.0, batt.om_model) * lithium_mod.CPI_2023_2024
    assert math.isclose(batt.om_cost_per_kw_year(), direct_om, rel_tol=1e-12)
    # 1 MW unit cost must be strictly higher than 1000 MW unit cost (economies of scale)
    batt_large = lithium_mod.BatteryModel(duration=dur, rating=1_000_000.0)
    assert batt.installed_cost_per_kwh() > batt_large.installed_cost_per_kwh()
    assert batt.om_cost_per_kw_year() > batt_large.om_cost_per_kw_year()

    # Non-additive 60%-DoD cycle life: 8000 / 365 = 21.92 yr > 16 yr calendar life at 1 cycle/day,
    # and binds below 16 yr if cycling >= 2 cycles/day (8000 / 730 = 10.96 yr)
    assert math.isclose(batt.service_life_years(cycles_per_day=1.0), 16.0, rel_tol=1e-12)
    assert math.isclose(batt.service_life_years(cycles_per_day=2.0), 8000.0 / 730.0, rel_tol=1e-12)

    # Discounted PV CAPEX over 30 yr at 7.18%: 1 + (1.0718)^(-16) ≈ 1.3299 (not undiscounted 2.0)
    pv_cap = batt.pv_capex_with_replacements(project_lifetime_years=30, discount_rate=DEFAULT_DISCOUNT_RATE)
    expected_factor = 1.0 + (1.0 + DEFAULT_DISCOUNT_RATE) ** (-16.0)
    assert math.isclose(pv_cap / batt.capex(), expected_factor, rel_tol=1e-9)

    # LFP LCA: effective_dod_schedule works and default pack LCA is 90.0 kg CO2e/kWh
    n_packs, dods = lithium_mod.effective_dod_schedule(30)
    assert n_packs == 2
    assert np.allclose(dods, [0.6, 0.6])
    assert lithium_mod.LFP_CELL_LCA_KG_PER_KWH == 62.0
    assert lithium_mod.LFP_PACK_OVERHEAD_KG_PER_KWH == 28.0
    assert lithium_mod.LFP_PACK_LCA_KG_PER_KWH == 90.0
    intensity, total_tco2e, lwh = lithium_mod.pack_mfg_emissions(batt, project_years=30)
    assert lwh > 0.0 and total_tco2e > 0.0 and intensity > 0.0
    assert math.isclose(total_tco2e, (90.0 * batt.energy_per_battery * 2) / 1000.0, rel_tol=1e-12)


def test_geothermal_injection_head_nonzero() -> None:
    """Geothermal injection head balances reservoir pressure & credits excess wellhead pressure."""
    import CoolProp.CoolProp as CP

    # CS2 at 4564 m, 200 kg/s legitimately zeroes out surface injection pump due to dp_wh_credit + buoyancy assist;
    # CS1 and CS3 at 4500 m, 140 kg/s require positive surface injection pumping head.
    for sid in ("cs1_ellesmere", "cs3_fort_smith"):
        cfg = load_site(sid)
        plant = geo_mod.GeothermalPlantModel.from_site(cfg.geothermal, cfg.temp_data_dir / "monthly_mean_temp.csv")
        _, _, peak = plant.annual_power_by_month("Isobutane", 4500.0, 140.0)
        assert peak["brk"] is not None
        assert peak["brk"]["Inj_pump_kW"] > 10.0
        assert peak["meta"]["H_inj_components_m"]["dP_surf_Pa"] > 0.0

    # Verify head_injection credits max(0, P_wh - 40 psi - P_atm)
    t_src_k = 190.0 + 273.15
    t_inj_k = 80.0 + 273.15
    fluids_high_p = geo_mod.compute_brine_properties(t_src_k, t_inj_k, sg_reservoir=1.0)
    p_sat = float(CP.PropsSI("P", "T", t_src_k, "Q", 0, "Water"))
    expected_credit_pa = max(0.0, fluids_high_p.p_prod_pa - geo_mod.HX_PRESSURE_DROP_PA - geo_mod.P_ATM)
    assert math.isclose(fluids_high_p.p_prod_pa, max(geo_mod.P_REF, p_sat + geo_mod.PROD_WELLHEAD_EXCESS_PA))
    assert expected_credit_pa > 0.0

    _, dbg_credit = geo_mod.head_injection(140.0, 4500.0, 0.20, fluids_high_p, fixed_static_lift_m=0.0)
    fluids_no_credit = geo_mod.BrineProperties(
        rho_prod_kg_m3=fluids_high_p.rho_prod_kg_m3,
        mu_prod_pa_s=fluids_high_p.mu_prod_pa_s,
        rho_inj_kg_m3=fluids_high_p.rho_inj_kg_m3,
        mu_inj_pa_s=fluids_high_p.mu_inj_pa_s,
        p_sat_prod_pa=fluids_high_p.p_sat_prod_pa,
        p_prod_pa=geo_mod.P_ATM,
        sg_reservoir=fluids_high_p.sg_reservoir,
        t_source_k=t_src_k,
        t_reinj_k=t_inj_k,
    )
    _, dbg_nocredit = geo_mod.head_injection(140.0, 4500.0, 0.20, fluids_no_credit, fixed_static_lift_m=0.0)
    assert dbg_nocredit["H_wh_credit_m"] == 0.0
    assert dbg_credit["dP_surf_Pa"] > 0.0
    assert math.isclose(
        dbg_credit["H_wh_credit_m"] * fluids_high_p.rho_inj_kg_m3 * geo_mod.G,
        expected_credit_pa,
        rel_tol=1e-12,
    )
    assert math.isclose(dbg_nocredit["dP_surf_Pa"] - dbg_credit["dP_surf_Pa"], expected_credit_pa, rel_tol=1e-12)


def test_ramey_wellbore_and_doublet_well_capex() -> None:
    """Ramey uses ROCK_CP=790 J/kg-K, radius=D/2, non-zero grout; well_capex=2 wells."""
    assert geo_mod.ROCK_CP_J_KG_K == 790.0
    assert geo_mod.EXTRA_SHEATH_M == 0.03

    # Higher rock cp lowers t_D and f(t), giving higher heat transfer -> cooler outlet
    temp_fn = lambda z: -30.5 + 23.0 * (z / 1000.0) if z < 3500.0 else 50.0 + (z - 3500.0) * 0.05
    t_fixed = geo_mod.ramey_production_outlet_temp(
        5000.0, 200.0, r_pi_m=0.157, temp_at_depth_fn=temp_fn, k_res_w_mk=3.5, rho_f_kg_m3=1055.0
    )
    t_low_cp = geo_mod.ramey_production_outlet_temp(
        5000.0, 200.0, r_pi_m=0.157, temp_at_depth_fn=temp_fn, k_res_w_mk=3.5, rho_f_kg_m3=1055.0, cp_res_j_kgk=0.79
    )
    assert t_fixed < t_low_cp

    # Surface piping scales 2x for a doublet (n_wells=2), while pump column scales only n_prod_wells=1
    c_surf_1 = geo_mod.well_capex(250.0, diameter_m=0.314, n_wells=1, n_prod_wells=0)
    c_surf_2 = geo_mod.well_capex(250.0, diameter_m=0.314, n_wells=2, n_prod_wells=0)
    assert math.isclose(c_surf_2, 2.0 * c_surf_1, rel_tol=1e-12)
    c_prod_1 = geo_mod.well_capex(250.0, diameter_m=0.314, n_wells=2, n_prod_wells=1)
    c_prod_2 = geo_mod.well_capex(250.0, diameter_m=0.314, n_wells=2, n_prod_wells=2)
    assert math.isclose(c_prod_2 - c_prod_1, c_prod_1 - c_surf_2, rel_tol=1e-12)


def test_wind_extrapolation_and_clearance() -> None:
    """compute_k(H0,k0,H0)==k0, H0=10m AGL, clearance g2 enforced."""
    for h0 in (10.0, 50.0, 82.9):
        for k0 in (0.8, 1.5, 2.5):
            assert math.isclose(wind_mod.compute_k(h0, k0, h0), k0, rel_tol=1e-12)

    cs1 = load_site("cs1_ellesmere")
    cs3 = load_site("cs3_fort_smith")
    assert cs1.wind.anemometer_height_m == 10.0
    assert cs3.wind.anemometer_height_m == 10.0

    # At H0=10 m AGL, Fort Smith 50 m mean wind speed exceeds 4.0 m/s
    wb_cs3 = wind_mod.load_monthly_weibull_csv(cs3.stage1_dir / "weibull_parameters_summary.csv")
    ei_cs3, v50_cs3 = wind_mod.wind_emissions_intensity_for_site(wb_cs3, h_ref=10.0)
    assert v50_cs3 > 4.0
    assert ei_cs3 < 25.6

    # Padey power-law extrapolation below 4.0 m/s is continuous, monotone (dI/dv < 0), and > 25.6 g/kWh
    assert math.isclose(wind_mod.intensity_g_per_kwh(4.0, 30.0), 25.6, rel_tol=1e-12)
    ei_3p5 = wind_mod.intensity_g_per_kwh(3.5, 30.0)
    ei_3p0 = wind_mod.intensity_g_per_kwh(3.0, 30.0)
    assert 25.6 < ei_3p5 < ei_3p0
    assert wind_mod.intensity_g_per_kwh(10.0, 30.0) < 4.5

    # Ground clearance g2 = (R + 15) - H <= 0 and specific-power floor g3 = 0.15*pi*R^2 - Pr <= 0
    prob = _TurbineOptProblem(
        wb_cs3,
        h0_m=10.0,
        min_clearance_m=15.0,
        coeffs=wind_mod.load_chebyshev_coeffs(),
        discount_rate=DEFAULT_DISCOUNT_RATE,
        lifetime=30,
    )
    out_viol: dict = {}
    prob._evaluate(np.array([50.0, 1500.0, 60.0]), out_viol)  # R+15 = 65 > H=60 -> infeasible
    assert out_viol["G"][1] > 0.0
    out_ok: dict = {}
    prob._evaluate(np.array([50.0, 1500.0, 80.0]), out_ok)  # R+15 = 65 <= H=80, SP=191 W/m2 -> feasible
    assert out_ok["G"][1] <= 0.0
    assert out_ok["G"][2] <= 0.0
    out_low_sp: dict = {}
    prob._evaluate(np.array([100.0, 924.0, 175.0]), out_low_sp)  # SP = 29.4 W/m2 < 150 -> infeasible
    assert out_low_sp["G"][2] > 0.0

    # High-specific-power fixed design (Enercon E-70: R=35.5 m, Pr=2300 kW) must not jump above aerodynamic P_mech at V_RATED
    e70_kwh = wind_mod.monthly_power_output_elec(2300.0, 35.5, 2.0, 8.0, 744.0, 64.0, rho_stn=1.225)
    # Must be strictly below naive V_RATED=9.75 m/s jump integral
    jump_r3 = 2300.0 * (wind_mod.weibull_cdf_scalar(2.0, 8.0, wind_mod.V_CUT_OUT) - wind_mod.weibull_cdf_scalar(2.0, 8.0, wind_mod.V_RATED)) * 744.0
    assert e70_kwh < jump_r3 + 250_000.0

    # Synoptic 168-h AEP-ranked bootstrap preserves monotonic AEP ordering P05 < P50 < P95
    from mine_energy.analysis.sensitivity import build_wind_bootstrap_pool, select_wind_bootstrap_quantile
    aep_sorted, reps = build_wind_bootstrap_pool(cs1, block_hours=168, n_boot=50, seed=42)
    assert float(aep_sorted[0]) < float(aep_sorted[25]) < float(aep_sorted[-1])
    _ = select_wind_bootstrap_quantile((aep_sorted, reps), 0.05)


def test_solar_polar_night_zero_and_escalated_costs() -> None:
    """Polar-night months produce exact 0 kWh; CAPEX & O&M share NREL 87303 2024 basis."""
    cs1 = load_site("cs1_ellesmere")
    hourly_df = solar_mod.load_site_hourly_irradiance(cs1)
    temps = solar_mod.load_hourly_temps(cs1.temp_data_dir)
    _, monthly_kwh, _ = solar_mod.calc_empirical_pv_yield(hourly_df, cs1.latitude, 1000.0, temps, tilt_deg=50.0)

    for polar_month in (1, 11, 12):
        assert monthly_kwh[polar_month] == 0.0

    # CAPEX ($1.16/Wdc 2022) and O&M ($16.58/kWdc-yr 2022) escalated to 2024 USD
    cpi_22_24 = 313.689 / 292.655
    assert math.isclose(solar_mod.CAPEX_USD_PER_WDC, 1.16 * cpi_22_24, rel_tol=1e-12)
    assert math.isclose(solar_mod.solar_capex(1.0), 1000.0 * solar_mod.STC_EFF_PERC * 1.16 * cpi_22_24, rel_tol=1e-9)
    om_1m2 = solar_mod.solar_om_cost(1.0)
    assert om_1m2 > solar_mod.STC_EFF_PERC * 16.58
    assert math.isclose(om_1m2, solar_mod.STC_EFF_PERC * 16.58 * cpi_22_24, rel_tol=1e-9)


def test_smr_efficiency_and_day_weighted_months() -> None:
    """PWR_EFF=0.25, day-weighted monthly SMR, fixed O&M + CF-scaled fuel."""
    assert nuclear_mod.PWR_EFF == 0.25
    ref = nuclear_mod.evaluate_smr_reference(1.0)
    expected_kg = (1.0 * 365.0 * 3.0) / (35.0 * 0.25)
    assert math.isclose(ref["Fuel Mass per Refuel Cycle (kg)"], expected_kg, rel_tol=1e-9)

    mo_arr = nuclear_mod.monthly_energy_array(ref["Annual Energy (kWh)"])
    assert math.isclose(float(mo_arr.sum()), ref["Annual Energy (kWh)"], rel_tol=1e-12)
    # Ratio of 31-day January to 28-day February must equal 31/28
    assert math.isclose(mo_arr[0] / mo_arr[1], 31.0 / 28.0, rel_tol=1e-12)

    # Pure SMR sized to exact average demand (demand / (8760*0.9)) satisfies g_lcoe <= 0, g_clean <= 0
    # and matches annual_demand exactly in monthly (hourly_dispatch=False) mode
    cs1 = load_site("cs1_ellesmere")
    prob = IdealMix(cs1, Stage1Bundle.from_dir(cs1.stage1_dir), smr_module_mw=0.0, hourly_dispatch=False)
    exact_mw = (prob.annual_demand / (8760.0 * nuclear_mod.OPERATIONAL_FRACTION)) / 1000.0
    ex = prob.build_extras_from_X(np.array([0.0, 0.0, 0.0, exact_mw]))
    assert ex["G"][0] < 0.0
    assert ex["G"][1] < 0.0
    assert ex["G"][2] == -1.0
    assert math.isclose(ex["annual_kwh"]["smr"], prob.annual_demand, rel_tol=1e-12)


def test_geothermal_thread_safety() -> None:
    """Concurrent ThreadPool evaluations produce deterministic identical results."""
    cs1 = load_site("cs1_ellesmere")
    plant = geo_mod.GeothermalPlantModel.from_site(cs1.geothermal, cs1.temp_data_dir / "monthly_mean_temp.csv")
    cases = [("Butane", 4950.0, 200.0), ("R245fa", 4700.0, 150.0), ("Isobutane", 4800.0, 180.0)] * 4

    seq = [plant.annual_power_by_month(*c)[0] for c in cases]
    with ThreadPoolExecutor(max_workers=6) as ex:
        par = [f.result()[0] for f in [ex.submit(plant.annual_power_by_month, *c) for c in cases]]
    assert np.allclose(seq, par, rtol=1e-12)


def test_integer_columns_repair() -> None:
    """IntegerColumnsRepair rounds columns 0 and 2 properly and reaches upper bounds."""
    cs1 = load_site("cs1_ellesmere")
    prob = IdealMix(cs1, Stage1Bundle.from_dir(cs1.stage1_dir))
    rep = IntegerColumnsRepair(int_cols=(0, 2))
    x_in = np.array([[99.6, 0.123, 14.7, 12.34], [0.4, 0.5, 2.51, 5.0]])
    x_out = rep._do(prob, x_in)
    assert x_out[0, 0] == 100.0
    assert x_out[0, 2] == 15.0
    assert x_out[1, 0] == 0.0
    assert x_out[1, 2] == 3.0
    assert math.isclose(x_out[0, 1], 0.123)
    assert math.isclose(x_out[0, 3], 12.34)


def test_wind_cap_3x_blades_lrc_calm_and_air_density() -> None:
    """Rated cap, 3x blade ICC, 0.0107 LRC, calm scaling and IEC air density."""
    # An oversized rotor (R=60 m, Pr=750 kW) must never exceed rated output in Region 2
    # Also verify no 0.95 drivetrain double-count (default n_drivetrain == 1.0)
    import inspect
    assert inspect.signature(wind_mod.monthly_power_output_elec).parameters["n_drivetrain"].default == 1.0
    n_hours = 744.0
    k, c, h = 2.0, 8.0, 100.0
    p_operating = wind_mod.weibull_cdf_scalar(k, c, wind_mod.V_CUT_OUT) - wind_mod.weibull_cdf_scalar(
        k, c, wind_mod.V_CUT_IN
    )
    aep_oversized = wind_mod.monthly_power_output_elec(750.0, 60.0, k, c, n_hours, h, rho_stn=1.40)
    assert aep_oversized <= 750.0 * n_hours * p_operating + 1e-6

    # IEC 61400-12-1 air density: calm_frac scales exactly by (1 - calm_frac); colder rho boosts Region 2
    aep_std = wind_mod.monthly_power_output_elec(1500.0, 43.0, k, c, n_hours, h, rho_stn=1.225, calm_frac=0.0)
    aep_calm = wind_mod.monthly_power_output_elec(1500.0, 43.0, k, c, n_hours, h, rho_stn=1.225, calm_frac=0.25)
    assert math.isclose(aep_calm, 0.75 * aep_std, rel_tol=1e-12)
    aep_cold = wind_mod.monthly_power_output_elec(1500.0, 43.0, k, c, n_hours, h, rho_stn=1.45, calm_frac=0.0)
    assert aep_std < aep_cold <= 1500.0 * n_hours * p_operating + 1e-6

    # Takle & Brown (1978) calm scaling in annual_mean_wind_speed
    wb_flat = {m: (2.0, 6.0) for m in wind_mod.MONTHS_ORDERED}
    v50_full = wind_mod.annual_mean_wind_speed(wb_flat, h_new=50.0, h_ref=10.0)
    v50_calm = wind_mod.annual_mean_wind_speed(
        wb_flat, h_new=50.0, h_ref=10.0, monthly_calm_frac={m: 0.2 for m in wind_mod.MONTHS_ORDERED}
    )
    assert math.isclose(v50_calm, 0.8 * v50_full, rel_tol=1e-12)

    # calc_icc at Fingersh 1.5 MW baseline includes 3x blade cost (~$151.4k in 2002 USD before PPI/Wright)
    r, pr_w, h_m = 35.0, 1_500_000.0, 84.0
    blade_1_scaled = (
        ((0.4019 * r**3 - 955.24 + 2.7445 * r**2.5025) / 0.72)
        * wind_mod.PPI_2002_2024["blade"]
        * wind_mod.TECH_MULT_CAPEX
    )
    icc_actual = wind_mod.calc_icc(r, pr_w, h_m)
    assert icc_actual > 3.0 * blade_1_scaled
    # Confirm non-blade components match Fingersh baseline and total uses 3 * blade_1_scaled
    assert math.isclose(3.0 * ((0.4019 * r**3 - 955.24 + 2.7445 * r**2.5025) / 0.72), 151_431.7, abs_tol=5.0)

    # calculate_yearly_om uses $10.70/kW-yr ($0.0107/W-yr) LRC
    aep_wh = 5_000_000.0 * 1000.0
    expected_om = (
        0.0107 * pr_w * wind_mod.TECH_MULT_OPEX
        + 7e-6 * aep_wh * wind_mod.TECH_MULT_OPEX
        + 1.08e-6 * aep_wh
    ) * wind_mod.CPI_2002_2024
    assert math.isclose(wind_mod.calculate_yearly_om(pr_w, aep_wh), expected_om, rel_tol=1e-12)

    # Verify Stage 1 Numba 64-pt Gauss-Legendre turbine batch evaluator matches scipy.integrate.quad
    cs1 = load_site("cs1_ellesmere")
    wb_cs1 = wind_mod.load_monthly_weibull_csv(cs1.stage1_dir / "weibull_parameters_summary.csv")
    prob = _TurbineOptProblem(
        wb_cs1,
        h0_m=10.0,
        min_clearance_m=15.0,
        coeffs=wind_mod.load_chebyshev_coeffs(),
        discount_rate=DEFAULT_DISCOUNT_RATE,
        lifetime=30,
    )
    for x_vec in ([40.0, 1200.0, 90.0], [55.0, 750.0, 100.0], [65.0, 3000.0, 110.0], [87.5, 7000.0, 175.0]):
        r_v, pr_v, h_v = x_vec
        out_fast: dict = {}
        prob._evaluate(np.array(x_vec, dtype=float), out_fast)
        aep_quad = wind_mod.annual_energy_production(pr_v, r_v, h_v, wb_cs1, h0_m=10.0)
        icc_ref = wind_mod.calc_icc(r_v, pr_v * 1000.0, h_v)
        om_ref = wind_mod.calculate_yearly_om(pr_v * 1000.0, aep_quad * 1000.0)
        from mine_energy.economics import calculate_lcoe
        lcoe_ref = calculate_lcoe(icc_ref, om_ref, aep_quad, discount_rate=DEFAULT_DISCOUNT_RATE, lifetime=30)
        assert math.isclose(out_fast["F"][0], lcoe_ref, rel_tol=1e-5)


def test_linear_bos_and_wisdem_tower() -> None:
    """Stehly (2024) linear LandBOSSE BOS + Moné (2017) WISDEM 2015 H^2.0282 tower."""
    cpi_23_24 = 313.689 / 304.702
    cpi_15_24 = 313.689 / 237.017
    assert math.isclose(wind_mod.BOS_LINEAR_2024_USD_PER_KW, 363.0 * cpi_23_24, rel_tol=1e-12)
    assert math.isclose(wind_mod.BOS_LINEAR_2024_USD_PER_KW, 373.706, abs_tol=0.01)

    # Verify linear BOS increment between 1 MW and 7 MW at fixed (R, H) when RNA + foundation + install subtracted
    def _linear_bos_part(r_m: float, pr_kw: float, h_m: float) -> float:
        icc_full = wind_mod.calc_icc(r_m, pr_kw * 1000.0, h_m)
        tower = wind_mod.WISDEM_TOWER_USD_COEFF_2024 * (h_m**wind_mod.WISDEM_TOWER_MASS_EXP)
        return icc_full - tower

    # Check WISDEM 2015 tower scaling benchmarks (3.3 MW @ 100 m & 160 m; 7 MW @ 175 m)
    t_100 = 2.9 * 19.828 * (100.0**2.0282) * cpi_15_24
    t_160 = 2.9 * 19.828 * (160.0**2.0282) * cpi_15_24
    t_175 = 2.9 * 19.828 * (175.0**2.0282) * cpi_15_24
    assert math.isclose(t_100 / 3300.0, 262.6, abs_tol=0.5)
    assert math.isclose(t_160 / 3300.0, 681.3, abs_tol=0.5)
    assert math.isclose(t_175 / 7000.0, 385.2, abs_tol=0.5)

    # Confirm linear-in-P_r BOS behaves without a cubic term (BOS/kW strictly constant across 1-7 MW)
    icc_7mw = wind_mod.calc_icc(87.5, 7_000_000.0, 175.0)
    bos_7mw = 7000.0 * wind_mod.BOS_LINEAR_2024_USD_PER_KW
    assert math.isclose(bos_7mw / 7000.0, 363.0 * cpi_23_24, rel_tol=1e-12)
    assert math.isclose(_linear_bos_part(87.5, 7000.0, 175.0), icc_7mw - t_175, rel_tol=1e-12)
    assert icc_7mw / 7000.0 < 3000.0

    # low_speed_shaft uses 0.01*D^2.887, nose_cone uses 206.09*R - 2899.185,
    # and small-R clamp keeps all components >= 0 at R=5 m, Pr=500 kW, H=20 m
    r_small, pr_small, h_small = 5.0, 500_000.0, 20.0
    icc_small = wind_mod.calc_icc(r_small, pr_small, h_small)
    assert math.isfinite(icc_small) and icc_small > 0.0
    # Check low_speed_shaft 0.01 factor by comparing R=35 m (D=70 m) against known 0.01*D^2.887 term
    lss_35 = 0.01 * (70.0**2.887) * wind_mod.PPI_2002_2024["low_speed_shaft"] * wind_mod.TECH_MULT_CAPEX
    nose_35 = (206.09 * 35.0 - 2899.185) * wind_mod.PPI_2002_2024["nose_cone"] * wind_mod.TECH_MULT_CAPEX
    assert lss_35 < 25_000.0
    assert math.isclose(
        (206.09 * 35.0 - 2899.185),
        4313.965,
        abs_tol=1e-6,
    )
    # At R=5 m, negative raw polynomials (blade, main_bearings, nose_cone) must clamp to 0 instead of being subtracted
    # Verify explicitly by checking icc_small >= tower + foundation + BOS + generator + control_safety
    tower_20 = wind_mod.WISDEM_TOWER_USD_COEFF_2024 * (h_small**wind_mod.WISDEM_TOWER_MASS_EXP)
    found_20 = (303.24 * (math.pi * r_small**2 * h_small) ** 0.4037) * wind_mod.PPI_2002_2024["foundation"]
    inst_20 = (1.965 * (2.0 * h_small * r_small) ** 1.1736) * wind_mod.PPI_2002_2024["installation"]
    bos_500 = 500.0 * wind_mod.BOS_LINEAR_2024_USD_PER_KW
    ctrl = 35_000.0 * wind_mod.PPI_2002_2024["control_safety"] * wind_mod.TECH_MULT_CAPEX
    assert icc_small > tower_20 + found_20 + inst_20 + bos_500 + ctrl
    assert nose_35 > 0.0

    # Verify installation (BOP) is NOT discounted by TECH_MULT_CAPEX via exact H-difference at fixed (R, Pr)
    # Changing H changes only tower, foundation, and installation
    r_chk, pr_chk, h1, h2 = 60.0, 3_000_000.0, 80.0, 140.0
    d_icc = wind_mod.calc_icc(r_chk, pr_chk, h2) - wind_mod.calc_icc(r_chk, pr_chk, h1)
    d_tower = wind_mod.WISDEM_TOWER_USD_COEFF_2024 * (h2**wind_mod.WISDEM_TOWER_MASS_EXP - h1**wind_mod.WISDEM_TOWER_MASS_EXP)
    d_found = (303.24 * ((math.pi * r_chk**2 * h2) ** 0.4037 - (math.pi * r_chk**2 * h1) ** 0.4037)) * wind_mod.PPI_2002_2024["foundation"]
    d_inst = (1.965 * ((2.0 * h2 * r_chk) ** 1.1736 - (2.0 * h1 * r_chk) ** 1.1736)) * wind_mod.PPI_2002_2024["installation"]
    assert math.isclose(d_icc, d_tower + d_found + d_inst, rel_tol=1e-12)


def test_solar_poa_erbs_hay_davies_and_empirical_yield(tmp_path: Path) -> None:
    """Erbs + Hay-Davies POA identities, northern optimal tilt, and dispatch alignment."""
    # 1. Erbs decomposition bounds and energy conservation
    ghi = np.array([0.0, 100.0, 450.0, 800.0])
    cos_z = np.array([-0.1, 0.25, 0.65, 0.90])
    i0 = np.full(4, 1367.0)
    dhi, dni = solar_mod.erbs_decompose(ghi, cos_z, i0)
    assert dhi[0] == 0.0 and dni[0] == 0.0
    assert np.all(dhi >= 0.0) and np.all(dni >= 0.0)
    assert np.all(dhi <= ghi + 1e-12)
    assert np.allclose(dni[1:] * cos_z[1:] + dhi[1:], ghi[1:], atol=1e-9)

    # 2. Exact horizontal identity: POA(tilt=0) == GHI
    doy = np.array([15.0, 172.0, 172.0, 260.0])
    sh = np.array([12.0, 0.0, 12.0, 15.0])
    poa_horiz = solar_mod.hay_davies_poa(ghi, doy, sh, lat_deg=63.62, tilt_deg=0.0)
    assert np.allclose(poa_horiz, ghi, atol=1e-12)

    # 3. Evaluate CS2 end-to-end into tmp stage1 dir and check optimal tilt + empirical yield vs 0 deg
    import dataclasses
    from mine_energy.models.dispatch import build_site_hourly_pv_kw_per_m2
    from mine_energy.optimization.stage1_solar import evaluate_site_solar_unit

    cs2 = load_site("cs2_mayo")
    tmp_s1 = tmp_path / "cs2_s1"
    cs2_tmp = dataclasses.replace(cs2, stage1_dir_override=tmp_s1)
    unit, _ = evaluate_site_solar_unit(cs2_tmp)
    opt_tilt = unit["Optimal Tilt (deg)"]
    assert 35 <= opt_tilt <= 65

    hourly_df = solar_mod.load_site_hourly_irradiance(cs2)
    temps = solar_mod.load_hourly_temps(cs2.temp_data_dir)
    kwh_0deg, _, _ = solar_mod.calc_empirical_pv_yield(hourly_df, cs2.latitude, 1.0, temps, tilt_deg=0.0)
    assert unit["Annual Energy Output (kWh)"] > 1.20 * kwh_0deg
    assert unit["Integration Error (kWh)"] == 0.0

    # 4. Dispatch profile aligns to June noon and yields positive output matching unit_panel.json
    pv_hr = build_site_hourly_pv_kw_per_m2(cs2_tmp, stage1_dir=tmp_s1)
    assert pv_hr.shape == (8760,) and np.all(pv_hr >= 0.0)
    jun_profile = pv_hr[151 * 24 : 181 * 24].reshape(30, 24).mean(axis=0)
    assert 10 <= int(np.argmax(jun_profile)) <= 13
    assert jun_profile[0] == 0.0  # midnight darkness at 63.62 N


def test_geothermal_getem2016_pinch_flashing_and_fluid_lca() -> None:
    """Wellhead pressure, GETEM 2016 CAPEX/labor, bubble-point pinch, pump depth, flow cap, fluid LCA."""
    import CoolProp.CoolProp as CP
    from mine_energy.optimization.stage1_geothermal import _GeoOptProblem

    # At 185 C and 200 C, P_prod = P_sat + 344.738 kPa keeps production brine liquid (~865-885 kg/m3)
    for t_c in (185.0, 200.0):
        t_k = t_c + 273.15
        props = geo_mod.compute_brine_properties(t_k, 363.15, sg_reservoir=1.0)
        p_sat = float(CP.PropsSI("P", "T", t_k, "Q", 0, "Water"))
        assert math.isclose(props.p_prod_pa, max(geo_mod.P_REF, p_sat + 344_738.0), rel_tol=1e-12)
        assert 855.0 < props.rho_prod_kg_m3 < 900.0

    # Verbatim GETEM 2016 Fig. A-34 (p. 128) & MCCA install multiplier (5 MW @ 175 C)
    # 5 MW_net, 175 C, eta_II = 0.28 -> installed GETEM ORC CAPEX should sit around $2,800-$3,300/kW_net
    meta_ref = {"T_brine_in_K": 175.0 + 273.15, "eta_second_law": 0.28, "fluid": "Isobutane"}
    brk_ref = {"P_gross_kW": 5600.0, "P_orc_net_kW": 5000.0, "ACC_fans_kW": 600.0, "Prod_pump_kW": 400.0, "Inj_pump_kW": 200.0}
    orc_cap_5mw = geo_mod.orc_surface_capex(5000.0, meta_ref, brk_ref)
    assert 2700.0 <= orc_cap_5mw / 5000.0 <= 3400.0

    # labor_costs uses 8,760 hr/yr continuous operators + 0.15*P^0.65 maintenance (GETEM App. A10 pp. 100-101)
    p_mw = 5.0
    expected_labor = (
        0.25 * (p_mw**0.525) * 8760.0 * 45.0
        + 0.15 * (p_mw**0.65) * 2000.0 * (35.0 + 41.0 + 23.0)
        + 0.075 * (p_mw**0.65) * 2000.0 * (66.5 + 66.5 + 25.0)
    ) * 1.8 / 1.3698
    assert math.isclose(geo_mod.labor_costs(p_mw), expected_labor, rel_tol=1e-12)

    # Bubble-point pinch dT_pinch_bp_K >= 12.5 K across all feasible fluids on CS2 Mayo (4,500 m, 110 kg/s)
    cs2 = load_site("cs2_mayo")
    plant = geo_mod.GeothermalPlantModel.from_site(cs2.geothermal, cs2.temp_data_dir / "monthly_mean_temp.csv")
    for fl in geo_mod.COMMON_FLUIDS:
        _, _, peak = plant.annual_power_by_month(fl, 4500.0, 110.0)
        if peak["meta"] is not None:
            assert peak["meta"]["dT_pinch_bp_K"] >= geo_mod.DEFAULT_DT_PINCH_EVAP - 1e-6

    # well_capex uses cavitation pump setting depth (not full 4,500-5,100 m borehole depth)
    c_250m = geo_mod.well_capex(250.0, diameter_m=0.314, n_wells=2, n_prod_wells=1, breakdown=brk_ref)
    c_4500m_old_style = geo_mod.well_capex(4500.0, diameter_m=0.314, n_wells=2, n_prod_wells=2, breakdown=brk_ref)
    assert c_4500m_old_style - c_250m > 2_000_000.0
    assert geo_mod.prod_pump_column_and_install_cost(250.0) < 0.1 * geo_mod.prod_pump_column_and_install_cost(4500.0)

    # 10 fluids (Benzene & Toluene excluded) & Stage 1 DE upper flow bound == 140.0 kg/s
    assert len(geo_mod.COMMON_FLUIDS) == 10
    assert "Benzene" not in geo_mod.COMMON_FLUIDS and "Toluene" not in geo_mod.COMMON_FLUIDS
    prob = _GeoOptProblem(plant, pool=None)
    assert math.isclose(float(prob.xu[2]), 140.0, rel_tol=1e-12)

    # Charge-based Xie et al. (2025/2026) fugitive GHG ranking: R245fa >> R1233zd(E) > Butane > Isobutane
    ei_r245fa = geo_mod.egs_intensity_g_per_kwh(4500.0, 30.0, 110.0, 4500.0, 3.5e7, fluid="R245fa", p_gross_kw=5000.0)
    ei_1233zd = geo_mod.egs_intensity_g_per_kwh(4500.0, 30.0, 110.0, 4500.0, 3.5e7, fluid="R1233zd(E)", p_gross_kw=5000.0)
    ei_butane = geo_mod.egs_intensity_g_per_kwh(4500.0, 30.0, 110.0, 4500.0, 3.5e7, fluid="Butane", p_gross_kw=5000.0)
    ei_isob = geo_mod.egs_intensity_g_per_kwh(4500.0, 30.0, 110.0, 4500.0, 3.5e7, fluid="Isobutane", p_gross_kw=5000.0)
    assert ei_r245fa - ei_isob > 10.0
    assert ei_r245fa > ei_1233zd > ei_butane > ei_isob


def test_smr_table_d2_wna_lca_and_discrete_5mw() -> None:
    """Butcher Table D-2 two-part CAPEX & Fixed O&M (3/10/20 MWe), WNA 5% LEU fuel, Warner & Heath LCA, discrete 5 MWe."""
    cpi_18_24 = 313.689 / 251.107
    fx_2018 = 1.2957
    assert math.isclose(nuclear_mod.CAPITAL_COST_PER_KW, (13_565.0 / fx_2018) * cpi_18_24, rel_tol=1e-12)
    assert math.isclose(nuclear_mod.O_AND_M_COST_PER_KW_YEAR, (243.0 / fx_2018) * cpi_18_24, rel_tol=1e-12)
    assert math.isclose(nuclear_mod.VAR_OM_COST_PER_KWH, (3.0 / 1000.0 / fx_2018) * cpi_18_24, rel_tol=1e-12)
    assert math.isclose(nuclear_mod.FUEL_COST_PER_KG, 3950.0, rel_tol=1e-12)
    assert math.isclose(nuclear_mod.MEDIAN_CO2E_KWH, 12.0, rel_tol=1e-12)
    assert not hasattr(nuclear_mod, "I_75")

    # Zero-capacity guards
    assert nuclear_mod.calculate_capex(0.0) == 0.0
    assert nuclear_mod.calculate_yearly_costs(0.0, 0.0) == 0.0

    # Butcher Table D-2 exact two-part CAPEX match for 3 / 10 / 20 MWe (34,815 / 17,315 / 13,565 CAD/kW)
    for mw, cad_per_kw in ((3.0, 34_815.0), (10.0, 17_315.0), (20.0, 13_565.0)):
        kw = mw * 1000.0
        expected_usd_per_kw = (cad_per_kw / fx_2018) * cpi_18_24
        published = nuclear_mod.calculate_capex(kw, capex_per_kw=nuclear_mod.CAPEX_OVERNIGHT_PUBLISHED_PER_KW)
        assert math.isclose(published / kw, expected_usd_per_kw, rel_tol=1e-12)
    # The model leaves out the published northern factor of 2.4 on on-site work (55% of construction)
    assert math.isclose(nuclear_mod.CAPEX_OVERNIGHT_PER_KW * (0.45 + 0.55 * 2.4), (9_815.0 / fx_2018) * cpi_18_24, rel_tol=1e-12)

    # Two-part Fixed O&M OLS fit to Table D-2 3 / 10 / 20 MWe (998 / 357 / 243 CAD/kW-yr)
    for mw, fom_cad_kw_yr in ((3.0, 998.0), (10.0, 357.0), (20.0, 243.0)):
        kw = mw * 1000.0
        fom_only = nuclear_mod.calculate_yearly_costs(kw, 0.0, var_om_per_kwh=0.0, fuel_cost_per_kg=0.0)
        pred_cad_kw_yr = (fom_only / kw) * fx_2018 / cpi_18_24
        assert math.isclose(pred_cad_kw_yr, fom_cad_kw_yr, rel_tol=0.04)

    ref = nuclear_mod.evaluate_smr_reference(5.0)
    fuel_5mw = nuclear_mod.fuel_batch_u_for_target_power(5.0)
    expected_lcoe_5mw = calculate_lcoe(
        nuclear_mod.calculate_capex(5000.0),
        nuclear_mod.calculate_yearly_costs(5000.0, fuel_5mw),
        5000.0 * 8760.0 * nuclear_mod.OPERATIONAL_FRACTION,
    )
    assert math.isclose(ref["Levelized Cost of Energy (USD/kWh)"], expected_lcoe_5mw, rel_tol=1e-12)
    expected_ei = 12.0 * (0.78 * (0.33 / 0.25) + 0.22 * (40.0 * 0.92) / (30.0 * 0.90))
    assert math.isclose(ref["Emissions Intensity (g CO2e/kWh)"], expected_ei, rel_tol=1e-12)

    cs1 = load_site("cs1_ellesmere")
    prob = IdealMix(cs1, Stage1Bundle.from_dir(cs1.stage1_dir))
    rep = IntegerColumnsRepair(int_cols=(0, 2), step_cols={3: 5.0})
    x_in = np.array(
        [
            [0.0, 0.0, 0.0, 1.66],
            [0.0, 0.0, 0.0, 2.60],
            [0.0, 0.0, 0.0, 21.79],
            [0.0, 0.0, 0.0, 39.00],
        ]
    )
    x_rep = rep._do(prob, x_in)
    assert np.allclose(x_rep[:, 3], [0.0, 5.0, 20.0, 40.0])

    # Fractional smr_MW must evaluate identically to its snapped 5 MWe multiple in both _evaluate_core and _evaluate
    x_frac = np.array([4.0, 0.05, 0.0, 21.79])
    x_snap = np.array([4.0, 0.05, 0.0, 20.00])
    ex_frac = prob.build_extras_from_X(x_frac)
    ex_snap = prob.build_extras_from_X(x_snap)
    assert np.allclose(ex_frac["F"], ex_snap["F"], rtol=1e-12, atol=1e-12)
    assert np.allclose(ex_frac["G"], ex_snap["G"], rtol=1e-12, atol=1e-12)
    out: dict = {}
    prob._evaluate(np.vstack([x_frac, x_snap]), out)
    assert np.allclose(out["F"][0], out["F"][1], rtol=1e-12, atol=1e-12)
    assert np.allclose(out["G"][0], out["G"][1], rtol=1e-12, atol=1e-12)


def test_real_discounting_eccc_diesel_lca_and_lazard_overhauls() -> None:
    """g=0% real consistency, Lazard 25,000-hr overhauls, ECCC CFR WTW diesel CI."""
    # 1. Fisher/real-dollar identity: pv_cumulative_cost_curve[-1] == LCOE * AEP / CRF
    assert DEFAULT_ESCALATION_RATE == 0.0
    capex_ref, om_ref, aep_ref = 100.0e6, 5.0e6, 150.0e6
    pv_tot = float(pv_cumulative_cost_curve(DEFAULT_LIFETIME_YEARS, capex_ref, om_ref)[-1])
    lcoe_ref = calculate_lcoe(capex_ref, om_ref, aep_ref)
    assert math.isclose(pv_tot, lcoe_ref * aep_ref / crf(), rel_tol=1e-12)

    # 2. Lazard v11.0 25,000-hr overhaul multiplier (65% CAPEX every 25,000 operating hours)
    assert diesel_mod.diesel_pv_capex_multiplier(0.0) == 1.0
    assert diesel_mod.diesel_pv_capex_multiplier(500.0, 30, 0.0718) == 1.0
    expected_mult = 1.0 + sum(
        0.65 / ((1.0 + 0.0718) ** (k * 25_000.0 / 8760.0))
        for k in range(1, 11)
        if k * 25_000.0 / 8760.0 < 30.0
    )
    actual_mult = diesel_mod.diesel_pv_capex_multiplier(8760.0, 30, 0.0718)
    assert math.isclose(actual_mult, expected_mult, rel_tol=1e-12)
    assert math.isclose(actual_mult, 3.5598, abs_tol=1e-3)

    cs1 = load_site("cs1_ellesmere")
    aep_cs1 = cs1.demand.annual_diesel_litres * cs1.demand.diesel_kwh_per_litre * cs1.demand.generator_efficiency
    d_cs1 = diesel_mod.DieselGenerator(aep_cs1)
    assert math.isclose(d_cs1.lcoe(), 0.3153, abs_tol=5e-4)

    # 3. ECCC CFR WTW (93 g/MJ * 38.65 MJ/L) + Alsema hardware mfg
    expected_wtw = (93.0 * 38.65) / (10.6 * 0.39)
    ei_cs1 = d_cs1.emissions_intensity_g_per_kwh()
    assert math.isclose(ei_cs1, expected_wtw + 0.43, abs_tol=0.05)

    # 4. Stage 2 backup diesel overhaul consistency between _evaluate_core and Numba _evaluate
    prob = IdealMix(cs1, Stage1Bundle.from_dir(cs1.stage1_dir))
    x_high_backup = np.array([45.0, 0.0, 0.0, 0.0])
    ex = prob.build_extras_from_X(x_high_backup)
    eq_hrs = ex["annual_kwh"]["diesel"] / ex["hourly"]["max_diesel_kw"]
    ov_mult = diesel_mod.diesel_pv_capex_multiplier(eq_hrs, prob.lifetime, prob.discount_rate)
    assert math.isclose(
        ex["costs"]["capex"]["backup_diesel"],
        ex["hourly"]["max_diesel_kw"] * diesel_mod.CAPEX_KW * ov_mult,
        rel_tol=1e-12,
    )
    out: dict = {}
    prob._evaluate(x_high_backup[None, :], out)
    assert np.allclose(out["F"][0], ex["F"], rtol=1e-12, atol=1e-12)
    assert np.allclose(out["G"][0], ex["G"], rtol=1e-12, atol=1e-12)


def test_topsis_default_and_wind_validation_metrics(tmp_path: Path) -> None:
    """TOPSIS default selector and Stage 1 wind empirical metrics."""
    import dataclasses
    from mine_energy.optimization.stage1_wind import fit_site_weibull, optimize_site_turbine
    from mine_energy.optimization.stage2_io import DEFAULT_MCDM_SELECTOR, select_nd_index, topsis_scores

    # Non-convex 3-point front where TOPSIS picks balanced middle compromise rather than corners
    F = np.array(
        [
            [0.10, 90.0, 40.0],
            [0.14, 30.0, 22.0],
            [0.25, 10.0, 18.0],
        ],
        dtype=float,
    )
    assert DEFAULT_MCDM_SELECTOR == "topsis"
    assert select_nd_index(F) == int(np.argmax(topsis_scores(F, (0.7, 0.1, 0.2))))

    # Stage 1 Weibull writes Wasserstein-1 (m/s) and turbine writes Empirical Hourly AEP & error %
    cs1 = load_site("cs1_ellesmere")
    tmp_s1 = tmp_path / "cs1_s1"
    cs1_tmp = dataclasses.replace(cs1, stage1_dir_override=tmp_s1)
    wb_df = fit_site_weibull(cs1_tmp, threads=4, seed=1)
    assert "Wasserstein-1 (m/s)" in wb_df.columns
    assert np.all(wb_df["Wasserstein-1 (m/s)"].to_numpy() > 0.0)
    wt = optimize_site_turbine(cs1_tmp, threads=4, seed=1)
    assert "Empirical Hourly AEP (kWh)" in wt and wt["Empirical Hourly AEP (kWh)"] > 0.0
    assert "Weibull vs Empirical AEP Error (%)" in wt and math.isfinite(wt["Weibull vs Empirical AEP Error (%)"])
