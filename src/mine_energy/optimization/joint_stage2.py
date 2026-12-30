"""True single-stage joint NSGA-II microgrid optimization (`JointIdealMix`).

Co-optimizes system capacities AND continuous/categorical wind turbine & geothermal binary ORC
hardware parameters simultaneously in a single evolutionary loop, matching the exact
Stage 1B + Stage 1D hardware search space (including continuous ORC evaporator pressure fraction
`geo_p3_frac`) to test the decoupled Stage 1 -> Stage 2 sub-optimality hypothesis apples-to-apples.

Formulation (`JointIdealMix`):
  - Decision variables `X` (11, or 13 with `free_storage`):
      [0]  n_turbines   (int,   0 .. 100)
      [1]  pv_km2       (float, 0.0 .. 600.0)
      [2]  n_geoplants  (int,   0 .. 15)
      [3]  smr_MW       (step,  0.0 .. 40.0 in 5 MWe modules)
      [4]  wind_R_m     (float, 1.0 .. 100.0 m)
      [5]  wind_Pr_kW   (float, 750.0 .. 7000.0 kW)
      [6]  wind_H_m     (float, 20.0 .. 175.0 m)
      [7]  geo_fluid_idx (int,  0 .. 9 via [-0.499999, 9.499999] -> `COMMON_FLUIDS`)
      [8]  geo_depth_m  (float, 3500.0 .. 5100.0 m)
      [9]  geo_mdot_kgs (float, 10.0 .. 140.0 kg/s)
      [10] geo_p3_frac  (float, 0.05 .. 1.00, ORC evaporator pressure fraction)
      [11] batt_MW      (step,  0.0 .. 40.0 in 0.1 MW steps), only with `free_storage`
      [12] batt_h       (float, 2.0 .. 24.0 h nameplate duration), only with `free_storage`
  - Objectives `F` (3, minimized):
      [0] LCOE ($/kWh)
      [1] Emissions Intensity (g CO2e/kWh)
      [2] Social Disagreement (%)
  - Inequality constraints `G` (7 plus optional diesel and emissions screens, <= 0):
      [0] g_lcoe       : LCOE <= diesel_lcoe (if `enforce_diesel_ceiling`, else -1.0)
      [1] g_clean      : 1.0 - clean_ann <= 0
      [2] g_wind_rated : Pr_kW - P_mech_rated_kW <= 0 (-1.0 if n_turbines == 0)
      [3] g_wind_clear : (R + min_clearance_m) - H_m <= 0 (-1.0 if n_turbines == 0)
      [4] g_geo_swing  : seasonal_swing_pct - 60.0 <= 0 (-1.0 if n_geoplants == 0)
      [5] g_geo_pump   : d_pump_m - LINESHAFT_MAX_DEPTH_M <= 0 (-1.0 if n_geoplants == 0)

      [6] g_wind_sp    : wind specific power constraint
      Optional annual diesel energy share, then emissions relative to diesel.

Primary Sources:
  - Wind physics, CAPEX/OPEX, and Padey (2012) LCA: see `mine_energy.models.wind`
  - Geothermal ORC (CoolProp HEOS, continuous `p3_frac` with minimal dry superheat, Ramey,
    GETEM 2016 CAPEX/O&M, Lacirignola + Xie LCA): see `mine_energy.models.geothermal`
  - Stage 2 dispatch, BESS, SMR two-part costs, diesel backup & social acceptance:
    see `mine_energy.optimization.stage2`
"""

from __future__ import annotations

import json
import math
import multiprocessing
import threading
from collections import OrderedDict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numba
import numpy as np
import pandas as pd
from numba import njit, prange
from numpy.polynomial.chebyshev import chebval
from numpy.polynomial.legendre import leggauss
from pymoo.algorithms.moo.nsga2 import NSGA2
from pymoo.core.problem import Problem
from pymoo.operators.crossover.sbx import SBX
from pymoo.operators.mutation.pm import PM
from pymoo.operators.sampling.lhs import LHS
from pymoo.optimize import minimize
from pymoo.termination import get_termination
from pymoo.termination.collection import TerminationCollection
from pymoo.util.nds.non_dominated_sorting import NonDominatedSorting

from mine_energy.config import SiteConfig
from mine_energy.economics import (
    DAYS_ARRAY,
    DAYS_IN_MONTH,
    DEFAULT_DISCOUNT_RATE,
    DEFAULT_LIFETIME_YEARS,
    MONTH_ABBR,
    MONTHS_ORDERED,
    calculate_lcoe,
    crf,
    eq_kw_from_monthly_dict,
    load_hourly_mine_load_kw,
    monthly_mine_consumption,
    monthly_mine_consumption_from_hourly,
)
from mine_energy.models import diesel as diesel_mod
from mine_energy.models import dispatch as dispatch_mod
from mine_energy.models import geothermal as geo_mod
from mine_energy.models import geothermal_constants as geo_constants
from mine_energy.models import lithium as lithium_mod
from mine_energy.models import nuclear as nuclear_mod
from mine_energy.models import social as social_mod
from mine_energy.models import wind as wind_mod
from mine_energy.optimization.stage1_geothermal import GEOTHERMAL_SWING_LIMIT_PCT
from mine_energy.optimization.stage2_bundle import IntegerColumnsRepair, _BestSoFarCallback
from mine_energy.optimization.stage2_io import (
    DEFAULT_MCDM_SELECTOR,
    DEFAULT_MCDM_WEIGHTS,
    save_stage2_csvs,
    select_nd_index,
    save_selected_trace,
)

__all__ = [
    "JOINT_XL",
    "JOINT_XU",
    "JointIdealMix",
    "run_joint_nsga2",
    "save_joint_designs_csv",
]

# Exact 11-variable bounds (`geo_fluid_idx` in [-0.499999, 9.499999] gives uniform 1/10 LHS probability;
# `geo_p3_frac` in [0.05, 1.0] matches Stage 1D `_GeoOptProblem` bounds verbatim)
JOINT_XL: tuple[float, ...] = (0.0, 0.0, 0.0, 0.0, 1.0, 750.0, 20.0, -0.499999, 3500.0, 10.0, 0.05)
JOINT_XU: tuple[float, ...] = (
    100.0,
    600.0,
    15.0,
    40.0,
    100.0,
    7000.0,
    175.0,
    9.499999,
    5100.0,
    geo_constants.MAX_SINGLE_WELL_FLOW_KG_S,
    1.0,
)

_EMPTY_NET_KW: np.ndarray = np.zeros(12, dtype=np.float64)
_INVALID_GEO_RESULT: tuple[bool, float, float, float, float, float, np.ndarray, float, float] = (
    False,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    _EMPTY_NET_KW,
    1.0e6,
    1.0e6,
)
_MONTH_HOURS_INT: np.ndarray = np.array([int(DAYS_IN_MONTH[m]) * 24 for m in MONTHS_ORDERED], dtype=np.int64)
_MONTH_OF_HOUR: np.ndarray = np.concatenate(
    [np.full(int(DAYS_IN_MONTH[m]) * 24, idx, dtype=np.int64) for idx, m in enumerate(MONTHS_ORDERED)]
)


# ===========================================================================
# 1. Preloaded Weather & Numba Physics Helpers
# ===========================================================================


def _preload_wind_weather_arrays(site: SiteConfig) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Load and gap-fill 8,760-h (v_10m_ms, temp_c, press_kpa) arrays once from ECCC CSVs."""
    v_chunks: list[np.ndarray] = []
    t_chunks: list[np.ndarray] = []
    p_chunks: list[np.ndarray] = []

    for m_idx, month_name in enumerate(MONTHS_ORDERED, start=1):
        n_days = DAYS_IN_MONTH[month_name]
        csv_path = site.wind_months_dir / f"{MONTH_ABBR[m_idx]}.csv"

        grid_w = np.full((n_days, 24), np.nan, dtype=np.float64)
        grid_t = np.full((n_days, 24), np.nan, dtype=np.float64)
        grid_p = np.full((n_days, 24), np.nan, dtype=np.float64)

        if csv_path.is_file():
            df = pd.read_csv(
                csv_path,
                usecols=["Day", "Time (LST)", "Wind Spd (km/h)", "Temp (°C)", "Stn Press (kPa)"],
            )
            days_col = pd.to_numeric(df["Day"], errors="coerce").to_numpy()
            hours_col = pd.to_numeric(df["Time (LST)"].astype(str).str.split(":").str[0], errors="coerce").to_numpy()
            speeds_ms = pd.to_numeric(df["Wind Spd (km/h)"], errors="coerce").to_numpy(dtype=float) / 3.6
            temps_c = pd.to_numeric(df["Temp (°C)"], errors="coerce").to_numpy(dtype=float)
            press_kpa = pd.to_numeric(df["Stn Press (kPa)"], errors="coerce").to_numpy(dtype=float)

            for d_val, h_val, spd, tc, pkpa in zip(days_col, hours_col, speeds_ms, temps_c, press_kpa):
                if np.isnan(d_val) or np.isnan(h_val):
                    continue
                d_i = int(d_val)
                h_i = int(h_val)
                if 1 <= d_i <= n_days and 0 <= h_i <= 23:
                    if not np.isnan(spd):
                        grid_w[d_i - 1, h_i] = spd
                    if not np.isnan(tc) and tc > -273.15:
                        grid_t[d_i - 1, h_i] = tc
                    if not np.isnan(pkpa) and pkpa > 0.0:
                        grid_p[d_i - 1, h_i] = pkpa

        v_chunks.append(dispatch_mod._fill_month_grid(grid_w, min_val=0.0, default_val=0.0))
        t_chunks.append(dispatch_mod._fill_month_grid(grid_t, min_val=None, default_val=15.0))
        p_chunks.append(dispatch_mod._fill_month_grid(grid_p, min_val=50.0, default_val=101.325))

    return (
        np.ascontiguousarray(np.concatenate(v_chunks), dtype=np.float64),
        np.ascontiguousarray(np.concatenate(t_chunks), dtype=np.float64),
        np.ascontiguousarray(np.concatenate(p_chunks), dtype=np.float64),
    )


@njit
def _chebval_linear_scalar(x: float, a_c: np.ndarray, b_c: np.ndarray, pr_kw: float) -> float:
    """Evaluate degree-D Chebyshev polynomial with coefficients `a_c + b_c * pr_kw` at `x`."""
    n = a_c.shape[0]
    if n == 1:
        return a_c[0] + b_c[0] * pr_kw
    if n == 2:
        return (a_c[0] + b_c[0] * pr_kw) + (a_c[1] + b_c[1] * pr_kw) * x
    x2 = 2.0 * x
    bk1 = 0.0
    bk2 = 0.0
    for k in range(n - 1, 0, -1):
        ck = a_c[k] + b_c[k] * pr_kw
        bk = ck + x2 * bk1 - bk2
        bk2 = bk1
        bk1 = bk
    return (a_c[0] + b_c[0] * pr_kw) + x * bk1 - bk2


@njit
def _eval_wind_design(
    r: float,
    pr_kw: float,
    hub_h: float,
    k0_arr: np.ndarray,
    c0_arr: np.ndarray,
    calm_arr: np.ndarray,
    rho_stn_arr: np.ndarray,
    hours_arr: np.ndarray,
    v_gl: np.ndarray,
    w_gl: np.ndarray,
    cp_a_gl: np.ndarray,
    cp_b_gl: np.ndarray,
    cp_a_rated: float,
    cp_b_rated: float,
    h0_m: float,
    min_clearance_m: float,
    rho_stn_mean: float,
    ppi_blade: float,
    ppi_gearbox: float,
    ppi_lss: float,
    ppi_bearings: float,
    ppi_brake: float,
    ppi_gen: float,
    ppi_vfd: float,
    ppi_econ: float,
    ppi_pitch: float,
    ppi_yaw: float,
    ppi_ctrl: float,
    ppi_hyd: float,
    ppi_hub: float,
    ppi_nose: float,
    ppi_mainf: float,
    ppi_nac: float,
    ppi_inst: float,
    ppi_found: float,
    bos_linear_usd_per_kw_2024: float,
    tower_usd_coeff_2024: float,
    tower_exp: float,
    tech_capex: float,
    tech_opex: float,
    cpi_2002_2024: float,
    loss_fraction: float,
    wind_capex_mult: float,
    use_empirical_hellmann: bool,
    hourly_profile: np.ndarray | None = None,
) -> tuple[float, float, float, float, float, float, float]:
    """Compute (unit_aep_kwh, unit_om_usd, unit_capex_usd, unit_eq_kw, g_rated, g_clear, g_sp) for one turbine."""
    n_gl = v_gl.shape[0]
    ln_h0_ratio = math.log(h0_m / 10.0)
    k_num = 1.0 - 0.0881 * ln_h0_ratio
    v_cut_in = wind_mod.V_CUT_IN
    v_rated = wind_mod.V_RATED
    v_cut_out = wind_mod.V_CUT_OUT

    area = math.pi * r * r
    d_adj = math.exp(-0.297 / 3048.0 * hub_h)
    cp_rated = cp_a_rated + cp_b_rated * pr_kw
    rho_h_mean = rho_stn_mean * d_adj
    p_mech_rated_kw = (0.5 * rho_h_mean * area * (v_rated**3) * cp_rated) / 1000.0
    g_rated = pr_kw - p_mech_rated_kw
    g_clear = (r + min_clearance_m) - hub_h
    g_sp = 0.001 * wind_mod.MIN_SPECIFIC_POWER_W_M2 * area - pr_kw

    k_den = 1.0 - 0.0881 * math.log(hub_h / 10.0)
    k_ratio = k_num / k_den
    h_ratio = hub_h / h0_m

    aep_kwh = 0.0
    unit_eq_kw = 0.0
    if hourly_profile is not None:
        offset = 0
        for hours in _MONTH_HOURS_INT:
            month_kwh = hourly_profile[offset:offset + hours].sum()
            aep_kwh += month_kwh
            unit_eq_kw = max(unit_eq_kw, month_kwh / hours)
            offset += hours
    else:
        for m in range(12):
            k0 = k0_arr[m]
            c0 = c0_arr[m]
            if use_empirical_hellmann:
                alpha = 1.0 / 7.0
                k_m = k0
            else:
                alpha = (0.37 - 0.0881 * math.log(c0)) / k_num
                k_m = k0 * k_ratio
            c_m = c0 * (h_ratio**alpha)
            rho_hub_m = rho_stn_arr[m] * d_adj
            inv_c = 1.0 / c_m

            term1 = 0.0
            for j in range(n_gl):
                v = v_gl[j]
                vr = v * inv_c
                vr_km1 = vr ** (k_m - 1.0)
                pdf = (k_m * inv_c) * vr_km1 * math.exp(-(vr_km1 * vr))
                cp_v = cp_a_gl[j] + cp_b_gl[j] * pr_kw
                pm_kw = (0.5 * rho_hub_m * area * (v * v * v) * cp_v) / 1000.0
                if pm_kw > pr_kw:
                    pm_kw = pr_kw
                term1 += w_gl[j] * pm_kw * pdf

            cdf_out = 1.0 - math.exp(-((v_cut_out * inv_c) ** k_m))
            cdf_rat = 1.0 - math.exp(-((v_rated * inv_c) ** k_m))
            p_mech_rat_m = (0.5 * rho_hub_m * area * (v_rated * v_rated * v_rated) * cp_rated) / 1000.0
            if p_mech_rat_m <= 0.0:
                term2 = 0.0
            elif p_mech_rat_m >= pr_kw:
                term2 = pr_kw * (cdf_out - cdf_rat)
            else:
                v_eff = v_rated * ((pr_kw / p_mech_rat_m) ** (1.0 / 3.0))
                v_hi = v_eff if v_eff < v_cut_out else v_cut_out
                scale_r3 = (v_hi - v_rated) / (v_rated - v_cut_in)
                t2_sub = 0.0
                for j in range(n_gl):
                    v = v_rated + (v_gl[j] - v_cut_in) * scale_r3
                    vr = v * inv_c
                    vr_km1 = vr ** (k_m - 1.0)
                    pdf = (k_m * inv_c) * vr_km1 * math.exp(-(vr_km1 * vr))
                    pm_kw = (0.5 * rho_hub_m * area * (v * v * v) * cp_rated) / 1000.0
                    if pm_kw > pr_kw:
                        pm_kw = pr_kw
                    t2_sub += (w_gl[j] * scale_r3) * pm_kw * pdf
                cdf_hi = 1.0 - math.exp(-((v_hi * inv_c) ** k_m))
                term2 = t2_sub + pr_kw * (cdf_out - cdf_hi)
            mo_kwh = (term1 + term2) * (1.0 - calm_arr[m]) * (1.0 - loss_fraction) * hours_arr[m]
            aep_kwh += mo_kwh
            mo_kw = mo_kwh / hours_arr[m]
            if mo_kw > unit_eq_kw:
                unit_eq_kw = mo_kw

    pr = pr_kw * 1000.0
    two_r = 2.0 * r
    blade = 3.0 * max(0.0, (0.4019 * r**3 - 955.24 + 2.7445 * r**2.5025) / 0.72) * ppi_blade * tech_capex
    gearbox = (16.45 * (0.001 * pr) ** 1.249) * ppi_gearbox * tech_capex
    lss = max(0.0, 0.01 * (two_r**2.887)) * ppi_lss * tech_capex
    bearings = max(0.0, (0.64768 * r / 75.0 - 0.01068672) * (two_r**2.5)) * ppi_bearings * tech_capex
    brake = max(0.0, 1.9894e-3 * pr - 0.1141) * ppi_brake * tech_capex
    gen = (0.065 * pr) * ppi_gen * tech_capex
    vfd = (0.079 * pr) * ppi_vfd * tech_capex
    econ = (0.04 * pr) * ppi_econ * tech_capex
    pitch = (0.480168 * (two_r**2.6578)) * ppi_pitch * tech_capex
    yaw = (0.0678 * (two_r**2.964)) * ppi_yaw * tech_capex
    ctrl = 35000.0 * ppi_ctrl * tech_capex
    hyd = (0.012 * pr) * ppi_hyd * tech_capex
    hub = (2.0061666 * (r**2.53) + 24141.275) * ppi_hub * tech_capex
    nose = max(0.0, 206.09 * r - 2899.185) * ppi_nose * tech_capex
    mainf = (11.9173875 * (two_r**1.953)) * ppi_mainf * tech_capex
    nac = (1.1537e-2 * pr + 3849.7) * ppi_nac * tech_capex
    tower = tower_usd_coeff_2024 * (hub_h**tower_exp)
    found = (303.24 * ((area * hub_h) ** 0.4037)) * ppi_found
    inst = (1.965 * ((2.0 * hub_h * r) ** 1.1736)) * ppi_inst
    bos_linear = bos_linear_usd_per_kw_2024 * pr_kw

    icc = (
        blade
        + gearbox
        + lss
        + bearings
        + brake
        + gen
        + vfd
        + econ
        + pitch
        + yaw
        + ctrl
        + hyd
        + hub
        + nose
        + mainf
        + nac
        + inst
        + tower
        + found
        + bos_linear
    ) * wind_capex_mult
    aep_wh = aep_kwh * 1000.0
    yearly = (0.0107 * pr * tech_opex + 7.0e-6 * aep_wh * tech_opex + 1.08e-6 * aep_wh) * cpi_2002_2024
    return aep_kwh, yearly, icc, unit_eq_kw, g_rated, g_clear, g_sp


@njit
def _build_hourly_wind_into(
    out_wind_hr: np.ndarray,
    r: float,
    pr_kw: float,
    hub_h: float,
    v_10m_hr: np.ndarray,
    t_c_hr: np.ndarray,
    p_kpa_hr: np.ndarray,
    k0_arr: np.ndarray,
    c0_arr: np.ndarray,
    month_hours: np.ndarray,
    a_c: np.ndarray,
    b_c: np.ndarray,
    h0_m: float,
    loss_fraction: float,
    use_empirical_hellmann: bool,
) -> None:
    """Populate `out_wind_hr` (8760,) from preloaded ECCC hourly series without Python/CSV I/O."""
    v_cut_in = wind_mod.V_CUT_IN
    v_rated = wind_mod.V_RATED
    v_cut_out = wind_mod.V_CUT_OUT
    r_dry = wind_mod.R_DRY_AIR
    cheb_scale = 2.0 / (v_rated - v_cut_in)
    cp_rated = _chebval_linear_scalar(1.0, a_c, b_c, pr_kw)

    area = math.pi * r * r
    d_adj = math.exp(-0.297 / 3048.0 * hub_h)
    ln_h0_ratio = math.log(h0_m / 10.0)
    k_num = 1.0 - 0.0881 * ln_h0_ratio
    k_den = 1.0 - 0.0881 * math.log(hub_h / 10.0)
    k_ratio = k_num / k_den
    h_ratio = hub_h / h0_m
    loss_mult = 1.0 - loss_fraction

    t_offset = 0
    for m in range(12):
        n_hrs = month_hours[m]
        k0 = k0_arr[m]
        c0 = c0_arr[m]
        if use_empirical_hellmann:
            alpha = 1.0 / 7.0
            k_adj = k0
        else:
            alpha = (0.37 - 0.0881 * math.log(c0)) / k_num
            k_adj = k0 * k_ratio
        c_adj = c0 * (h_ratio**alpha)
        k_exp = k0 / k_adj

        for h in range(n_hrs):
            t = t_offset + h
            v10 = v_10m_hr[t]
            if v10 <= 0.0:
                out_wind_hr[t] = 0.0
                continue
            vhub = c_adj * ((v10 / c0) ** k_exp)
            if vhub < v_cut_in or vhub > v_cut_out:
                out_wind_hr[t] = 0.0
            elif vhub >= v_rated:
                rho_hub = ((p_kpa_hr[t] * 1000.0) / (r_dry * (t_c_hr[t] + 273.15))) * d_adj
                pm_kw = (0.5 * rho_hub * area * (vhub * vhub * vhub) * cp_rated) / 1000.0
                out_wind_hr[t] = (pr_kw if pm_kw > pr_kw else pm_kw) * loss_mult
            else:
                x_cheb = cheb_scale * (vhub - v_cut_in) - 1.0
                cp_v = _chebval_linear_scalar(x_cheb, a_c, b_c, pr_kw)
                rho_hub = ((p_kpa_hr[t] * 1000.0) / (r_dry * (t_c_hr[t] + 273.15))) * d_adj
                pw = (0.5 * rho_hub * area * (vhub * vhub * vhub) * cp_v) / 1000.0
                if pw < 0.0:
                    pw = 0.0
                elif pw > pr_kw:
                    pw = pr_kw
                out_wind_hr[t] = pw * loss_mult
        t_offset += n_hrs


@njit(parallel=True)
def _evaluate_joint_batch_numba(
    X: np.ndarray,
    # Precomputed geothermal evaluation arrays from CoolProp worker pool
    geo_valid: np.ndarray,
    geo_ann_u: np.ndarray,
    geo_om_u: np.ndarray,
    geo_cap_u: np.ndarray,
    geo_em_u: np.ndarray,
    geo_unit_min_kw: np.ndarray,
    geo_net_kw_mat: np.ndarray,
    geo_g_swing: np.ndarray,
    geo_g_pump: np.ndarray,
    geo_capex_mult: float,
    # Wind resource, quadrature, Chebyshev & cost constants
    k0_arr: np.ndarray,
    c0_arr: np.ndarray,
    calm_arr: np.ndarray,
    rho_stn_arr: np.ndarray,
    hours_arr: np.ndarray,
    month_hours_int: np.ndarray,
    month_of_hour: np.ndarray,
    v_10m_hr: np.ndarray,
    t_c_hr: np.ndarray,
    p_kpa_hr: np.ndarray,
    v_gl: np.ndarray,
    w_gl: np.ndarray,
    cp_a_gl: np.ndarray,
    cp_b_gl: np.ndarray,
    cp_a_rated: float,
    cp_b_rated: float,
    a_c: np.ndarray,
    b_c: np.ndarray,
    h0_m: float,
    min_clearance_m: float,
    rho_stn_mean: float,
    ppi_blade: float,
    ppi_gearbox: float,
    ppi_lss: float,
    ppi_bearings: float,
    ppi_brake: float,
    ppi_gen: float,
    ppi_vfd: float,
    ppi_econ: float,
    ppi_pitch: float,
    ppi_yaw: float,
    ppi_ctrl: float,
    ppi_hyd: float,
    ppi_hub: float,
    ppi_nose: float,
    ppi_mainf: float,
    ppi_nac: float,
    ppi_inst: float,
    ppi_found: float,
    bos_linear_usd_per_kw_2024: float,
    tower_usd_coeff_2024: float,
    tower_exp: float,
    tech_capex: float,
    tech_opex: float,
    cpi_2002_2024: float,
    wind_loss_fraction: float,
    wind_capex_mult: float,
    use_empirical_hellmann: bool,
    wind_intensity_g_kwh: float,
    # Solar unit scalars & hourly profile
    pv_ann_u: float,
    pv_om_u: float,
    pv_cap_u: float,
    pv_em_u: float,
    unit_pv_eq_kw: float,
    pv_hr: np.ndarray,
    # SMR scalars
    smr_ann_per_mw: float,
    smr_cap_fixed: float,
    smr_cap_per_mw: float,
    smr_om_fixed: float,
    smr_om_var_per_mw: float,
    smr_intensity: float,
    smr_op_frac: float,
    smr_min_frac: float,
    geo_op_frac: float,
    smr_module_mw: float,
    # Load & BESS
    peak_demand_kw: float,
    annual_demand: float,
    load_kw_hr: np.ndarray,
    batt_dur_h: float,
    batt_dod: float,
    batt_eta: float,
    batt_min_mw: float,
    batt_max_mw: float,
    batt_min_dur_h: float,
    batt_max_dur_h: float,
    batt_a: float,
    batt_b: float,
    batt_cinf: float,
    batt_f: float,
    batt_h: float,
    batt_e: float,
    batt_om_c: float,
    batt_om_d: float,
    batt_om_e: float,
    batt_cpi: float,
    batt_pv_repl_mult: float,
    batt_em_g_per_kwh_yr: float,
    # Social, dispatch & diesel scalars
    acc_wind: float,
    acc_solar: float,
    acc_geo: float,
    acc_nuclear: float,
    acc_diesel: float,
    hourly_dispatch: bool,
    empirical_wind: bool,
    diesel_capex_kw: float,
    diesel_capex_mult: float,
    diesel_fixed_kw: float,
    diesel_var_kwh: float,
    diesel_wtw_g_per_kwh: float,
    diesel_mfg_total_g: float,
    diesel_base_genset_kw: float,
    lifetime_years: int,
    discount_rate: float,
    diesel_overhaul_hours: float,
    diesel_overhaul_frac: float,
    crf_val: float,
    diesel_lcoe: float,
    enforce_diesel_ceiling: bool,
    diesel_limit: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Evaluate a JointIdealMix population in parallel across Numba threads."""
    n = X.shape[0]
    F = np.empty((n, 3), dtype=np.float64)
    G = np.empty((n, 7 + int(diesel_limit >= 0.0)), dtype=np.float64)

    for i in prange(n):
        n_turbines = int(np.rint(X[i, 0]))
        pv_m2 = X[i, 1] * 1.0e6
        n_geoplants = int(np.rint(X[i, 2]))
        smr_mw = X[i, 3]
        if smr_module_mw > 0.0:
            smr_mw = np.rint(smr_mw / smr_module_mw) * smr_module_mw

        wind_r = X[i, 4]
        wind_pr_kw = X[i, 5]
        wind_h = X[i, 6]

        # 1. Wind turbine physics & AEP (skipped when n_turbines == 0)
        wind_hr_i = np.zeros(8760, dtype=np.float64)
        if n_turbines > 0:
            if hourly_dispatch or empirical_wind:
                _build_hourly_wind_into(
                    wind_hr_i,
                    wind_r,
                    wind_pr_kw,
                    wind_h,
                    v_10m_hr,
                    t_c_hr,
                    p_kpa_hr,
                    k0_arr,
                    c0_arr,
                    month_hours_int,
                    a_c,
                    b_c,
                    h0_m,
                    wind_loss_fraction,
                    use_empirical_hellmann,
                )
            energy_profile = wind_hr_i if empirical_wind else None
            w_ann_u, w_om_u, w_cap_u, unit_wind_eq_kw, g_wind_rated, g_wind_clear, g_wind_sp = _eval_wind_design(
                wind_r,
                wind_pr_kw,
                wind_h,
                k0_arr,
                c0_arr,
                calm_arr,
                rho_stn_arr,
                hours_arr,
                v_gl,
                w_gl,
                cp_a_gl,
                cp_b_gl,
                cp_a_rated,
                cp_b_rated,
                h0_m,
                min_clearance_m,
                rho_stn_mean,
                ppi_blade,
                ppi_gearbox,
                ppi_lss,
                ppi_bearings,
                ppi_brake,
                ppi_gen,
                ppi_vfd,
                ppi_econ,
                ppi_pitch,
                ppi_yaw,
                ppi_ctrl,
                ppi_hyd,
                ppi_hub,
                ppi_nose,
                ppi_mainf,
                ppi_nac,
                ppi_inst,
                ppi_found,
                bos_linear_usd_per_kw_2024,
                tower_usd_coeff_2024,
                tower_exp,
                tech_capex,
                tech_opex,
                cpi_2002_2024,
                wind_loss_fraction,
                wind_capex_mult,
                use_empirical_hellmann,
                energy_profile,
            )
            wind_ann = n_turbines * w_ann_u
            wind_om = n_turbines * w_om_u
            wind_cap = n_turbines * w_cap_u
            wind_em = wind_intensity_g_kwh * wind_ann
        else:
            wind_ann = 0.0
            wind_om = 0.0
            wind_cap = 0.0
            wind_em = 0.0
            unit_wind_eq_kw = 0.0
            g_wind_rated = -1.0
            g_wind_clear = -1.0
            g_wind_sp = -1.0

        # 2. Geothermal ORC failure guard when n_geoplants > 0
        if n_geoplants > 0 and not geo_valid[i]:
            F[i, 0] = 1.0e6
            F[i, 1] = 1.0e6
            F[i, 2] = 100.0
            G[i, 0] = 1.0e6 if enforce_diesel_ceiling else -1.0
            G[i, 1] = 1.0
            G[i, 2] = g_wind_rated
            G[i, 3] = g_wind_clear
            G[i, 4] = 1.0e6
            G[i, 5] = 1.0e6
            G[i, 6] = g_wind_sp
            if diesel_limit >= 0.0:
                G[i, 7] = 1.0
            continue

        if n_geoplants > 0:
            geo_ann = n_geoplants * geo_ann_u[i]
            geo_om = n_geoplants * geo_om_u[i]
            geo_cap = n_geoplants * geo_cap_u[i] * geo_capex_mult
            geo_em = geo_em_u[i] * geo_ann
            unit_g_min_kw = geo_unit_min_kw[i]
            g_geo_swing = geo_g_swing[i]
            g_geo_pump = geo_g_pump[i]
        else:
            geo_ann = 0.0
            geo_om = 0.0
            geo_cap = 0.0
            geo_em = 0.0
            unit_g_min_kw = 0.0
            g_geo_swing = -1.0
            g_geo_pump = -1.0

        # 3. Solar PV & SMR
        pv_ann = pv_m2 * pv_ann_u
        pv_om = pv_m2 * pv_om_u
        pv_cap = pv_m2 * pv_cap_u
        pv_em = pv_em_u * pv_ann

        smr_cap_kw = smr_mw * 1000.0
        smr_ann = smr_mw * smr_ann_per_mw
        if smr_mw > 0.0:
            smr_cap = smr_cap_fixed + smr_mw * smr_cap_per_mw
            smr_om = smr_om_fixed + smr_mw * smr_om_var_per_mw
        else:
            smr_cap = 0.0
            smr_om = 0.0
        smr_em = smr_intensity * smr_ann

        # 4. LFP battery availability sizing & PNNL cost regression (clamped [1,1000] MW, [2,100] h)
        p_wind = n_turbines * unit_wind_eq_kw
        p_solar = pv_m2 * unit_pv_eq_kw
        p_geo = n_geoplants * unit_g_min_kw
        p_fixed = smr_op_frac * smr_cap_kw + geo_op_frac * p_geo
        p_rem = peak_demand_kw - p_fixed
        p_vre = p_wind + p_solar
        p_batt = p_rem if p_rem < p_vre else p_vre
        if p_batt < 0.0:
            p_batt = 0.0
        dur = batt_dur_h
        if X.shape[1] == 13:
            p_batt = X[i, 11] * 1000.0
            dur = X[i, 12]

        if p_batt <= 0.0:
            capex_batt = 0.0
            yearly_batt = 0.0
            batt_em = 0.0
        else:
            p_mw = p_batt / 1000.0
            if p_mw < batt_min_mw:
                p_mw = batt_min_mw
            elif p_mw > batt_max_mw:
                p_mw = batt_max_mw
            d_safe = dur
            if d_safe < batt_min_dur_h:
                d_safe = batt_min_dur_h
            elif d_safe > batt_max_dur_h:
                d_safe = batt_max_dur_h
            inst_per_kwh = (
                batt_a / (d_safe + batt_b)
                + batt_cinf
                + batt_e / (math.log(p_mw) + batt_f)
                + batt_h * (d_safe * d_safe)
            ) * batt_cpi
            capex_batt = (p_batt * dur * inst_per_kwh) * batt_pv_repl_mult
            om_per_kw = (batt_om_c * (d_safe**batt_om_d) * (p_mw ** (-batt_om_e))) * batt_cpi
            yearly_batt = (
                (om_per_kw / batt_max_dur_h) * (p_batt * dur)
                if dur > batt_max_dur_h
                else om_per_kw * p_batt
            )
            batt_em = p_batt * dur * batt_em_g_per_kwh_yr

        clean_ann = wind_ann + pv_ann + geo_ann + smr_ann
        total_capex = wind_cap + pv_cap + geo_cap + smr_cap + capex_batt
        total_om = wind_om + pv_om + geo_om + smr_om + yearly_batt
        total_em = wind_em + pv_em + geo_em + smr_em + batt_em

        # 5. Chronological 8,760-h merit-order dispatch with BESS SoC & residual backup diesel
        diesel_kwh = 0.0
        if hourly_dispatch:
            geo_hr_i = np.zeros(8760, dtype=np.float64)
            if n_geoplants > 0:
                for t in range(8760):
                    val = geo_net_kw_mat[i, month_of_hour[t]]
                    geo_hr_i[t] = (val if val > 0.0 else 0.0) * geo_op_frac

            usable_batt_kwh = p_batt * dur * batt_dod
            smr_kw_net = smr_cap_kw * smr_op_frac
            d_kwh, d_max_kw, _, _, _, _, del_w, del_s, del_g, del_n = dispatch_mod.simulate_hourly_dispatch(
                n_turbines,
                pv_m2,
                n_geoplants,
                smr_kw_net,
                wind_hr_i,
                pv_hr,
                geo_hr_i,
                load_kw_hr,
                usable_batt_kwh,
                p_batt,
                batt_eta,
                None,
                smr_min_frac,
            )
            diesel_kwh = d_kwh
            tot_acc = (
                acc_wind * del_w
                + acc_solar * del_s
                + acc_geo * del_g
                + acc_nuclear * del_n
                + acc_diesel * diesel_kwh
            )
            if diesel_kwh > 0.0 or d_max_kw > 0.0:
                eq_hrs = (diesel_kwh / d_max_kw) if d_max_kw > 0.0 else 0.0
                ov_mult = diesel_mod.diesel_pv_capex_multiplier(
                    eq_hrs,
                    lifetime_years,
                    discount_rate,
                    diesel_overhaul_hours,
                    diesel_overhaul_frac,
                )
                total_capex += d_max_kw * diesel_capex_kw * diesel_capex_mult * ov_mult
                total_om += d_max_kw * diesel_fixed_kw + diesel_kwh * diesel_var_kwh
                mfg_g_yr = (
                    (diesel_mfg_total_g * (d_max_kw / diesel_base_genset_kw) / float(lifetime_years))
                    if d_max_kw > 0.0
                    else 0.0
                )
                total_em += diesel_wtw_g_per_kwh * diesel_kwh + mfg_g_yr
            social_dis = (1.0 - tot_acc / annual_demand) * 100.0 if annual_demand > 0.0 else 100.0
        else:
            tot_acc = (
                acc_wind * wind_ann
                + acc_solar * pv_ann
                + acc_geo * geo_ann
                + acc_nuclear * smr_ann
            )
            social_dis = (1.0 - tot_acc / clean_ann) * 100.0 if clean_ann > 0.0 else 100.0

        # 6. Objectives & 7 constraints
        lcoe = (total_capex * crf_val + total_om) / annual_demand
        intensity = total_em / annual_demand

        F[i, 0] = lcoe
        F[i, 1] = intensity
        F[i, 2] = social_dis
        G[i, 0] = (lcoe - diesel_lcoe) if enforce_diesel_ceiling else -1.0
        G[i, 1] = 1.0 - clean_ann
        G[i, 2] = g_wind_rated
        G[i, 3] = g_wind_clear
        G[i, 4] = g_geo_swing
        G[i, 5] = g_geo_pump
        G[i, 6] = g_wind_sp
        if diesel_limit >= 0.0:
            G[i, 7] = diesel_kwh / annual_demand - diesel_limit

    return F, G


# ===========================================================================
# 2. Geothermal Live CoolProp Evaluator + Multiprocess Worker + Safe LRU Cache
# ===========================================================================

_JOINT_GEO_PLANT: geo_mod.GeothermalPlantModel | None = None
_JOINT_GEO_LIFETIME: int = DEFAULT_LIFETIME_YEARS
_JOINT_GEO_N_WELLS: int = 2


def _init_joint_geo_worker(
    plant: geo_mod.GeothermalPlantModel,
    lifetime: int,
    n_wells: int,
) -> None:
    """Populate process-local GeothermalPlantModel once per spawned worker (bypasses CoolProp GIL)."""
    global _JOINT_GEO_PLANT, _JOINT_GEO_LIFETIME, _JOINT_GEO_N_WELLS
    _JOINT_GEO_PLANT = plant
    _JOINT_GEO_LIFETIME = int(lifetime)
    _JOINT_GEO_N_WELLS = int(n_wells)


def _eval_joint_geo_worker_chunk(
    items: list[tuple[str, float, float, float]],
) -> list[tuple[bool, float, float, float, float, float, np.ndarray, float, float]]:
    """Evaluate a chunk of (fluid, depth_m, m_dot, p3_frac) candidates inside a CoolProp worker process."""
    assert _JOINT_GEO_PLANT is not None
    return [
        _evaluate_geo_design(
            _JOINT_GEO_PLANT,
            fl,
            d_m,
            m_dot,
            p3_frac=p3_f,
            lifetime=_JOINT_GEO_LIFETIME,
            n_wells=_JOINT_GEO_N_WELLS,
        )
        for fl, d_m, m_dot, p3_f in items
    ]


def _evaluate_geo_design(
    plant: geo_mod.GeothermalPlantModel,
    fluid: str,
    depth_m: float,
    m_dot: float,
    *,
    p3_frac: float | None = None,
    lifetime: int,
    n_wells: int,
) -> tuple[bool, float, float, float, float, float, np.ndarray, float, float]:
    """Evaluate one (fluid, depth_m, m_dot, p3_frac) geothermal binary ORC design via live CoolProp."""
    try:
        annual_kwh, monthly_profile, peak = plant.annual_power_by_month(
            fluid, depth_m, m_dot, p3_frac=p3_frac
        )
        net_arr = np.array([float(m["net_kW"]) for m in monthly_profile], dtype=np.float64)
        kw_peak = float(np.max(net_arr))
        kw_low = float(np.min(net_arr))
        swing_pct = ((kw_peak - kw_low) / kw_low) * 100.0 if kw_low > 0.0 else float("inf")

        if (
            annual_kwh <= 0.0
            or not math.isfinite(swing_pct)
            or peak["brk"] is None
            or peak["meta"] is None
        ):
            return _INVALID_GEO_RESULT

        p_orc_kw = float(peak["brk"]["P_orc_net_kW"])
        p_gross_kw = float(peak["brk"]["P_gross_kW"])
        d_pump_m = float(peak["meta"]["pump_setting_depth_m"])
        if not math.isfinite(d_pump_m) or p_orc_kw <= 0.0 or p_gross_kw <= 0.0:
            return _INVALID_GEO_RESULT

        total_cap, geo_cap, orc_cap = plant.capex(depth_m, m_dot, p_orc_kw, peak["meta"], peak["brk"])
        total_om, *_ = plant.yearly_om(
            p_orc_kw, orc_cap, geo_cap, m_brine_prod_per_well=m_dot, depth_m=depth_m
        )
        if not (math.isfinite(total_cap) and math.isfinite(total_om)):
            return _INVALID_GEO_RESULT

        n_drilled_lca = plant.drilled_well_count() if plant.egs_mode else float(n_wells)
        n_stim_lca = (float(plant.n_inj_wells) / geo_constants.EGS_STIM_SUCCESS_RATE) if plant.egs_mode else 0.0
        geo_intensity = geo_mod.egs_intensity_g_per_kwh(
            depth_m,
            float(lifetime),
            float(plant.n_prod_wells) * m_dot,
            p_orc_kw,
            annual_kwh,
            n_wells=n_drilled_lca,
            n_stim_wells=n_stim_lca,
            fluid=fluid,
            p_gross_kw=p_gross_kw,
            lca_sf=(1.0 if plant.egs_mode else geo_mod.LCA_SF),
        )
        if not math.isfinite(geo_intensity):
            return _INVALID_GEO_RESULT

        g_swing = float(swing_pct - GEOTHERMAL_SWING_LIMIT_PCT)
        g_pump = float(d_pump_m - geo_constants.LINESHAFT_MAX_DEPTH_M)
        return (
            True,
            float(annual_kwh),
            float(total_om),
            float(total_cap),
            float(geo_intensity),
            float(kw_low),
            net_arr,
            g_swing,
            g_pump,
        )
    except Exception:
        return _INVALID_GEO_RESULT


# ===========================================================================
# 3. Joint Problem (`JointIdealMix`)
# ===========================================================================


class JointIdealMix(Problem):
    """3-objective joint system + hardware microgrid optimization problem."""

    def __init__(
        self,
        site: SiteConfig,
        *,
        lifetime: int = DEFAULT_LIFETIME_YEARS,
        discount_rate: float = DEFAULT_DISCOUNT_RATE,
        capex_multipliers: dict[str, float] | None = None,
        enforce_diesel_ceiling: bool = True,
        hourly_dispatch: bool = True,
        empirical_wind: bool | None = None,
        screen_emissions: bool = False,
        max_diesel_backup_frac: float | None = None,
        stage1_dir: Path | None = None,
        smr_module_mw: float = nuclear_mod.SMR_MODULE_MW,
        n_processes: int = 1,
        geo_workers: int | None = None,
        batt_duration_h: float | None = None,
        social_weights: dict[str, float] | None = None,
        wind_loss_fraction: float = 0.0,
        use_hellmann: bool = False,
        geo_cache_maxsize: int = 65_536,
        free_storage: bool = False,
        smr_min_frac: float = nuclear_mod.MIN_OUTPUT_FRACTION,
        **kwargs: Any,
    ) -> None:
        if max_diesel_backup_frac is not None and (not hourly_dispatch or not 0 <= max_diesel_backup_frac <= 1):
            raise ValueError("Annual diesel share requires hourly dispatch and a fraction in [0, 1]")
        self.max_diesel_backup_frac = max_diesel_backup_frac
        kwargs.pop("elementwise_runner", None)
        super().__init__(
            n_var=11 + 2 * int(free_storage),
            n_obj=3,
            n_ieq_constr=7 + int(max_diesel_backup_frac is not None) + int(screen_emissions),
            xl=np.array([*JOINT_XL, *([lithium_mod.FREE_POWER_MW[0], lithium_mod.FREE_DURATION_H[0]] if free_storage else [])], dtype=float),
            xu=np.array([*JOINT_XU, *([lithium_mod.FREE_POWER_MW[1], lithium_mod.FREE_DURATION_H[1]] if free_storage else [])], dtype=float),
            **kwargs,
        )
        self.fluids = geo_mod.active_fluids()
        self.xu[7] = len(self.fluids) - 0.500001
        self.screen_emissions = screen_emissions
        self.smr_min_frac = float(smr_min_frac)
        self.site = site
        self.lifetime = int(lifetime)
        self.discount_rate = float(discount_rate)
        self.capex_multipliers: dict[str, float] = {
            k: float(v) for k, v in (capex_multipliers or {}).items()
        }
        self.enforce_diesel_ceiling = bool(enforce_diesel_ceiling)
        self.hourly_dispatch = bool(hourly_dispatch)
        self.smr_module_mw = float(smr_module_mw)
        self.n_processes = max(1, int(n_processes))
        self.geo_workers = (
            max(1, int(geo_workers)) if geo_workers is not None else min(self.n_processes, 32)
        )
        self.wind_loss_fraction = float(wind_loss_fraction)
        self.use_hellmann = bool(use_hellmann)
        self.geo_cache_maxsize = max(0, int(geo_cache_maxsize))

        self.social_weights: dict[str, float] = dict(social_mod.ACCEPTANCE)
        if social_weights is not None:
            self.social_weights.update({str(k): float(v) for k, v in social_weights.items()})

        explicit_s1 = stage1_dir is not None
        s1_dir = site.stage1_dir if stage1_dir is None else Path(stage1_dir)
        self.stage1_dir = s1_dir

        # 1. Preload Solar PV unit artifact + 8,760-h unit PV profile
        pv_path = s1_dir / "unit_panel.json"
        if not pv_path.is_file():
            if explicit_s1:
                raise FileNotFoundError(f"Missing unit_panel.json in explicit stage1_dir: {s1_dir}")
            pv_path = site.stage1_dir / "unit_panel.json"
        pv_json = json.loads(pv_path.read_text(encoding="utf-8"))
        pv_raw = pv_json["Monthly Energy Output (kWh)"]
        pv_monthly_dict = {
            m: float(pv_raw[m] if m in pv_raw else pv_raw[MONTH_ABBR[i]])
            for i, m in enumerate(MONTHS_ORDERED, start=1)
        }
        self._pv_annual_kwh = float(pv_json["Annual Energy Output (kWh)"])
        self._pv_monthly_kwh = np.array([pv_monthly_dict[m] for m in MONTHS_ORDERED], dtype=np.float64)
        self._pv_capex_usd = float(pv_json["Initial Capital Cost (USD)"])
        self._pv_om_usd = float(pv_json["Annual O&M Cost (USD/year)"])
        self._pv_intensity_g_kwh = float(pv_json["Emissions Intensity (g CO2e/kWh)"])
        self._unit_pv_eq_kw = eq_kw_from_monthly_dict(pv_monthly_dict)

        if self.hourly_dispatch:
            pv_s1_dir = pv_path.parent
            self._pv_hr = np.ascontiguousarray(
                dispatch_mod.build_site_hourly_pv_kw_per_m2(site, stage1_dir=pv_s1_dir),
                dtype=np.float64,
            )
        else:
            self._pv_hr = np.zeros(1, dtype=np.float64)

        # 2. Preload Wind Weibull CSV/params, Chebyshev coeffs, quadrature nodes & 8,760-h ECCC weather
        weibull_csv = s1_dir / "weibull_parameters_summary.csv"
        if not weibull_csv.is_file():
            if explicit_s1:
                raise FileNotFoundError(
                    f"Missing weibull_parameters_summary.csv in explicit stage1_dir: {s1_dir}"
                )
            weibull_csv = site.stage1_dir / "weibull_parameters_summary.csv"
        self.monthly_weibull = wind_mod.load_monthly_weibull_csv(weibull_csv)
        self.monthly_calm_frac, self.monthly_rho_stn = wind_mod.load_monthly_wind_extras_csv(weibull_csv)
        self._k0_arr = np.ascontiguousarray([self.monthly_weibull[m][0] for m in MONTHS_ORDERED], dtype=np.float64)
        self._c0_arr = np.ascontiguousarray([self.monthly_weibull[m][1] for m in MONTHS_ORDERED], dtype=np.float64)
        self._calm_arr = np.ascontiguousarray([self.monthly_calm_frac[m] for m in MONTHS_ORDERED], dtype=np.float64)
        self._rho_stn_arr = np.ascontiguousarray([self.monthly_rho_stn[m] for m in MONTHS_ORDERED], dtype=np.float64)
        self._rho_stn_mean = float(np.mean(self._rho_stn_arr))
        self._hours_arr = np.ascontiguousarray(DAYS_ARRAY * 24.0, dtype=np.float64)

        self._cheb_a, self._cheb_b = wind_mod.load_chebyshev_coeffs()
        self._cheb_a = np.ascontiguousarray(self._cheb_a, dtype=np.float64)
        self._cheb_b = np.ascontiguousarray(self._cheb_b, dtype=np.float64)

        nodes, weights = leggauss(128)
        half = 0.5 * (wind_mod.V_RATED - wind_mod.V_CUT_IN)
        mid = 0.5 * (wind_mod.V_RATED + wind_mod.V_CUT_IN)
        self._v_gl = np.ascontiguousarray(half * nodes + mid, dtype=np.float64)
        self._w_gl = np.ascontiguousarray(half * weights, dtype=np.float64)
        x_gl = wind_mod.scale_to_cheb(self._v_gl)
        self._cp_a_gl = np.ascontiguousarray(chebval(x_gl, self._cheb_a), dtype=np.float64)
        self._cp_b_gl = np.ascontiguousarray(chebval(x_gl, self._cheb_b), dtype=np.float64)
        x_rated = float(wind_mod.scale_to_cheb(wind_mod.V_RATED))
        self._cp_a_rated = float(chebval(x_rated, self._cheb_a))
        self._cp_b_rated = float(chebval(x_rated, self._cheb_b))

        self._wind_intensity_g_kwh, _ = wind_mod.wind_emissions_intensity_for_site(
            self.monthly_weibull,
            h_ref=site.wind.anemometer_height_m,
            lifetime=float(self.lifetime),
            monthly_calm_frac=self.monthly_calm_frac,
            loss_fraction=self.wind_loss_fraction,
            use_hellmann=self.use_hellmann,
        )
        self._v_10m_hr, self._t_c_hr, self._p_kpa_hr = _preload_wind_weather_arrays(site)

        if empirical_wind is None:
            design_file = s1_dir / "optimized_turbine.json"
            empirical_wind = (json.loads(design_file.read_text()).get("Use Empirical Hourly", False)
                              if design_file.exists() else True)
        self.empirical_wind = empirical_wind
        if empirical_wind:
            from mine_energy.optimization.stage1_wind import empirical_wind_intensity
            self._wind_intensity_g_kwh, _ = empirical_wind_intensity(
                self._v_10m_hr, self.monthly_weibull, site.wind.anemometer_height_m,
                lifetime, self.wind_loss_fraction, self.use_hellmann)

        # 3. Preload GeothermalPlantModel (fits MonotoneRBFKRR & drilling curve once)
        self.geo_plant = geo_mod.GeothermalPlantModel.from_site(
            site.geothermal,
            site.temp_data_dir / "monthly_mean_temp.csv",
        )
        self._geo_cache: OrderedDict[
            tuple[int, float, float, float],
            tuple[bool, float, float, float, float, float, np.ndarray, float, float],
        ] = OrderedDict()
        self._geo_cache_lock = threading.Lock()
        # Use spawn ProcessPoolExecutor to bypass CoolProp Python GIL & avoid fork-after-Numba deadlocks
        self._executor: ProcessPoolExecutor | None = (
            ProcessPoolExecutor(
                max_workers=self.geo_workers,
                mp_context=multiprocessing.get_context("spawn"),
                initializer=_init_joint_geo_worker,
                initargs=(self.geo_plant, self.lifetime, self.site.geothermal.n_wells),
            )
            if self.geo_workers > 1
            else None
        )

        # 4. Preload Victor Mine 8,760-h electrical demand & baseline diesel
        if site.demand.load_profile_path is not None:
            self.load_kw_hr = np.ascontiguousarray(
                load_hourly_mine_load_kw(site.demand.load_profile_path),
                dtype=np.float64,
            )
            self.annual_demand = float(np.sum(self.load_kw_hr))
            self.peak_demand_kw = float(np.max(self.load_kw_hr))
            self.monthly_demand = np.ascontiguousarray(
                monthly_mine_consumption_from_hourly(self.load_kw_hr),
                dtype=np.float64,
            )
        else:
            demand_gwh_dict = monthly_mine_consumption(
                diesel_used=site.demand.annual_diesel_litres,
                diesel_prod=site.demand.diesel_kwh_per_litre,
                generator_eff=site.demand.generator_efficiency,
            )
            self.monthly_demand = np.ascontiguousarray(
                [demand_gwh_dict[m] * 1e6 for m in MONTHS_ORDERED],
                dtype=np.float64,
            )
            self.annual_demand = float(np.sum(self.monthly_demand))
            flat_kw = self.annual_demand / 8760.0
            self.load_kw_hr = np.full(8760, flat_kw, dtype=np.float64)
            self.peak_demand_kw = float(flat_kw)

        self.diesel = diesel_mod.DieselGenerator(
            energy_needed=self.annual_demand,
            diesel_conv=site.demand.diesel_kwh_per_litre,
            generator_eff=site.demand.generator_efficiency,
            diesel_price=site.demand.diesel_price_usd_per_litre,
            peak_demand_kw=self.peak_demand_kw,
        )
        diesel_cap_mult = self.capex_multipliers.get("diesel", 1.0)
        self.diesel_capex0 = self.diesel.capex(
            discount_rate=self.discount_rate,
            lifetime=self.lifetime,
            include_overhauls=False,
            capex_multiplier=diesel_cap_mult,
        )
        self.diesel_capex = self.diesel.capex(
            discount_rate=self.discount_rate,
            lifetime=self.lifetime,
            include_overhauls=True,
            capex_multiplier=diesel_cap_mult,
        )
        self.diesel_yearly = self.diesel.yearly()
        self.diesel_lcoe = self.diesel.lcoe(
            discount_rate=self.discount_rate,
            lifetime=self.lifetime,
            capex_multiplier=diesel_cap_mult,
        )
        self.diesel_intensity = self.diesel.emissions_intensity_g_per_kwh(lifetime=self.lifetime)
        self.diesel_wtw_g_per_kwh = float(
            diesel_mod.ECCC_CFR_DIESEL_WTW_G_PER_L
            / (site.demand.diesel_kwh_per_litre * site.demand.generator_efficiency)
        )

        # 5. Precompute BESS & SMR Butcher Table D-2 scalars
        self._batt_duration_h = (
            lithium_mod.smoothing_duration_hours(float(batt_duration_h))
            if batt_duration_h is not None
            else lithium_mod.smoothing_duration_hours()
        )
        self._smr_intensity = nuclear_mod.calculate_emissions_intensity(lifetime_years=self.lifetime)
        self._crf_val = float(crf(self.discount_rate, self.lifetime))

        self._batt_inst_params = lithium_mod.load_installed_cost_params()
        self._batt_om_params = lithium_mod.load_om_cost_params()
        batt_ref = lithium_mod.BatteryModel(
            duration=self._batt_duration_h,
            rating=1000.0,
            installed_params=self._batt_inst_params,
            om_params=self._batt_om_params,
        )
        batt_life = batt_ref.service_life_years()
        batt_n_packs = int(math.ceil(self.lifetime / batt_life - 1e-12)) if self.lifetime > 0 else 0
        batt_pv_factor = sum((1.0 + self.discount_rate) ** (-k * batt_life) for k in range(batt_n_packs))
        self._batt_life_yr = float(batt_life)
        self._batt_pv_repl_mult = float(batt_pv_factor * self.capex_multipliers.get("battery", 1.0))
        self._batt_em_g_per_kwh_yr = float(
            (lithium_mod.LFP_PACK_LCA_KG_PER_KWH * batt_n_packs * 1000.0)
            / float(self.lifetime)
        )

        smr_mult = self.capex_multipliers.get("smr", 1.0)
        smr_fixed_mult = self.capex_multipliers.get("smr_fixed", smr_mult)
        fuel_1mw = nuclear_mod.fuel_batch_u_for_target_power(1.0)
        self._smr_ann_per_mw = float(1000.0 * 8760.0 * nuclear_mod.OPERATIONAL_FRACTION)
        self._smr_cap_fixed = float(nuclear_mod.C_DEV_FIXED_USD * smr_fixed_mult)
        self._smr_cap_per_mw = float(1000.0 * nuclear_mod.CAPEX_OVERNIGHT_PER_KW * smr_mult)
        self._smr_om_fixed = float(nuclear_mod.FOM_FIXED_USD_PER_YR)
        self._smr_om_var_per_mw = float(
            nuclear_mod.calculate_yearly_costs(1000.0, fuel_1mw, fom_fixed_usd_per_yr=0.0)
        )
        self._diesel_var_kwh = float(
            diesel_mod.VARIABLE_COST
            + self.site.demand.diesel_price_usd_per_litre
            / (self.site.demand.diesel_kwh_per_litre * self.site.demand.generator_efficiency)
        )

    def close(self) -> None:
        """Shut down persistent worker pool cleanly."""
        if self._executor is not None:
            self._executor.shutdown(wait=True)
            self._executor = None

    def __enter__(self) -> "JointIdealMix":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def _resolve_geo_batch(
        self,
        n_geoplants: np.ndarray,
        fluid_idx: np.ndarray,
        depth_arr: np.ndarray,
        mdot_arr: np.ndarray,
        p3_frac_arr: np.ndarray,
    ) -> tuple[
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
    ]:
        """Evaluate unique uncached geothermal candidates via multiprocess CoolProp + eviction-safe LRU cache."""
        n = len(n_geoplants)
        geo_valid = np.zeros(n, dtype=np.bool_)
        geo_ann_u = np.zeros(n, dtype=np.float64)
        geo_om_u = np.zeros(n, dtype=np.float64)
        geo_cap_u = np.zeros(n, dtype=np.float64)
        geo_em_u = np.zeros(n, dtype=np.float64)
        geo_unit_min_kw = np.zeros(n, dtype=np.float64)
        geo_net_kw_mat = np.zeros((n, 12), dtype=np.float64)
        geo_g_swing = np.full(n, -1.0, dtype=np.float64)
        geo_g_pump = np.full(n, -1.0, dtype=np.float64)

        misses: dict[tuple[int, float, float, float], tuple[str, float, float, float]] = {}
        miss_indices: dict[tuple[int, float, float, float], list[int]] = {}

        # Pass 1: materialize all cache hits immediately (eviction-safe even when misses > cache maxsize)
        with self._geo_cache_lock:
            for i in range(n):
                if n_geoplants[i] <= 0:
                    continue
                f_i = int(fluid_idx[i])
                d_r = round(float(depth_arr[i]), 6)
                m_r = round(float(mdot_arr[i]), 6)
                p3_r = round(float(p3_frac_arr[i]), 6)
                key = (f_i, d_r, m_r, p3_r)
                cached = self._geo_cache.get(key)
                if cached is not None:
                    self._geo_cache.move_to_end(key)
                    geo_valid[i] = cached[0]
                    geo_ann_u[i] = cached[1]
                    geo_om_u[i] = cached[2]
                    geo_cap_u[i] = cached[3]
                    geo_em_u[i] = cached[4]
                    geo_unit_min_kw[i] = cached[5]
                    geo_net_kw_mat[i, :] = cached[6]
                    geo_g_swing[i] = cached[7]
                    geo_g_pump[i] = cached[8]
                else:
                    if key not in misses:
                        misses[key] = (
                            self.fluids[f_i],
                            d_r,
                            m_r,
                            p3_r,
                        )
                    miss_indices.setdefault(key, []).append(i)

        if misses:
            miss_keys = list(misses.keys())
            miss_args = [misses[k] for k in miss_keys]
            n_wells = self.site.geothermal.n_wells
            lt = self.lifetime

            if self._executor is not None and len(miss_args) > 1:
                n_chunks = min(len(miss_args), self.geo_workers)
                chunk_size = (len(miss_args) + n_chunks - 1) // n_chunks
                chunks = [miss_args[s : s + chunk_size] for s in range(0, len(miss_args), chunk_size)]
                results: list[tuple[bool, float, float, float, float, float, np.ndarray, float, float]] = []
                for chunk_res in self._executor.map(_eval_joint_geo_worker_chunk, chunks):
                    results.extend(chunk_res)
            else:
                results = [
                    _evaluate_geo_design(
                        self.geo_plant,
                        fl,
                        d_m,
                        m_dot,
                        p3_frac=p3_f,
                        lifetime=lt,
                        n_wells=n_wells,
                    )
                    for fl, d_m, m_dot, p3_f in miss_args
                ]

            # Pass 2: write miss results directly into batch arrays (never depends on surviving LRU)
            for k, res in zip(miss_keys, results):
                for idx in miss_indices[k]:
                    geo_valid[idx] = res[0]
                    geo_ann_u[idx] = res[1]
                    geo_om_u[idx] = res[2]
                    geo_cap_u[idx] = res[3]
                    geo_em_u[idx] = res[4]
                    geo_unit_min_kw[idx] = res[5]
                    geo_net_kw_mat[idx, :] = res[6]
                    geo_g_swing[idx] = res[7]
                    geo_g_pump[idx] = res[8]

            if self.geo_cache_maxsize > 0:
                with self._geo_cache_lock:
                    for k, res in zip(miss_keys, results):
                        self._geo_cache[k] = res
                        self._geo_cache.move_to_end(k)
                        while len(self._geo_cache) > self.geo_cache_maxsize:
                            self._geo_cache.popitem(last=False)

        return (
            geo_valid,
            geo_ann_u,
            geo_om_u,
            geo_cap_u,
            geo_em_u,
            geo_unit_min_kw,
            geo_net_kw_mat,
            geo_g_swing,
            geo_g_pump,
        )

    def _evaluate(self, X: np.ndarray, out: dict, *args: Any, **kwargs: Any) -> None:
        X_arr = np.ascontiguousarray(np.atleast_2d(X), dtype=np.float64)
        n_geo = np.rint(X_arr[:, 2]).astype(np.int64)
        fluid_idx = np.clip(np.rint(X_arr[:, 7]), 0, len(self.fluids) - 1).astype(np.int64)

        (
            geo_valid,
            geo_ann_u,
            geo_om_u,
            geo_cap_u,
            geo_em_u,
            geo_unit_min_kw,
            geo_net_kw_mat,
            geo_g_swing,
            geo_g_pump,
        ) = self._resolve_geo_batch(n_geo, fluid_idx, X_arr[:, 8], X_arr[:, 9], X_arr[:, 10])

        ppi = wind_mod.PPI_2002_2024
        m = self.capex_multipliers
        sw = self.social_weights
        F, G = _evaluate_joint_batch_numba(
            X_arr,
            geo_valid,
            geo_ann_u,
            geo_om_u,
            geo_cap_u,
            geo_em_u,
            geo_unit_min_kw,
            geo_net_kw_mat,
            geo_g_swing,
            geo_g_pump,
            m.get("geo", 1.0),
            self._k0_arr,
            self._c0_arr,
            self._calm_arr,
            self._rho_stn_arr,
            self._hours_arr,
            _MONTH_HOURS_INT,
            _MONTH_OF_HOUR,
            self._v_10m_hr,
            self._t_c_hr,
            self._p_kpa_hr,
            self._v_gl,
            self._w_gl,
            self._cp_a_gl,
            self._cp_b_gl,
            self._cp_a_rated,
            self._cp_b_rated,
            self._cheb_a,
            self._cheb_b,
            self.site.wind.anemometer_height_m,
            self.site.wind.min_ground_clearance_m,
            self._rho_stn_mean,
            ppi["blade"],
            ppi["gearbox"],
            ppi["low_speed_shaft"],
            ppi["main_bearings"],
            ppi["mechanical_brake"],
            ppi["generator"],
            ppi["vfd"],
            ppi["electrical_connection"],
            ppi["pitch"],
            ppi["yaw"],
            ppi["control_safety"],
            ppi["hydraulic_cooling"],
            ppi["hub"],
            ppi["nose_cone"],
            ppi["mainframe"],
            ppi["nacelle_cover"],
            ppi["installation"],
            ppi["foundation"],
            wind_mod.BOS_LINEAR_2024_USD_PER_KW,
            wind_mod.WISDEM_TOWER_USD_COEFF_2024,
            wind_mod.WISDEM_TOWER_MASS_EXP,
            wind_mod.TECH_MULT_CAPEX,
            wind_mod.TECH_MULT_OPEX,
            wind_mod.CPI_2002_2024,
            self.wind_loss_fraction,
            m.get("wind", 1.0),
            self.use_hellmann,
            self._wind_intensity_g_kwh,
            self._pv_annual_kwh,
            self._pv_om_usd,
            self._pv_capex_usd * m.get("solar", 1.0),
            self._pv_intensity_g_kwh,
            self._unit_pv_eq_kw,
            self._pv_hr,
            self._smr_ann_per_mw,
            self._smr_cap_fixed,
            self._smr_cap_per_mw,
            self._smr_om_fixed,
            self._smr_om_var_per_mw,
            self._smr_intensity,
            nuclear_mod.OPERATIONAL_FRACTION,
            self.smr_min_frac,
            geo_constants.OPERATIONAL_FRACTION,
            self.smr_module_mw,
            self.peak_demand_kw,
            self.annual_demand,
            self.load_kw_hr,
            self._batt_duration_h,
            lithium_mod.BatteryModel.secondary_dod,
            lithium_mod.BatteryModel.charge_discharge_efficiency,
            lithium_mod.FIT_MIN_POWER_MW,
            lithium_mod.FIT_MAX_POWER_MW,
            lithium_mod.FIT_MIN_DURATION_H,
            lithium_mod.FIT_MAX_DURATION_H,
            self._batt_inst_params[0],
            self._batt_inst_params[1],
            self._batt_inst_params[2],
            self._batt_inst_params[3],
            self._batt_inst_params[4],
            self._batt_inst_params[5],
            self._batt_om_params[0],
            self._batt_om_params[1],
            self._batt_om_params[2],
            lithium_mod.CPI_2023_2024,
            self._batt_pv_repl_mult,
            self._batt_em_g_per_kwh_yr,
            sw["wind"],
            sw["solar"],
            sw["geo"],
            sw["nuclear"],
            sw["diesel"],
            self.hourly_dispatch,
            self.empirical_wind,
            diesel_mod.CAPEX_KW,
            m.get("diesel", 1.0),
            diesel_mod.FIXED_C,
            self._diesel_var_kwh,
            self.diesel_wtw_g_per_kwh,
            diesel_mod.MFG_TOTAL_KG * 1000.0,
            diesel_mod.BASE_GENSET_KW,
            self.lifetime,
            self.discount_rate,
            diesel_mod.OVERHAUL_INTERVAL_HOURS,
            diesel_mod.OVERHAUL_CAPEX_FRACTION,
            self._crf_val,
            self.diesel_lcoe,
            self.enforce_diesel_ceiling,
            -1.0 if self.max_diesel_backup_frac is None else self.max_diesel_backup_frac,
        )
        out["F"] = F
        out["G"] = np.column_stack((G, F[:, 1] - self.diesel_intensity)) if self.screen_emissions else G

    def build_extras_from_X(self, x: np.ndarray, trace=None) -> dict[str, Any]:
        """Compute full cost, emissions, energy, hourly dispatch, and hardware breakdowns for one X."""
        row = np.asarray(x, dtype=np.float64).reshape(-1)
        if row.size != self.n_var:
            raise ValueError(f"Expected {self.n_var} joint decision variables, got shape {row.shape}")
        n_turbines = int(np.rint(row[0]))
        pv_km2 = float(row[1])
        pv_m2 = pv_km2 * 1e6
        n_geoplants = int(np.rint(row[2]))
        smr_mw = float(row[3])
        if self.smr_module_mw > 0.0:
            smr_mw = float(np.rint(smr_mw / self.smr_module_mw) * self.smr_module_mw)

        wind_r = float(row[4])
        wind_pr_kw = float(row[5])
        wind_h = float(row[6])
        fluid_idx = int(np.clip(np.rint(row[7]), 0, len(self.fluids) - 1))
        fluid_name = self.fluids[fluid_idx]
        geo_depth = float(row[8])
        geo_mdot = float(row[9])
        geo_p3_frac = float(row[10])

        m = self.capex_multipliers
        ppi = wind_mod.PPI_2002_2024

        # 1. Wind
        wind_hr_i = np.zeros(8760, dtype=np.float64)
        if n_turbines > 0:
            if self.hourly_dispatch or self.empirical_wind:
                _build_hourly_wind_into(
                    wind_hr_i,
                    wind_r,
                    wind_pr_kw,
                    wind_h,
                    self._v_10m_hr,
                    self._t_c_hr,
                    self._p_kpa_hr,
                    self._k0_arr,
                    self._c0_arr,
                    _MONTH_HOURS_INT,
                    self._cheb_a,
                    self._cheb_b,
                    self.site.wind.anemometer_height_m,
                    self.wind_loss_fraction,
                    self.use_hellmann,
                )
            energy_profile = wind_hr_i if self.empirical_wind else None
            w_ann_u, w_om_u, w_cap_u, unit_wind_eq_kw, g_wind_rated, g_wind_clear, g_wind_sp = _eval_wind_design(
                wind_r,
                wind_pr_kw,
                wind_h,
                self._k0_arr,
                self._c0_arr,
                self._calm_arr,
                self._rho_stn_arr,
                self._hours_arr,
                self._v_gl,
                self._w_gl,
                self._cp_a_gl,
                self._cp_b_gl,
                self._cp_a_rated,
                self._cp_b_rated,
                self.site.wind.anemometer_height_m,
                self.site.wind.min_ground_clearance_m,
                self._rho_stn_mean,
                ppi["blade"],
                ppi["gearbox"],
                ppi["low_speed_shaft"],
                ppi["main_bearings"],
                ppi["mechanical_brake"],
                ppi["generator"],
                ppi["vfd"],
                ppi["electrical_connection"],
                ppi["pitch"],
                ppi["yaw"],
                ppi["control_safety"],
                ppi["hydraulic_cooling"],
                ppi["hub"],
                ppi["nose_cone"],
                ppi["mainframe"],
                ppi["nacelle_cover"],
                ppi["installation"],
                ppi["foundation"],
                wind_mod.BOS_LINEAR_2024_USD_PER_KW,
                wind_mod.WISDEM_TOWER_USD_COEFF_2024,
                wind_mod.WISDEM_TOWER_MASS_EXP,
                wind_mod.TECH_MULT_CAPEX,
                wind_mod.TECH_MULT_OPEX,
                wind_mod.CPI_2002_2024,
                self.wind_loss_fraction,
                m.get("wind", 1.0),
                self.use_hellmann,
                energy_profile,
            )
            wind_ann = n_turbines * w_ann_u
            wind_om = n_turbines * w_om_u
            wind_cap = n_turbines * w_cap_u
            wind_em = self._wind_intensity_g_kwh * wind_ann
        else:
            wind_ann = 0.0
            wind_om = 0.0
            wind_cap = 0.0
            wind_em = 0.0
            unit_wind_eq_kw = 0.0
            g_wind_rated = -1.0
            g_wind_clear = -1.0
            g_wind_sp = -1.0

        # 2. Solar PV
        pv_ann = pv_m2 * self._pv_annual_kwh
        pv_om = pv_m2 * self._pv_om_usd
        pv_cap = pv_m2 * self._pv_capex_usd * m.get("solar", 1.0)
        pv_em = self._pv_intensity_g_kwh * pv_ann

        # 3. Geothermal
        if n_geoplants > 0:
            geo_res = _evaluate_geo_design(
                self.geo_plant,
                fluid_name,
                geo_depth,
                geo_mdot,
                p3_frac=geo_p3_frac,
                lifetime=self.lifetime,
                n_wells=self.site.geothermal.n_wells,
            )
            (
                geo_ok,
                geo_ann_u,
                geo_om_u,
                geo_cap_u,
                geo_em_u,
                unit_geo_min_kw,
                geo_net_kw,
                g_geo_swing,
                g_geo_pump,
            ) = geo_res
            if not geo_ok:
                geo_ann = 0.0
                geo_om = 0.0
                geo_cap = 0.0
                geo_em = 0.0
                unit_geo_min_kw = 0.0
            else:
                geo_ann = n_geoplants * geo_ann_u
                geo_om = n_geoplants * geo_om_u
                geo_cap = n_geoplants * geo_cap_u * m.get("geo", 1.0)
                geo_em = geo_em_u * geo_ann
        else:
            geo_ok = True
            geo_ann = 0.0
            geo_om = 0.0
            geo_cap = 0.0
            geo_em = 0.0
            unit_geo_min_kw = 0.0
            geo_net_kw = _EMPTY_NET_KW
            g_geo_swing = -1.0
            g_geo_pump = -1.0

        # 4. SMR
        fuel_kg = nuclear_mod.fuel_batch_u_for_target_power(smr_mw)
        smr_ann, smr_cap_kw = nuclear_mod.calculate_annual_energy(fuel_kg)
        smr_var_mult = m.get("smr", 1.0)
        smr_fixed_mult = m.get("smr_fixed", smr_var_mult)
        smr_cap = (
            nuclear_mod.C_DEV_FIXED_USD * smr_fixed_mult + smr_cap_kw * nuclear_mod.CAPEX_OVERNIGHT_PER_KW * smr_var_mult
            if smr_cap_kw > 0.0
            else 0.0
        )
        smr_om = nuclear_mod.calculate_yearly_costs(smr_cap_kw, fuel_kg)
        smr_em = self._smr_intensity * smr_ann

        # 5. BESS
        p_wind = n_turbines * unit_wind_eq_kw
        p_solar = pv_m2 * self._unit_pv_eq_kw
        p_geo = n_geoplants * unit_geo_min_kw
        p_fixed = nuclear_mod.OPERATIONAL_FRACTION * smr_cap_kw + geo_constants.OPERATIONAL_FRACTION * p_geo
        p_batt = max(min(self.peak_demand_kw - p_fixed, p_wind + p_solar), 0.0)
        batt_h = self._batt_duration_h
        if row.size == 13:
            p_batt, batt_h = float(row[11]) * 1000.0, float(row[12])

        if p_batt <= 0.0:
            capex_batt0 = 0.0
            capex_batt = 0.0
            yearly_batt = 0.0
            batt_em = 0.0
        else:
            batt = lithium_mod.BatteryModel(
                duration=batt_h,
                rating=p_batt,
                installed_params=self._batt_inst_params,
                om_params=self._batt_om_params,
            )
            batt_mult = m.get("battery", 1.0)
            capex_batt0 = batt.capex() * batt_mult
            capex_batt = batt.pv_capex_with_replacements(
                project_lifetime_years=self.lifetime,
                discount_rate=self.discount_rate,
            ) * batt_mult
            yearly_batt = batt.yearly_cost()
            _, total_tco2e, _ = lithium_mod.pack_mfg_emissions(batt, project_years=self.lifetime)
            batt_em = (total_tco2e * 1e6) / float(self.lifetime)

        clean_ann = wind_ann + pv_ann + geo_ann + smr_ann
        total_capex = wind_cap + pv_cap + geo_cap + smr_cap + capex_batt
        total_om = wind_om + pv_om + geo_om + smr_om + yearly_batt
        total_em = wind_em + pv_em + geo_em + smr_em + batt_em

        # 6. Hourly dispatch
        hourly_summary: dict[str, Any] = {
            "diesel_backup_kwh": 0.0,
            "diesel_backup_pct": 0.0,
            "max_diesel_kw": 0.0,
            "backup_diesel_eq_hrs": 0.0,
            "pre_diesel_lolp_pct": 0.0,
            "diesel_hours": 0,
            "max_consec_deficit_h": 0,
            "curtailed_kwh": 0.0,
            "curtailment_pct": 0.0,
            "batt_discharged_kwh": 0.0,
            "batt_eq_full_cycles": 0.0,
        }
        backup_diesel_capex0 = 0.0
        backup_diesel_capex = 0.0
        backup_diesel_om = 0.0
        backup_diesel_em = 0.0
        backup_diesel_eq_hrs = 0.0
        diesel_kwh = 0.0
        diesel_mult = m.get("diesel", 1.0)
        sw = self.social_weights

        if self.hourly_dispatch:
            geo_hr_i = (
                dispatch_mod.build_site_hourly_geo_kw(geo_net_kw)
                if (n_geoplants > 0 and geo_ok)
                else np.zeros(8760, dtype=np.float64)
            )
            trace = np.empty((8760, 8)) if trace is None else trace
            usable_batt_kwh = p_batt * batt_h * lithium_mod.BatteryModel.secondary_dod
            smr_kw_net = smr_cap_kw * nuclear_mod.OPERATIONAL_FRACTION
            eta_1way = lithium_mod.BatteryModel.charge_discharge_efficiency
            (
                d_kwh,
                d_max_kw,
                curt_kwh,
                d_hrs,
                d_consec,
                b_disch,
                del_w,
                del_s,
                del_g,
                del_n,
            ) = dispatch_mod.simulate_hourly_dispatch(
                n_turbines,
                pv_m2,
                n_geoplants,
                smr_kw_net,
                wind_hr_i,
                self._pv_hr,
                geo_hr_i,
                self.load_kw_hr,
                usable_batt_kwh,
                p_batt,
                eta_1way,
                trace,
                self.smr_min_frac,
            )
            diesel_kwh = float(d_kwh)
            tot_acc = (
                sw["wind"] * del_w
                + sw["solar"] * del_s
                + sw["geo"] * del_g
                + sw["nuclear"] * del_n
                + sw["diesel"] * diesel_kwh
            )
            if diesel_kwh > 0.0 or d_max_kw > 0.0:
                backup_diesel_eq_hrs = (diesel_kwh / d_max_kw) if d_max_kw > 0.0 else 0.0
                ov_mult = diesel_mod.diesel_pv_capex_multiplier(
                    backup_diesel_eq_hrs,
                    self.lifetime,
                    self.discount_rate,
                    diesel_mod.OVERHAUL_INTERVAL_HOURS,
                    diesel_mod.OVERHAUL_CAPEX_FRACTION,
                )
                backup_diesel_capex0 = float(d_max_kw * diesel_mod.CAPEX_KW * diesel_mult)
                backup_diesel_capex = float(backup_diesel_capex0 * ov_mult)
                litres = diesel_kwh / (self.site.demand.diesel_kwh_per_litre * self.site.demand.generator_efficiency)
                backup_diesel_om = float(
                    d_max_kw * diesel_mod.FIXED_C
                    + diesel_kwh * diesel_mod.VARIABLE_COST
                    + litres * self.site.demand.diesel_price_usd_per_litre
                )
                backup_diesel_mfg = (
                    (diesel_mod.MFG_TOTAL_KG * (d_max_kw / diesel_mod.BASE_GENSET_KW) * 1000.0)
                    / float(self.lifetime)
                    if d_max_kw > 0.0
                    else 0.0
                )
                backup_diesel_em = float(self.diesel_wtw_g_per_kwh * diesel_kwh + backup_diesel_mfg)
                total_capex += backup_diesel_capex
                total_om += backup_diesel_om
                total_em += backup_diesel_em

            social_dis = float(social_mod.disagreement_percent(tot_acc, self.annual_demand))
            hourly_clean_kwh = float(np.sum(trace[:, 1]))
            hourly_summary = dispatch_mod.summarize_hourly_dispatch(
                diesel_kwh=diesel_kwh,
                max_diesel_kw=float(d_max_kw),
                curtailed_kwh=float(curt_kwh),
                diesel_hours=int(d_hrs),
                max_consec_diesel_h=int(d_consec),
                batt_discharged_kwh=float(b_disch),
                annual_demand_kwh=self.annual_demand,
                total_clean_kwh=hourly_clean_kwh,
                usable_batt_kwh=usable_batt_kwh,
                eta_1way=eta_1way,
                load_kw_hr=self.load_kw_hr,
            )
            hourly_summary["backup_diesel_eq_hrs"] = float(backup_diesel_eq_hrs)
            ann_w, ann_s, ann_g, ann_n = float(del_w), float(del_s), float(del_g), float(del_n)
            total_ann = float(del_w + del_s + del_g + del_n + diesel_kwh)
        else:
            tot_acc = (
                sw["wind"] * wind_ann
                + sw["solar"] * pv_ann
                + sw["geo"] * geo_ann
                + sw["nuclear"] * smr_ann
            )
            social_dis = float(social_mod.disagreement_percent(tot_acc, clean_ann))
            ann_w, ann_s, ann_g, ann_n = wind_ann, pv_ann, geo_ann, smr_ann
            total_ann = clean_ann

        if n_geoplants > 0 and not geo_ok:
            lcoe = 1.0e6
            intensity = 1.0e6
            social_dis = 100.0
            g_lcoe = 1.0e6 if self.enforce_diesel_ceiling else -1.0
            g_clean = 1.0
        else:
            lcoe = calculate_lcoe(
                total_capex,
                total_om,
                self.annual_demand,
                discount_rate=self.discount_rate,
                lifetime=self.lifetime,
            )
            intensity = total_em / self.annual_demand
            g_lcoe = float(lcoe - self.diesel_lcoe) if self.enforce_diesel_ceiling else -1.0
            g_clean = float(1.0 - clean_ann)

        capex0_total = wind_cap + pv_cap + geo_cap + smr_cap + capex_batt0 + backup_diesel_capex0

        return {
            "X": (
                n_turbines,
                pv_km2,
                n_geoplants,
                smr_mw,
                wind_r,
                wind_pr_kw,
                wind_h,
                fluid_idx,
                geo_depth,
                geo_mdot,
                geo_p3_frac,
            ),
            "F": (lcoe, intensity, social_dis),
            "G": (g_lcoe, g_clean, g_wind_rated, g_wind_clear, g_geo_swing, g_geo_pump, g_wind_sp)
            + ((diesel_kwh / self.annual_demand - self.max_diesel_backup_frac,)
               if self.max_diesel_backup_frac is not None else ())
            + ((intensity - self.diesel_intensity,) if self.screen_emissions else ()),
            "hardware": {
                "wind_R_m": wind_r,
                "wind_Pr_kW": wind_pr_kw,
                "wind_H_m": wind_h,
                "geo_fluid_idx": fluid_idx,
                "geo_fluid": fluid_name,
                "geo_depth_m": geo_depth,
                "geo_mdot_kgs": geo_mdot,
                "geo_p3_frac": geo_p3_frac,
            },
            "annual_kwh": {
                "wind": ann_w,
                "solar": ann_s,
                "geo": ann_g,
                "smr": ann_n,
                "diesel": diesel_kwh,
                "total": total_ann,
            },
            "uncurtailed_kwh": {
                "wind": wind_ann,
                "solar": pv_ann,
                "geo": geo_ann,
                "smr": smr_ann,
                "total": clean_ann,
            },
            "costs": {
                "capex": {
                    "wind": wind_cap,
                    "solar": pv_cap,
                    "geo": geo_cap,
                    "smr": smr_cap,
                    "batt": capex_batt,
                    "backup_diesel": backup_diesel_capex,
                    "total": total_capex,
                    "diesel": self.diesel_capex,
                },
                "capex0": {
                    "wind": wind_cap,
                    "solar": pv_cap,
                    "geo": geo_cap,
                    "smr": smr_cap,
                    "batt": capex_batt0,
                    "backup_diesel": backup_diesel_capex0,
                    "total": capex0_total,
                    "diesel": self.diesel_capex0,
                },
                "diesel_eq_hrs": float(self.diesel.eq_hrs),
                "annual_om": {
                    "wind": wind_om,
                    "solar": pv_om,
                    "geo": geo_om,
                    "smr": smr_om,
                    "batt": yearly_batt,
                    "backup_diesel": backup_diesel_om,
                    "total": total_om,
                    "diesel": self.diesel_yearly,
                },
            },
            "emissions_g_per_year": {
                "wind": wind_em,
                "solar": pv_em,
                "geo": geo_em,
                "smr": smr_em,
                "batt": batt_em,
                "backup_diesel": backup_diesel_em,
                "total": total_em,
            },
            "power_ratings_kw": {
                "wind": p_wind,
                "solar": p_solar,
                "geo": p_geo,
                "smr": smr_cap_kw,
                "batt": p_batt,
                "batt_duration_h": batt_h,
                "batt_energy_mwh": p_batt * batt_h / 1000.0,
                "batt_life_yr": float(self._batt_life_yr),
            },
            "hourly": hourly_summary,
        }


# ===========================================================================
# 4. CSV Persistence & Joint NSGA-II Runner
# ===========================================================================


def save_joint_designs_csv(out_dir: Path, X_nd: np.ndarray, best_idx: int, fluids=geo_constants.COMMON_FLUIDS) -> Path:
    """Write `joint_designs.csv` with hardware design parameters for every ND solution."""
    out_dir.mkdir(parents=True, exist_ok=True)
    x_mat = np.atleast_2d(X_nd)
    rows: list[dict[str, Any]] = []
    for idx, row in enumerate(x_mat):
        f_idx = int(np.clip(np.rint(row[7]), 0, len(fluids) - 1))
        rows.append(
            {
                "id": int(idx),
                "wind_R_m": float(row[4]),
                "wind_Pr_kW": float(row[5]),
                "wind_H_m": float(row[6]),
                "geo_fluid_idx": f_idx,
                "geo_fluid": fluids[f_idx],
                "geo_depth_m": float(row[8]),
                "geo_mdot_kgs": float(row[9]),
                "geo_p3_frac": float(row[10]),
                "is_best": 1 if idx == int(best_idx) else 0,
            }
        )
    df = pd.DataFrame(rows)
    out_path = out_dir / "joint_designs.csv"
    df.to_csv(out_path, index=False)
    return out_path


def run_joint_nsga2(
    site: SiteConfig,
    *,
    pop_size: int = 384,
    n_gen: int = 12_000,
    seed: int = 1,
    n_processes: int = 1,
    weights: tuple[float, float, float] = DEFAULT_MCDM_WEIGHTS,
    out_dir: Path | None = None,
    stage1_dir: Path | None = None,
    discount_rate: float = DEFAULT_DISCOUNT_RATE,
    lifetime: int = DEFAULT_LIFETIME_YEARS,
    capex_multipliers: dict[str, float] | None = None,
    enforce_diesel_ceiling: bool = True,
    max_diesel_backup_frac: float | None = None,
    hourly_dispatch: bool = True,
    time_limit_sec: float | None = None,
    smr_module_mw: float = nuclear_mod.SMR_MODULE_MW,
    geo_workers: int | None = None,
    geo_cache_maxsize: int = 65_536,
    free_storage: bool = True,
    checkpoint_dir: Path | None = None,
    started: float | None = None,
    budget_seconds: float | None = None,
    verbose: bool = True,
) -> dict[str, Any]:
    """Run True Single-Stage Joint NSGA-II, save CSVs, and return summary metadata."""
    s1_path = site.stage1_dir if stage1_dir is None else Path(stage1_dir)
    target_dir = site.cur_sim_dir if out_dir is None else Path(out_dir)

    prev_threads = numba.get_num_threads()
    if n_processes >= 1:
        target_threads = min(int(n_processes), int(numba.config.NUMBA_NUM_THREADS))
        numba.set_num_threads(max(1, target_threads))

    bsf_cb = _BestSoFarCallback(checkpoint_dir, started, budget_seconds)
    problem: JointIdealMix | None = None
    try:
        problem = JointIdealMix(
            site,
            lifetime=lifetime,
            discount_rate=discount_rate,
            capex_multipliers=capex_multipliers,
            enforce_diesel_ceiling=enforce_diesel_ceiling,
            hourly_dispatch=hourly_dispatch,
            screen_emissions=enforce_diesel_ceiling,
            max_diesel_backup_frac=max_diesel_backup_frac,
            stage1_dir=s1_path,
            smr_module_mw=smr_module_mw,
            n_processes=n_processes,
            geo_cache_maxsize=geo_cache_maxsize,
            geo_workers=geo_workers,
            free_storage=free_storage,
        )
        algorithm = NSGA2(
            pop_size=pop_size,
            sampling=LHS(),
            crossover=SBX(prob=0.9, eta=15),
            mutation=PM(eta=20),
            repair=IntegerColumnsRepair(
                int_cols=(0, 2, 7),
                step_cols={3: smr_module_mw} if smr_module_mw > 0.0 else None,
                storage_col=11 if free_storage else None,
            ),
            eliminate_duplicates=True,
        )
        gen_term = get_termination("n_gen", n_gen)
        if time_limit_sec is not None:
            termination = TerminationCollection(gen_term, get_termination("time", float(time_limit_sec)))
        else:
            termination = gen_term

        res = minimize(
            problem,
            algorithm,
            termination,
            seed=seed,
            callback=bsf_cb,
            save_history=False,
            verbose=verbose,
        )
        if bsf_cb.timed_result is not None:
            res.X, res.F = bsf_cb.timed_result
        if res.X is None or res.F is None or not np.size(res.F):
            if checkpoint_dir is not None:
                return dict(site_id=site.site_id, n_nd=0, best_X=None, best_F=None)
            raise RuntimeError(
                f"Joint NSGA-II found no feasible solutions for {site.site_id} in {n_gen} generations."
            )

        x_all = np.atleast_2d(res.X)
        f_all = np.atleast_2d(res.F)
        nd_idx = NonDominatedSorting().do(f_all, only_non_dominated_front=True)
        x_nd = x_all[nd_idx]
        f_nd = f_all[nd_idx]

        extras_nd = [problem.build_extras_from_X(row) for row in x_nd]
        f_nd = np.array([e["F"] for e in extras_nd], dtype=float)
        best_idx = select_nd_index(f_nd, selector=DEFAULT_MCDM_SELECTOR, weights=weights)
        bsf = bsf_cb.to_arrays()

        save_stage2_csvs(target_dir, x_nd[:, :4], f_nd, extras_nd, best_idx, bsf_history=bsf)
        save_joint_designs_csv(target_dir, x_nd, best_idx, problem.fluids)
        if hourly_dispatch:
            save_selected_trace(problem, x_nd[best_idx], target_dir)
    finally:
        if problem is not None:
            problem.close()
        numba.set_num_threads(prev_threads)

    return {
        "site_id": site.site_id,
        "n_nd": len(f_nd),
        "best_idx": best_idx,
        "best_X": x_nd[best_idx].tolist(),
        "best_F": f_nd[best_idx].tolist(),
        "best_hardware": extras_nd[best_idx]["hardware"],
        "best_extras": extras_nd[best_idx],
        "out_dir": str(target_dir),
    }
