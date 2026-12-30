"""Compiled Numba batch kernel for Stage 1B wind turbine Differential Evolution.

Abstracted out of `stage1_wind.py` so the core optimization logic stays easy to read.
Uses 128-point Gauss-Legendre quadrature over [V_CUT_IN, V_RATED] to match
`mine_energy.models.wind.annual_energy_production` (`scipy.integrate.quad`) while
evaluating the full DE population in parallel across Numba threads.

Physics & cost equations mirrored verbatim from `mine_energy.models.wind`:
  - Justus & Mikhail (1976) vertical wind-profile extrapolation
  - IEC 61400-12-1 monthly air density + height adjustment
  - Takle & Brown (1978) hybrid calm-fraction scaling (1 - calm_frac)
  - Fingersh et al. (2006, NREL/TP-500-40566) RNA, foundation, installation & O&M ($10.70/kW-yr LRC)
  - Stehly et al. (2024, NREL/PR-5000-91775) LandBOSSE linear BOS (transport, civil, elec, eng)
  - Moné et al. (2017, NREL/TP-6A20-66861) WISDEM 2015 H^2.0282 tall-tower scaling
"""

from __future__ import annotations

import math

import numpy as np
from numba import njit, prange

from mine_energy.models import wind as wind_mod


@njit(parallel=True)
def eval_turbine_batch_numba(
    X: np.ndarray,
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
    crf_val: float,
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
    loss_fraction: float = 0.0,
    capex_mult: float = 1.0,
    use_empirical_hellmann: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Evaluate LCOE objective F (N, 1) and constraints G (N, 3) for a batch of turbines."""
    n = X.shape[0]
    n_gl = v_gl.shape[0]
    F = np.empty((n, 1), dtype=np.float64)
    G = np.empty((n, 3), dtype=np.float64)
    aep = np.empty(n, dtype=np.float64)

    ln_h0_ratio = math.log(h0_m / 10.0)
    k_num = 1.0 - 0.0881 * ln_h0_ratio
    v_rated = wind_mod.V_RATED
    v_cut_out = wind_mod.V_CUT_OUT
    min_sp_kw_m2 = 0.001 * wind_mod.MIN_SPECIFIC_POWER_W_M2

    for i in prange(n):
        r = X[i, 0]
        pr_kw = X[i, 1]
        hub_h = X[i, 2]

        # ------------------------------------------------------------------
        # 1. Feasibility constraints: g1 (rated power), g2 (tip clearance), g3 (min specific power)
        # ------------------------------------------------------------------
        area = math.pi * r * r
        d_adj = math.exp(-0.297 / 3048.0 * hub_h)
        cp_rated = cp_a_rated + cp_b_rated * pr_kw
        rho_h_mean = rho_stn_mean * d_adj
        p_mech_rated_kw = (0.5 * rho_h_mean * area * (v_rated**3) * cp_rated) / 1000.0
        g1 = pr_kw - p_mech_rated_kw
        g2 = (r + min_clearance_m) - hub_h
        g3 = min_sp_kw_m2 * area - pr_kw

        # ------------------------------------------------------------------
        # 2. Annual Energy Production (12 months, capped Region 2 + rated Region 3)
        # ------------------------------------------------------------------
        k_den = 1.0 - 0.0881 * math.log(hub_h / 10.0)
        k_ratio = k_num / k_den
        h_ratio = hub_h / h0_m

        aep_kwh = 0.0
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
                half_r3 = 0.5 * (v_hi - v_rated)
                scale_r3 = half_r3 / (0.5 * (v_rated - wind_mod.V_CUT_IN))
                t2_sub = 0.0
                for j in range(n_gl):
                    # Map v_gl in [V_CUT_IN, V_RATED] linearly onto [v_rated, v_hi]
                    v = v_rated + (v_gl[j] - wind_mod.V_CUT_IN) * scale_r3
                    vr = v * inv_c
                    vr_km1 = vr ** (k_m - 1.0)
                    pdf = (k_m * inv_c) * vr_km1 * math.exp(-(vr_km1 * vr))
                    pm_kw = (0.5 * rho_hub_m * area * (v * v * v) * cp_rated) / 1000.0
                    if pm_kw > pr_kw:
                        pm_kw = pr_kw
                    t2_sub += (w_gl[j] * scale_r3) * pm_kw * pdf
                cdf_hi = 1.0 - math.exp(-((v_hi * inv_c) ** k_m))
                term2 = t2_sub + pr_kw * (cdf_out - cdf_hi)
            aep_kwh += (term1 + term2) * (1.0 - calm_arr[m]) * hours_arr[m]

        aep_kwh *= 1.0 - loss_fraction

        # ------------------------------------------------------------------
        # 3. NREL 2002->2024 CAPEX, Annual O&M, and LCOE
        # ------------------------------------------------------------------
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

        # Civil/structural + LandBOSSE linear BOS (no tech_capex on BOP)
        tower = tower_usd_coeff_2024 * (hub_h**tower_exp)
        found = (303.24 * ((area * hub_h) ** 0.4037)) * ppi_found
        inst = (1.965 * ((2.0 * hub_h * r) ** 1.1736)) * ppi_inst
        bos_linear = bos_linear_usd_per_kw_2024 * pr_kw

        icc = (
            blade + gearbox + lss + bearings + brake + gen + vfd + econ + pitch + yaw
            + ctrl + hyd + hub + nose + mainf + nac + inst + tower + found + bos_linear
        ) * capex_mult
        aep_wh = aep_kwh * 1000.0
        yearly = (0.0107 * pr * tech_opex + 7.0e-6 * aep_wh * tech_opex + 1.08e-6 * aep_wh) * cpi_2002_2024
        lcoe_val = (icc * crf_val + yearly) / aep_kwh if aep_kwh > 0.0 else 1.0e9

        F[i, 0] = lcoe_val
        aep[i] = aep_kwh
        G[i, 0] = g1
        G[i, 1] = g2
        G[i, 2] = g3

    return F, G, aep


@njit
def _chebval_1d_s1(x: float, c: np.ndarray) -> float:
    """Evaluate 1D Chebyshev series at scalar x using Clenshaw's algorithm."""
    n = c.shape[0]
    if n == 1:
        return c[0]
    if n == 2:
        return c[0] + c[1] * x
    b0 = 0.0
    b1 = 0.0
    b2 = 0.0
    x2 = 2.0 * x
    for idx in range(n - 1, 0, -1):
        b2 = b1
        b1 = b0
        b0 = c[idx] + x2 * b1 - b2
    return c[0] + x * b0 - b1


@njit(parallel=True)
def eval_turbine_empirical_batch_numba(
    X: np.ndarray,
    v_10m_hr: np.ndarray,
    t_c_hr: np.ndarray,
    p_kpa_hr: np.ndarray,
    k0_arr: np.ndarray,
    c0_arr: np.ndarray,
    month_hours_int: np.ndarray,
    a_c: np.ndarray,
    b_c: np.ndarray,
    cp_a_rated: float,
    cp_b_rated: float,
    h0_m: float,
    min_clearance_m: float,
    rho_stn_mean: float,
    crf_val: float,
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
    loss_fraction: float = 0.0,
    capex_mult: float = 1.0,
    use_empirical_hellmann: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Evaluate LCOE directly on 8,760-h gap-filled empirical ECCC speeds (no Weibull quadrature)."""
    n = X.shape[0]
    F = np.empty((n, 1), dtype=np.float64)
    G = np.empty((n, 3), dtype=np.float64)
    aep = np.empty(n, dtype=np.float64)

    ln_h0_ratio = math.log(h0_m / 10.0)
    k_num = 1.0 - 0.0881 * ln_h0_ratio
    v_cut_in = wind_mod.V_CUT_IN
    v_rated = wind_mod.V_RATED
    v_cut_out = wind_mod.V_CUT_OUT
    r_dry = wind_mod.R_DRY_AIR
    min_sp_kw_m2 = 0.001 * wind_mod.MIN_SPECIFIC_POWER_W_M2

    for i in prange(n):
        r = X[i, 0]
        pr_kw = X[i, 1]
        hub_h = X[i, 2]

        area = math.pi * r * r
        d_adj = math.exp(-0.297 / 3048.0 * hub_h)
        cp_rated = cp_a_rated + cp_b_rated * pr_kw
        rho_h_mean = rho_stn_mean * d_adj
        p_mech_rated_kw = (0.5 * rho_h_mean * area * (v_rated**3) * cp_rated) / 1000.0
        g1 = pr_kw - p_mech_rated_kw
        g2 = (r + min_clearance_m) - hub_h
        g3 = min_sp_kw_m2 * area - pr_kw

        k_den = 1.0 - 0.0881 * math.log(hub_h / 10.0)
        k_ratio = k_num / k_den
        h_ratio = hub_h / h0_m

        aep_kwh = 0.0
        offset = 0
        for m in range(12):
            n_hrs = month_hours_int[m]
            k0 = k0_arr[m]
            c0 = c0_arr[m]
            if use_empirical_hellmann:
                alpha = 1.0 / 7.0
                k_adj = k0
            else:
                alpha = (0.37 - 0.0881 * math.log(c0)) / k_num
                k_adj = k0 * k_ratio
            c_adj = c0 * (h_ratio**alpha)
            inv_c0 = 1.0 / c0
            k_exp = k0 / k_adj

            m_sum = 0.0
            for j in range(n_hrs):
                t_idx = offset + j
                v10 = v_10m_hr[t_idx]
                if v10 <= 0.0:
                    continue
                if use_empirical_hellmann:
                    v_hub = v10 * (h_ratio**alpha)
                else:
                    v_hub = c_adj * ((v10 * inv_c0) ** k_exp)
                if v_hub < v_cut_in or v_hub > v_cut_out:
                    continue
                if v_hub >= v_rated:
                    rho_hub = ((p_kpa_hr[t_idx] * 1000.0) / (r_dry * (t_c_hr[t_idx] + 273.15))) * d_adj
                    pm_kw = (0.5 * rho_hub * area * (v_hub * v_hub * v_hub) * cp_rated) / 1000.0
                    m_sum += pr_kw if pm_kw > pr_kw else pm_kw
                else:
                    rho_hub = ((p_kpa_hr[t_idx] * 1000.0) / (r_dry * (t_c_hr[t_idx] + 273.15))) * d_adj
                    xv = 2.0 * (v_hub - v_cut_in) / (v_rated - v_cut_in) - 1.0
                    cp_v = _chebval_1d_s1(xv, a_c) + _chebval_1d_s1(xv, b_c) * pr_kw
                    pm_kw = (0.5 * rho_hub * area * (v_hub * v_hub * v_hub) * cp_v) / 1000.0
                    if pm_kw > pr_kw:
                        pm_kw = pr_kw
                    elif pm_kw < 0.0:
                        pm_kw = 0.0
                    m_sum += pm_kw
            aep_kwh += m_sum
            offset += n_hrs

        aep_kwh *= 1.0 - loss_fraction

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
            blade + gearbox + lss + bearings + brake + gen + vfd + econ + pitch + yaw
            + ctrl + hyd + hub + nose + mainf + nac + inst + tower + found + bos_linear
        ) * capex_mult
        aep_wh = aep_kwh * 1000.0
        yearly = (0.0107 * pr * tech_opex + 7.0e-6 * aep_wh * tech_opex + 1.08e-6 * aep_wh) * cpi_2002_2024
        lcoe_val = (icc * crf_val + yearly) / aep_kwh if aep_kwh > 0.0 else 1.0e9

        F[i, 0] = lcoe_val
        aep[i] = aep_kwh
        G[i, 0] = g1
        G[i, 1] = g2
        G[i, 2] = g3

    return F, G, aep
