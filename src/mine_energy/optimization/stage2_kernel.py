"""Compiled Numba prange batch kernel for Stage 2 NSGA-II evaluation.

Abstracted out of `stage2.py` so `IdealMix` stays readable and free of low-level scalar plumbing.
All physics, financial, emissions, social, and 8,760-h dispatch calculations mirror
`IdealMix._evaluate_core` verbatim (verified to <= 1e-13 relative difference).
"""

from __future__ import annotations

import math

import numpy as np
from numba import njit, prange

from mine_energy.models import dispatch as dispatch_mod
from mine_energy.models.diesel import diesel_pv_capex_multiplier


@njit(parallel=True)
def evaluate_stage2_batch(
    X: np.ndarray,
    wind_ann_u: np.ndarray,
    wind_om_u: np.ndarray,
    wind_cap_u: np.ndarray,
    wind_em_u: np.ndarray,
    pv_ann_u: float,
    pv_om_u: float,
    pv_cap_u: float,
    pv_em_u: float,
    geo_ann_u: np.ndarray,
    geo_om_u: np.ndarray,
    geo_cap_u: np.ndarray,
    geo_em_u: np.ndarray,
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
    unit_wind_eq_kw: np.ndarray,
    unit_pv_eq_kw: float,
    unit_geo_min_kw: np.ndarray,
    peak_demand_kw: float,
    annual_demand: float,
    load_kw_hr: np.ndarray,
    free_storage: bool,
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
    acc_wind: float,
    acc_solar: float,
    acc_geo: float,
    acc_nuclear: float,
    acc_diesel: float,
    hourly_dispatch: bool,
    wind_hr: np.ndarray,
    pv_hr: np.ndarray,
    geo_hr: np.ndarray,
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
    use_max_diesel_frac: bool,
    max_diesel_backup_frac: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Evaluate objectives F (N, 3) and inequality constraints G (N, 3) across Numba threads.

    Wind and geothermal inputs hold one entry (or hourly row) per unit design. With K types per
    technology, X = [n_wind (K), pv_km2, n_geo (K), smr_MW, wind design (K), geo design (K)].
    Four columns mean K = 1 with design 0. `free_storage` adds two last columns: battery power (MW)
    and nameplate duration (h). Without them the battery follows the residual-peak sizing rule.
    """
    n = X.shape[0]
    F = np.empty((n, 3), dtype=np.float64)
    G = np.empty((n, 3), dtype=np.float64)
    n_cols = X.shape[1] - 2 * int(free_storage)
    k_types = max(1, (n_cols - 2) // 4)
    has_index = n_cols > 4

    for i in prange(n):
        # 1. Decision variables
        pv_m2 = X[i, k_types] * 1.0e6
        smr_mw = X[i, 2 * k_types + 1]
        if smr_module_mw > 0.0:
            smr_mw = np.rint(smr_mw / smr_module_mw) * smr_module_mw

        # 2. Clean generation annual output, CAPEX, O&M & lifecycle emissions
        wind_ann = 0.0
        wind_om = 0.0
        wind_cap = 0.0
        wind_em = 0.0
        p_wind = 0.0
        n_turbines = 0
        wind_kw = wind_hr[0]
        geo_ann = 0.0
        geo_om = 0.0
        geo_cap = 0.0
        geo_em = 0.0
        p_geo = 0.0
        n_geoplants = 0
        geo_kw = geo_hr[0]
        for k in range(k_types):
            count = int(np.rint(X[i, k]))
            if count > 0:
                j = int(np.rint(X[i, 2 * k_types + 2 + k])) if has_index else 0
                wind_ann += count * wind_ann_u[j]
                wind_om += count * wind_om_u[j]
                wind_cap += count * wind_cap_u[j]
                wind_em += wind_em_u[j] * (count * wind_ann_u[j])
                p_wind += count * unit_wind_eq_kw[j]
                if n_turbines == 0:
                    n_turbines, wind_kw = count, wind_hr[j]
                else:
                    # A mixed fleet enters dispatch as one unit with the summed profile
                    n_turbines, wind_kw = 1, n_turbines * wind_kw + count * wind_hr[j]
            count = int(np.rint(X[i, k_types + 1 + k]))
            if count > 0:
                j = int(np.rint(X[i, 3 * k_types + 2 + k])) if has_index else 0
                geo_ann += count * geo_ann_u[j]
                geo_om += count * geo_om_u[j]
                geo_cap += count * geo_cap_u[j]
                geo_em += geo_em_u[j] * (count * geo_ann_u[j])
                p_geo += count * unit_geo_min_kw[j]
                if n_geoplants == 0:
                    n_geoplants, geo_kw = count, geo_hr[j]
                else:
                    n_geoplants, geo_kw = 1, n_geoplants * geo_kw + count * geo_hr[j]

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

        # 3. LFP battery size (rule or decision variables) & PNNL cost regression (clamped [1,1000] MW, [2,100] h)
        p_solar = pv_m2 * unit_pv_eq_kw
        p_fixed = smr_op_frac * smr_cap_kw + geo_op_frac * p_geo
        p_rem = peak_demand_kw - p_fixed
        p_vre = p_wind + p_solar
        p_batt = p_rem if p_rem < p_vre else p_vre
        if p_batt < 0.0:
            p_batt = 0.0
        dur = batt_dur_h
        if free_storage:
            p_batt = X[i, n_cols] * 1000.0
            dur = X[i, n_cols + 1]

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
            om_per_kw = (batt_om_c * (d_safe ** batt_om_d) * (p_mw ** (-batt_om_e))) * batt_cpi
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

        # 4. Chronological 8,760-h merit-order dispatch with BESS SoC & residual backup diesel
        diesel_kwh = 0.0
        if hourly_dispatch:
            usable_batt_kwh = p_batt * dur * batt_dod
            smr_kw_net = smr_cap_kw * smr_op_frac
            d_kwh, d_max_kw, _, _, _, _, del_w, del_s, del_g, del_n = dispatch_mod.simulate_hourly_dispatch(
                n_turbines,
                pv_m2,
                n_geoplants,
                smr_kw_net,
                wind_kw,
                pv_hr,
                geo_kw,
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
                ov_mult = diesel_pv_capex_multiplier(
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

        # 5. Three system objectives (LCOE, emissions intensity, social disagreement %) & 3 constraints
        lcoe = (total_capex * crf_val + total_om) / annual_demand
        intensity = total_em / annual_demand

        F[i, 0] = lcoe
        F[i, 1] = intensity
        F[i, 2] = social_dis
        G[i, 0] = (lcoe - diesel_lcoe) if enforce_diesel_ceiling else -1.0
        G[i, 1] = 1.0 - clean_ann
        G[i, 2] = ((diesel_kwh / annual_demand) - max_diesel_backup_frac) if use_max_diesel_frac else -1.0

    return F, G
