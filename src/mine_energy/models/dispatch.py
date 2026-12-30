"""8,760-hour chronological rule-based dispatch and residual diesel backup model.

Used both inside Stage 2 NSGA-II (`IdealMix(hourly_dispatch=True)`) and for post-hoc
adequacy reporting (`EENS`, pre-diesel `LOLP`, curtailment, and residual diesel backup).

Sources & Methodology:
  - 60-min resolution is sufficient for PV/wind+BESS capacity sizing once storage
    buffers sub-hourly transients:
    Beck et al. (2016), Applied Energy 173, 331-342:
    https://doi.org/10.1016/j.apenergy.2016.04.050
  - SMRs run at `smr_min_frac` of available output and raise it to meet load left after geothermal,
    wind and PV, before the battery and diesel. Spare reactor output never charges the battery.
  - Fast rule-based 8,760-h dispatch (BESS SoC + residual diesel backup) embedded
    directly inside MOEA / NSGA-II sizing without inner MILP:
    Ogunjuyigbe et al. (2016), Applied Energy 171, 153-171:
    https://doi.org/10.1016/j.apenergy.2016.03.051
    Quitoras et al. (2020), Applied Energy 267, 115017:
    https://doi.org/10.1016/j.apenergy.2020.115017
    Petrelli et al. (2021), Applied Energy 299, 117283:
    https://doi.org/10.1016/j.apenergy.2021.117283
"""

from __future__ import annotations

import json
import math
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from numba import njit

from mine_energy.config import SiteConfig
from mine_energy.economics import DAYS_IN_MONTH, MONTH_ABBR, MONTHS_ORDERED
from mine_energy.models import solar as solar_mod
from mine_energy.models import wind as wind_mod

HOURS_PER_YEAR: int = 8760


# ---------------------------------------------------------------------------
# Data Container (picklable across multiprocessing spawn workers)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class HourlyUnitProfiles:
    """8,760-hour unit generation profiles (kW per unit) on non-leap calendar."""

    wind_kw_per_turbine: np.ndarray  # (8760,)
    pv_kw_per_m2: np.ndarray  # (8760,)
    geo_kw_per_plant: np.ndarray  # (8760,)


# ---------------------------------------------------------------------------
# Gap-Filling Helper for ECCC Hourly Wind Series
# ---------------------------------------------------------------------------


def _fill_month_grid(
    grid_2d: np.ndarray,
    *,
    min_val: float | None = 0.0,
    default_val: float = 0.0,
) -> np.ndarray:
    """Fill missing hourly values on a (n_days, 24) monthly grid without flatlining variance.

    1. Linearly interpolates isolated gaps <= 3 hours across the flattened month series.
    2. For longer gaps (> 3 hours), splices values from valid observations at the same hour
       of day within the same month (falling back to any valid monthly observation).
    """
    n_days, n_hours = grid_2d.shape
    flat = pd.Series(grid_2d.reshape(-1), dtype=float)
    # Short-gap linear interpolation preserves local ramps
    flat = flat.interpolate(method="linear", limit=3, limit_area="inside")
    filled = flat.to_numpy(dtype=float, copy=True).reshape(n_days, n_hours)

    if np.any(np.isnan(filled)):
        all_valid = filled[~np.isnan(filled)]
        if all_valid.size == 0:
            return np.full(n_days * n_hours, float(default_val), dtype=float)
        for h in range(n_hours):
            col = filled[:, h]
            miss = np.isnan(col)
            if not np.any(miss):
                continue
            valid_col = col[~miss]
            pool = valid_col if valid_col.size > 0 else all_valid
            miss_idx = np.flatnonzero(miss)
            col[miss] = pool[miss_idx % pool.size]
            filled[:, h] = col

    out = filled.reshape(-1)
    return np.clip(out, min_val, None) if min_val is not None else out


# ---------------------------------------------------------------------------
# Site 8,760-Hour Unit Generation Builders
# ---------------------------------------------------------------------------


def _lookup_month_array(mapping: Mapping[Any, np.ndarray], month_num: int, month_name: str) -> np.ndarray:
    """Look up a monthly array keyed by 1..12, full month name, or 3-letter abbreviation."""
    abbr = MONTH_ABBR[month_num]
    for key in (month_num, month_name, abbr, month_name.lower(), abbr.upper(), str(month_num)):
        if key in mapping:
            return np.asarray(mapping[key], dtype=float)
    raise KeyError(f"Missing month {month_name!r} (index {month_num}) in wind_speeds_override")


def build_site_hourly_wind_kw(
    site: SiteConfig,
    stage1_dir: Path | None = None,
    *,
    design: dict | None = None,
    weibull: dict | None = None,
    use_hellmann: bool = False,
    wind_speeds_override: Mapping[int | str, np.ndarray] | None = None,
) -> np.ndarray:
    """Reconstruct chronological 8,760-h electrical output (kW/turbine) from ECCC hourly CSVs.

    Uses hourly station temperature and pressure (IEC 61400-12-1 air density scaled to hub height),
    Justus-Mikhail quantile-preserving speed transformation (`v_hub = c_adj * (v_10m / c0)^(k0 / k_adj)`),
    net electrical NREL ``Cp_e`` (without double-counting drivetrain loss), and Stage 1 ``Loss Fraction``.
    """
    s1 = site.stage1_dir if stage1_dir is None else stage1_dir
    wt = design if design is not None else json.loads((s1 / "optimized_turbine.json").read_text(encoding="utf-8"))
    radius_m = float(wt.get("Best Radius (m)", wt.get("Radius (m)")))
    pr_kw = float(wt.get("Best Rated Power (kW)", wt.get("Rated Power (kW)")))
    hub_h_m = float(wt["Hub Height (m)"])
    loss_frac = float(wt.get("Loss Fraction", 0.0))
    eff_hellmann = bool(use_hellmann) or bool(wt.get("Use Empirical Hellmann", False))

    if weibull is None:
        weibull = wind_mod.load_monthly_weibull_csv(s1 / "weibull_parameters_summary.csv")
    cheb_coeffs = wind_mod.load_chebyshev_coeffs()
    rho_h_ratio = wind_mod.density_adj(hub_h_m)
    h0_m = float(site.wind.anemometer_height_m)

    monthly_arrays: list[np.ndarray] = []
    for m_idx, month_name in enumerate(MONTHS_ORDERED, start=1):
        n_days = DAYS_IN_MONTH[month_name]
        n_month_hrs = n_days * 24
        abbr = MONTH_ABBR[m_idx]
        csv_path = site.wind_months_dir / f"{abbr}.csv"

        grid_w = np.full((n_days, 24), np.nan, dtype=float)
        grid_t = np.full((n_days, 24), np.nan, dtype=float)
        grid_p = np.full((n_days, 24), np.nan, dtype=float)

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

        if wind_speeds_override is not None:
            raw_v = _lookup_month_array(wind_speeds_override, m_idx, month_name).reshape(-1)
            if raw_v.size >= n_month_hrs:
                v_10m = np.where(np.isfinite(raw_v[:n_month_hrs]) & (raw_v[:n_month_hrs] >= 0.0), raw_v[:n_month_hrs], 0.0)
            else:
                padded = np.full(n_month_hrs, np.nan, dtype=float)
                padded[: raw_v.size] = raw_v
                v_10m = _fill_month_grid(padded.reshape(n_days, 24), min_val=0.0, default_val=0.0)
        else:
            v_10m = _fill_month_grid(grid_w, min_val=0.0, default_val=0.0)

        t_c = _fill_month_grid(grid_t, min_val=None, default_val=15.0)
        p_kpa = _fill_month_grid(grid_p, min_val=50.0, default_val=101.325)
        rho_hub = ((p_kpa * 1000.0) / (wind_mod.R_DRY_AIR * (t_c + 273.15))) * rho_h_ratio

        k0, c0 = weibull[month_name]
        if eff_hellmann:
            alpha = wind_mod.HELLMANN_ALPHA
            k_adj = float(k0)
        else:
            alpha = wind_mod.shear_coefficient(c0, h0_m)
            k_adj = wind_mod.compute_k(hub_h_m, k0, h0_m)
        c_adj = wind_mod.compute_c(hub_h_m, c0, h0_m, alpha)
        # Quantile-preserving Justus-Mikhail transform (matches exact Weibull AEP to <0.002%;
        # empirical ECCC histogram fit residual is -0.03%..+1.50% across CS1-CS3)
        v_hub = np.where(v_10m > 0.0, c_adj * ((v_10m / c0) ** (k0 / k_adj)), 0.0)

        p_unit = np.zeros_like(v_hub, dtype=float)
        m2 = (v_hub >= wind_mod.V_CUT_IN) & (v_hub < wind_mod.V_RATED)
        m3 = (v_hub >= wind_mod.V_RATED) & (v_hub <= wind_mod.V_CUT_OUT)
        if np.any(m2):
            cp_v = wind_mod.calc_cp(v_hub[m2], pr_kw, coeffs=cheb_coeffs)
            p_unit[m2] = wind_mod.calc_power_mech(radius_m, v_hub[m2], cp_v, rho0=rho_hub[m2]) / 1000.0
        if np.any(m3):
            cp_rated = float(wind_mod.calc_cp(wind_mod.V_RATED, pr_kw, coeffs=cheb_coeffs))
            pm_m3 = wind_mod.calc_power_mech(radius_m, v_hub[m3], cp_rated, rho0=rho_hub[m3]) / 1000.0
            p_unit[m3] = np.minimum(pm_m3, pr_kw)
        p_unit = np.clip(p_unit, 0.0, pr_kw) * (1.0 - loss_frac)
        monthly_arrays.append(p_unit)

    out = np.concatenate(monthly_arrays)
    if out.shape != (HOURS_PER_YEAR,):
        raise ValueError(f"Expected {HOURS_PER_YEAR} hourly wind points, got {out.shape}")
    return np.ascontiguousarray(out, dtype=np.float64)


def _select_median_ghi_file(site: SiteConfig) -> Path:
    """Deterministically choose the year CSV whose annual mean GHI sits closest to the multi-year median."""
    files = sorted(
        f
        for f in site.solar_ghi_dir.glob(site.solar.file_glob)
        if "TempNormals" not in f.name and "monthly_mean_temp" not in f.name
    )
    if not files:
        raise FileNotFoundError(f"No solar GHI CSVs found in {site.solar_ghi_dir}")

    stats: list[tuple[float, Path]] = []
    for fpath in files:
        if site.solar.data_format == "cweeds":
            df = pd.read_csv(fpath)
            ghi = pd.to_numeric(df.iloc[:, 2], errors="coerce") * (1000.0 / 3600.0)
        elif site.solar.data_format == "nasa_power":
            df = pd.read_csv(fpath, skiprows=site.solar.skiprows)
            ghi = pd.to_numeric(df["ALLSKY_SFC_SW_DWN"], errors="coerce")
        else:
            raise ValueError(f"Unsupported solar data_format: {site.solar.data_format}")
        mean_val = float(ghi.dropna().clip(lower=0.0).mean())
        stats.append((mean_val, fpath))

    med = float(np.median([s[0] for s in stats]))
    return min(stats, key=lambda item: (abs(item[0] - med), item[1].name))[1]


def build_site_hourly_pv_kw_per_m2(site: SiteConfig, stage1_dir: Path | None = None) -> np.ndarray:
    """Reconstruct chronological 8,760-h unit PV output (kW/m^2) from median-year Erbs+Hay-Davies POA."""
    s1 = site.stage1_dir if stage1_dir is None else stage1_dir
    panel = json.loads((s1 / "unit_panel.json").read_text(encoding="utf-8"))
    raw_mo = panel["Monthly Energy Output (kWh)"]
    stage1_mo_kwh = [
        float(raw_mo[m] if m in raw_mo else raw_mo[MONTH_ABBR[i]])
        for i, m in enumerate(MONTHS_ORDERED, start=1)
    ]

    tilt_deg = float(panel.get("Optimal Tilt (deg)", max(0.0, site.latitude - 15.0)))
    azimuth_deg = float(panel.get("Azimuth (deg)", solar_mod.DEFAULT_AZIMUTH_DEG))
    albedo = float(panel.get("Ground Albedo", solar_mod.DEFAULT_ALBEDO))
    snow_alb_freeze = bool(panel.get("Snow Albedo Freezing Months Only", False))
    snow_loss_frac = float(panel.get("Snow Loss Fraction", 0.0))
    annual_deg_rate = float(panel.get("Annual Degradation Rate", 0.0))
    deg_factor = float(
        panel.get(
            "Levelized Degradation Factor",
            solar_mod.levelized_degradation_factor(annual_deg_rate),
        )
    )
    yield_mult = (1.0 - snow_loss_frac) * deg_factor

    rep_file = _select_median_ghi_file(site)
    hourly_df = solar_mod.parse_solar_csv_frame(rep_file, site)
    hourly_temps = solar_mod.load_hourly_temps(site.temp_data_dir)
    stc = solar_mod.stc_efficiency()
    wi = solar_mod.wire_inv_eff()
    mo_alb = solar_mod.monthly_albedo_array(
        hourly_temps,
        albedo=albedo,
        snow_albedo_freezing_only=snow_alb_freeze,
    )
    albedo_hr = mo_alb[hourly_df["month"].to_numpy(dtype=int) - 1]

    poa_all = solar_mod.hay_davies_poa(
        hourly_df["ghi"].to_numpy(dtype=float),
        hourly_df["doy"].to_numpy(dtype=float),
        hourly_df["solar_hour"].to_numpy(dtype=float),
        site.latitude,
        tilt_deg,
        azimuth_deg=azimuth_deg,
        albedo=albedo_hr,
    )

    # Place hourly POA into an exact 365 x 24 non-leap year array indexed by (doy, local_hour)
    poa_year = np.zeros((365, 24), dtype=float)
    doy_idx = np.clip(hourly_df["doy"].to_numpy(dtype=int) - 1, 0, 364)
    lh_idx = np.clip(hourly_df["local_hour"].to_numpy(dtype=int), 0, 23)
    poa_year[doy_idx, lh_idx] = poa_all

    monthly_kw: list[np.ndarray] = []
    day_offset = 0
    for m_idx, month_name in enumerate(MONTHS_ORDERED, start=1):
        n_days = DAYS_IN_MONTH[month_name]
        poa_2d = poa_year[day_offset : day_offset + n_days]
        day_offset += n_days

        target_kwh = stage1_mo_kwh[m_idx - 1]
        if target_kwh <= 0.0:
            monthly_kw.append(np.zeros(n_days * 24, dtype=float))
            continue

        t_24 = hourly_temps[m_idx][None, :]  # shape (1, 24) broadcasts over days
        eff = solar_mod.adjusted_eff(stc, t_24, poa_2d) * wi
        kw_2d = np.where(poa_2d > 0.0, (poa_2d * eff) / 1000.0, 0.0) * yield_mult

        raw_sum = float(np.sum(kw_2d))
        if raw_sum > 0.0:
            # Align median-year monthly total gently to Stage 1 multi-year empirical POA expectation
            scale = float(np.clip(target_kwh / raw_sum, 0.5, 2.0))
            kw_2d *= scale
        monthly_kw.append(np.clip(kw_2d.reshape(-1), 0.0, None))

    out = np.concatenate(monthly_kw)
    if out.shape != (HOURS_PER_YEAR,):
        raise ValueError(f"Expected {HOURS_PER_YEAR} hourly PV points, got {out.shape}")
    return np.ascontiguousarray(out, dtype=np.float64)


def build_site_hourly_geo_kw(geo_net_kw: np.ndarray, operational_fraction: float = 0.95) -> np.ndarray:
    """Expand monthly geothermal net kW into an 8,760-h constant-by-month array (kW/plant)."""
    blocks = [
        np.full(DAYS_IN_MONTH[m] * 24, max(float(geo_net_kw[i]), 0.0) * operational_fraction, dtype=np.float64)
        for i, m in enumerate(MONTHS_ORDERED)
    ]
    return np.ascontiguousarray(np.concatenate(blocks), dtype=np.float64)


def load_hourly_unit_profiles(
    site: SiteConfig,
    geo_net_kw: np.ndarray,
    stage1_dir: Path | None = None,
    *,
    use_hellmann: bool = False,
    wind_speeds_override: Mapping[int | str, np.ndarray] | None = None,
) -> HourlyUnitProfiles:
    """Build and bundle all 8,760-h unit generation arrays for a site."""
    return HourlyUnitProfiles(
        wind_kw_per_turbine=build_site_hourly_wind_kw(
            site,
            stage1_dir=stage1_dir,
            use_hellmann=use_hellmann,
            wind_speeds_override=wind_speeds_override,
        ),
        pv_kw_per_m2=build_site_hourly_pv_kw_per_m2(site, stage1_dir=stage1_dir),
        geo_kw_per_plant=build_site_hourly_geo_kw(geo_net_kw),
    )


# ---------------------------------------------------------------------------
# Chronological Dispatch Kernel (@njit) & Adequacy Metrics
# ---------------------------------------------------------------------------


@njit
def _simulate_hourly_dispatch_core(
    n_turbines: int,
    pv_m2: float,
    n_geo: int,
    smr_kw_net: float,
    unit_wind_kw: np.ndarray,
    unit_pv_kw: np.ndarray,
    unit_geo_kw: np.ndarray,
    load_kw_hr: np.ndarray,
    usable_batt_kwh: float,
    p_batt_max_kw: float,
    eta_1way: float,
    soc_init_frac: float,
    trace: np.ndarray | None = None,
    smr_min_frac: float = 1.0,
) -> tuple[float, float, float, int, int, float, float, float, float, float, float]:
    """Core 8,760-h merit-order dispatch returning the 10-tuple plus final SoC fraction."""
    n_hrs = unit_wind_kw.shape[0]
    smr_min_kw = smr_min_frac * smr_kw_net
    has_batt = (usable_batt_kwh > 0.0) and (p_batt_max_kw > 0.0) and (eta_1way > 0.0)
    soc = soc_init_frac * usable_batt_kwh if has_batt else 0.0

    soc_w = 0.0
    soc_s = 0.0
    soc_g = 0.0
    soc_n = 0.0
    soc_untagged = soc
    untagged_disch = 0.0

    del_w = 0.0
    del_s = 0.0
    del_g = 0.0
    del_n = 0.0

    diesel_kwh = 0.0
    max_diesel_kw = 0.0
    curtailed_kwh = 0.0
    diesel_hours = 0
    max_consec = 0
    cur_consec = 0
    batt_discharged_kwh = 0.0

    for t in range(n_hrs):
        gw = n_turbines * unit_wind_kw[t]
        gs = pv_m2 * unit_pv_kw[t]
        gg = n_geo * unit_geo_kw[t]
        gn = smr_min_kw

        g_base = gg + gn
        g_vre = gw + gs
        ld = load_kw_hr[t]

        # 1. Baseload serves load first
        base_to_load = g_base if g_base < ld else ld
        if g_base > 0.0 and base_to_load > 0.0:
            del_g += base_to_load * (gg / g_base)
            del_n += base_to_load * (gn / g_base)
        base_ex = g_base - base_to_load
        rem_ld = ld - base_to_load

        # 2. VRE serves remaining load next
        vre_to_load = g_vre if g_vre < rem_ld else rem_ld
        if g_vre > 0.0 and vre_to_load > 0.0:
            del_w += vre_to_load * (gw / g_vre)
            del_s += vre_to_load * (gs / g_vre)
        vre_ex = g_vre - vre_to_load
        need = rem_ld - vre_to_load

        # 3. The SMR raises its output towards the load still unmet
        flex = min(max(need, 0.0), smr_kw_net - smr_min_kw)
        need -= flex
        del_n += flex

        soc_before = soc
        charge_in = supplied = short = curt_h = 0.0
        surplus = base_ex + vre_ex
        if need <= 0.0:
            cur_consec = 0
            if surplus > 0.0:
                if has_batt:
                    room_in = (usable_batt_kwh - soc) / eta_1way
                    if room_in < 0.0:
                        room_in = 0.0
                    charge_in = surplus
                    if p_batt_max_kw < charge_in:
                        charge_in = p_batt_max_kw
                    if room_in < charge_in:
                        charge_in = room_in
                else:
                    charge_in = 0.0

                curt_h = surplus - charge_in
                curtailed_kwh += curt_h

                # Curtailment hits excess VRE first
                curt_vre = vre_ex if vre_ex < curt_h else curt_h
                curt_base = curt_h - curt_vre
                vre_to_batt = vre_ex - curt_vre
                base_to_batt = base_ex - curt_base

                if has_batt and charge_in > 0.0:
                    if g_vre > 0.0 and vre_to_batt > 0.0:
                        e_vre = eta_1way * vre_to_batt
                        soc_w += e_vre * (gw / g_vre)
                        soc_s += e_vre * (gs / g_vre)
                    if g_base > 0.0 and base_to_batt > 0.0:
                        e_base = eta_1way * base_to_batt
                        soc_g += e_base * (gg / g_base)
                        soc_n += e_base * (gn / g_base)
                    soc += charge_in * eta_1way
        else:
            if has_batt and soc > 0.0:
                max_out = soc * eta_1way
                avail_out = p_batt_max_kw if max_out > p_batt_max_kw else max_out
                supplied = need if avail_out >= need else avail_out
                batt_discharged_kwh += supplied

                soc_sum = soc_w + soc_s + soc_g + soc_n + soc_untagged
                if soc_sum > 0.0:
                    fw = soc_w / soc_sum
                    fs = soc_s / soc_sum
                    fg = soc_g / soc_sum
                    fn = soc_n / soc_sum
                    fu = soc_untagged / soc_sum
                    del_w += supplied * fw
                    del_s += supplied * fs
                    del_g += supplied * fg
                    del_n += supplied * fn
                    untagged_disch += supplied * fu

                    depl = supplied / eta_1way
                    soc_w = max(0.0, soc_w - depl * fw)
                    soc_s = max(0.0, soc_s - depl * fs)
                    soc_g = max(0.0, soc_g - depl * fg)
                    soc_n = max(0.0, soc_n - depl * fn)
                    soc_untagged = max(0.0, soc_untagged - depl * fu)
                    soc = soc_w + soc_s + soc_g + soc_n + soc_untagged
                else:
                    untagged_disch += supplied
                    soc = max(0.0, soc - supplied / eta_1way)
                short = need - supplied
            else:
                short = need

            if short > 1e-9:
                diesel_kwh += short
                if short > max_diesel_kw:
                    max_diesel_kw = short
                diesel_hours += 1
                cur_consec += 1
                if cur_consec > max_consec:
                    max_consec = cur_consec
            else:
                cur_consec = 0

        if trace is not None:
            trace[t, 0] = ld
            trace[t, 1] = g_base + g_vre + flex
            trace[t, 2] = soc_before
            trace[t, 3] = charge_in
            trace[t, 4] = supplied
            trace[t, 5] = short
            trace[t, 6] = curt_h
            trace[t, 7] = soc

    if untagged_disch > 0.0:
        # In a periodic year the ending source mix is also the starting mix.
        # Surviving initial inventory retains its original proportions under
        # well-mixed discharge. The tagged replacement energy at year end must
        # therefore have those same proportions.
        tagged_end = soc_w + soc_s + soc_g + soc_n
        if tagged_end > 0.0:
            del_w += untagged_disch * (soc_w / tagged_end)
            del_s += untagged_disch * (soc_s / tagged_end)
            del_g += untagged_disch * (soc_g / tagged_end)
            del_n += untagged_disch * (soc_n / tagged_end)
        elif untagged_disch > 1e-8:
            raise ValueError("Periodic battery discharged initial energy without replacing it")

    end_soc_frac = (soc / usable_batt_kwh) if has_batt else 0.0
    return (
        diesel_kwh,
        max_diesel_kw,
        curtailed_kwh,
        diesel_hours,
        max_consec,
        batt_discharged_kwh,
        del_w,
        del_s,
        del_g,
        del_n,
        end_soc_frac,
    )


@njit
def simulate_hourly_dispatch(
    n_turbines: int,
    pv_m2: float,
    n_geo: int,
    smr_kw_net: float,
    unit_wind_kw: np.ndarray,
    unit_pv_kw: np.ndarray,
    unit_geo_kw: np.ndarray,
    load_kw_hr: np.ndarray,
    usable_batt_kwh: float,
    p_batt_max_kw: float,
    eta_1way: float,
    trace: np.ndarray | None = None,
    smr_min_frac: float = 1.0,
) -> tuple[float, float, float, int, int, float, float, float, float, float]:
    """Dispatch one periodic weather year with identical initial and terminal stored energy."""
    initial = 0.0
    if usable_batt_kwh > 0 and p_batt_max_kw > 0 and eta_1way > 0:
        # Each hourly map is a clipped translation. The annual map is
        # clip(s + drift, lo, hi), with lo=T(0) and hi=T(capacity).
        lo, hi, drift = 0.0, usable_batt_kwh, 0.0
        for t in range(len(load_kw_hr)):
            net = (n_geo * unit_geo_kw[t] + smr_min_frac * smr_kw_net - load_kw_hr[t]
                   + n_turbines * unit_wind_kw[t] + pv_m2 * unit_pv_kw[t])
            if net < 0:
                net = min(0.0, net + (1.0 - smr_min_frac) * smr_kw_net)
            delta = (min(net, p_batt_max_kw) * eta_1way if net >= 0
                     else max(net, -p_batt_max_kw) / eta_1way)
            lo = min(usable_batt_kwh, max(0.0, lo + delta))
            hi = min(usable_batt_kwh, max(0.0, hi + delta))
            drift += delta
        initial = (hi if drift > 0 else lo) / usable_batt_kwh
    d_kwh, d_max, curt, d_hrs, d_consec, b_disch, dw, ds, dg, dn, _ = _simulate_hourly_dispatch_core(
        n_turbines,
        pv_m2,
        n_geo,
        smr_kw_net,
        unit_wind_kw,
        unit_pv_kw,
        unit_geo_kw,
        load_kw_hr,
        usable_batt_kwh,
        p_batt_max_kw,
        eta_1way,
        initial,
        trace,
        smr_min_frac,
    )
    return d_kwh, d_max, curt, d_hrs, d_consec, b_disch, dw, ds, dg, dn


def summarize_hourly_dispatch(
    *,
    diesel_kwh: float,
    max_diesel_kw: float,
    curtailed_kwh: float,
    diesel_hours: int,
    max_consec_diesel_h: int,
    batt_discharged_kwh: float,
    annual_demand_kwh: float = 0.0,
    total_clean_kwh: float,
    usable_batt_kwh: float,
    eta_1way: float = math.sqrt(0.83),
    load_kw_hr: np.ndarray | None = None,
) -> dict[str, Any]:
    """Compute human-readable hourly adequacy, curtailment, and cycling summary metrics."""
    demand_kwh = float(np.sum(load_kw_hr)) if (load_kw_hr is not None and annual_demand_kwh <= 0.0) else float(annual_demand_kwh)
    denom_gen = total_clean_kwh if total_clean_kwh > 0.0 else 1.0
    cycles = (batt_discharged_kwh / (usable_batt_kwh * eta_1way)) if (usable_batt_kwh >= 1.0 and eta_1way > 0.0) else 0.0
    return {
        "diesel_backup_kwh": float(diesel_kwh),
        "diesel_backup_pct": float(100.0 * diesel_kwh / demand_kwh) if demand_kwh > 0.0 else 0.0,
        "max_diesel_kw": float(max_diesel_kw),
        "pre_diesel_lolp_pct": float(100.0 * diesel_hours / float(HOURS_PER_YEAR)),
        "diesel_hours": int(diesel_hours),
        "max_consec_deficit_h": int(max_consec_diesel_h),
        "curtailed_kwh": float(curtailed_kwh),
        "curtailment_pct": float(100.0 * curtailed_kwh / denom_gen) if total_clean_kwh > 0.0 else 0.0,
        "batt_discharged_kwh": float(batt_discharged_kwh),
        "batt_eq_full_cycles": float(cycles),
    }
