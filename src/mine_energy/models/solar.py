"""Solar PV irradiance loading, Erbs + Hay-Davies POA transposition, yield, cost, and LCA.

Methodology & Primary Sources:
- Solar position (declination & Equation of Time):
  Spencer, J. W. (1971), "Fourier series representation of the position of the sun",
  Search 2(5), 172 (as implemented in Duffie & Beckman 2013, Solar Engineering of Thermal Processes).
- Hourly diffuse/direct decomposition (Erbs correlation):
  Erbs, D. G., Klein, S. A., & Duffie, J. A. (1982), "Estimation of the diffuse radiation
  fraction for hourly, daily and monthly-average global radiation", Solar Energy 28(4), 293-302,
  https://doi.org/10.1016/0038-092X(82)90302-4
- Anisotropic sky transposition (Hay-Davies):
  Hay, J. E., & Davies, J. A. (1980), "Calculation of the solar radiation incident on an inclined
  surface", Proc. 1st Canadian Solar Radiation Data Workshop, Toronto, pp. 59-72.
- High-latitude fixed-tilt vs. tracking rationale (60 N - 80 N):
  Jacobson, M. Z., & Jadhav, V. (2018), Solar Energy 169, 55-66,
  https://doi.org/10.1016/j.solener.2018.04.030
  Stein et al. (2026), IEA-PVPS Task 13 T13-40:2026 (Greater Arctic PV),
  https://doi.org/10.69766/JXHM9635
- Direct empirical hourly evaluation (avoids unbounded Gaussian KDE zero-leakage bias):
  Chen, S. X. (1999), Comput. Stat. Data Anal. 31(2), 131-145,
  https://doi.org/10.1016/S0167-9473(99)00010-9
  Wahbah et al. (2020), IEEE Trans. Sustain. Energy 11(2), 1110-1113,
  https://doi.org/10.1109/TSTE.2019.2912706
- Utility-scale PV CAPEX ($1.16/Wdc, 2022 USD) & fixed O&M ($16.58/kWdc-yr, 2022 USD -> 2024 USD):
  Ramasamy et al. (2023), NREL/TP-7A40-87303, https://doi.org/10.2172/2005540
- Utility-scale PV Lifecycle Emissions (Table B5):
  Smith et al. (2024), NREL/TP-7A40-87372, https://doi.org/10.2172/2331420

Months without irradiance give exactly 0 kWh. Costs are escalated from 2022 to 2024 USD with BLS CPI-U.
Each hour of irradiance is paired with the mean temperature of that hour and month.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Mapping

import numpy as np
import pandas as pd

from mine_energy.config import SiteConfig
from mine_energy.economics import DAYS_IN_MONTH, MONTH_ABBR, MONTHS_ORDERED

# ---------------------------------------------------------------------------
# PV Module & Balance-of-System Physics Constants
# ---------------------------------------------------------------------------

# PERC monocrystalline STC efficiency (22.7%):
#   https://www.nrel.gov/pv/module-efficiency
STC_EFF_PERC: float = 0.227

# Wiring efficiency (99%, NREL PVWatts v5):
#   https://pvwatts.nrel.gov/downloads/pvwattsv5.pdf
WIRE_EFF: float = 0.99

# Inverter + transformer efficiency (95.5%):
#   https://academic.oup.com/ijlct/article/9/4/311/655685 (Fig. 6)
#   https://ieeexplore.ieee.org/document/6652489
INVERTER_EFF: float = 0.955

# NOCT cell-temperature derating model: Tc = Ta + (G/800) * (T_NOCT - 20)
#   Model equations: https://academic.oup.com/ijlct/article/9/4/311/655685
#   LONGi LR7-54HGBB panel datasheet (T_NOCT = 45 C, temp coeff = -0.28%/C; slightly
#   conservative in Arctic cold relative to typical p-PERC -0.34%/C to -0.35%/C):
#     https://solaronline.ca/wp-content/uploads/2025/07/LONGi-LR7-54HGBB-440-460M-V2%EF%BC%8830-3015frame%EF%BC%89-BetaV01.pdf
TEMP_COEFF: float = -0.0028  # /degC
T_STC_C: float = 25.0
T_NOCT_C: float = 45.0
G_NOCT_WM2: float = 800.0
T_REF_NOCT_C: float = 20.0

# Fixed-tilt POA transposition defaults (due South, bare/soil baseline albedo)
DEFAULT_ALBEDO: float = 0.20
DEFAULT_AZIMUTH_DEG: float = 180.0
SOLAR_CONSTANT_WM2: float = 1367.0
COS_ZEN_HORIZON_CAP: float = math.cos(math.radians(85.0))  # ~0.08716 zenith floor (fixes sunrise/sunset blowup)

# Non-leap day-of-year lookup helpers
_DAYS_PER_MONTH_NONLEAP: tuple[int, ...] = tuple(DAYS_IN_MONTH[m] for m in MONTHS_ORDERED)
_CUM_DAYS_NONLEAP: np.ndarray = np.cumsum([0, *_DAYS_PER_MONTH_NONLEAP[:-1]])
_DOY_TO_MONTH: np.ndarray = np.concatenate(
    [np.full(days, m_idx, dtype=int) for m_idx, days in enumerate(_DAYS_PER_MONTH_NONLEAP, start=1)]
)
_DOY_TO_DAY: np.ndarray = np.concatenate(
    [np.arange(1, days + 1, dtype=int) for days in _DAYS_PER_MONTH_NONLEAP]
)

# ---------------------------------------------------------------------------
# Utility-Scale PV Cost Constants (2024 USD basis)
# Sources:
#   - Cost equation structure: https://www.sciencedirect.com/science/article/pii/S2212827122001317
#   - CAPEX ($1.16/Wdc MMP, 2022 USD) & Fixed O&M ($16.58/kWdc-yr MMP, 2022 USD; includes
#     probabilistic 10-15 yr inverter replacement over 30-yr life):
#     Ramasamy et al. (2023), NREL/TP-7A40-87303, https://doi.org/10.2172/2005540
#     https://docs.nrel.gov/docs/fy23osti/87303.pdf
#   - Escalated 2022 -> 2024 USD via BLS CPI-U (313.689 / 292.655):
#     https://www.bls.gov/cpi/tables/supplemental-files/historical-cpi-u-202412.pdf
# ---------------------------------------------------------------------------

CPI_2022_2024: float = 313.689 / 292.655
CAPEX_USD_PER_WDC_2022: float = 1.16  # NREL/TP-7A40-87303 (100-MWdc 1-axis tracking MMP, 2022 USD; conservative fixed-tilt Arctic racking proxy)
CAPEX_USD_PER_WDC: float = CAPEX_USD_PER_WDC_2022 * CPI_2022_2024  # ~$1.243/Wdc in 2024 USD
OM_USD_PER_KWDC_YR_2022: float = 16.58  # NREL/TP-7A40-87303 (2022 USD)
OM_USD_PER_KWDC_YR_2024: float = OM_USD_PER_KWDC_YR_2022 * CPI_2022_2024

# ---------------------------------------------------------------------------
# PV Lifecycle Emissions Constants (NREL Table B5, kg CO2e / kWdc)
# Source: Smith et al. (2024), NREL/TP-7A40-87372, https://doi.org/10.2172/2331420
#   https://docs.nrel.gov/docs/fy24osti/87372.pdf
# Note: Use-phase O&M emissions are normalized to the 30-yr Table B5 reference life.
# ---------------------------------------------------------------------------

BASE_LIFETIME_YEARS: float = 30.0
C_MODULE_TOTAL: float = 1.0 + 59.0 + 230.0 + 100.0 + 18.0 + 68.0 + 220.0  # 696.0
C_BOS_TOTAL: float = 130.0 + 38.0 + 30.0  # 198.0
C_INSTALL_TOTAL: float = 13.0
C_USE_TOTAL: float = 17.0
C_EOL_TOTAL: float = 93.0


# ---------------------------------------------------------------------------
# Data Loading & Local/Solar Time Alignment
# ---------------------------------------------------------------------------


def load_hourly_temps(temp_dir: Path) -> dict[int, np.ndarray]:
    """Read 24-hour filled ambient temperature profiles (C) for months 1..12."""
    hourly: dict[int, np.ndarray] = {}
    for month_num in range(1, 13):
        stem = MONTH_ABBR[month_num]
        path = temp_dir / f"{stem}_hourly_mean_filled.csv"
        df = pd.read_csv(path, usecols=["hour", "temp_mean_c"]).sort_values("hour")
        temps = df["temp_mean_c"].to_numpy(dtype=float)
        if temps.shape[0] != 24:
            raise ValueError(f"{path} must have 24 hourly rows, found {temps.shape[0]}")
        hourly[month_num] = temps
    return hourly


def solar_declination_and_eot(doy: np.ndarray | float) -> tuple[np.ndarray, np.ndarray]:
    """Spencer (1971) solar declination (radians) and Equation of Time (minutes)."""
    gamma = 2.0 * math.pi * (np.asarray(doy, dtype=float) - 1.0) / 365.0
    decl_rad = (
        0.006918
        - 0.399912 * np.cos(gamma)
        + 0.070257 * np.sin(gamma)
        - 0.006758 * np.cos(2.0 * gamma)
        + 0.000907 * np.sin(2.0 * gamma)
        - 0.002697 * np.cos(3.0 * gamma)
        + 0.001480 * np.sin(3.0 * gamma)
    )
    eot_min = 229.18 * (
        0.000075
        + 0.001868 * np.cos(gamma)
        - 0.032077 * np.sin(gamma)
        - 0.014615 * np.cos(2.0 * gamma)
        - 0.040849 * np.sin(2.0 * gamma)
    )
    return decl_rad, eot_min


def parse_solar_csv_frame(fpath: Path, site: SiteConfig) -> pd.DataFrame:
    """Parse one CWEEDS or NASA POWER hourly GHI CSV into non-leap local/solar-time columns."""
    tz_hours = float(site.solar.lst_utc_offset_hours)
    std_meridian_deg = tz_hours * 15.0

    if site.solar.data_format == "cweeds":
        df = pd.read_csv(fpath)
        ts_col, _, ghi_col = df.columns[:3]
        ts = df[ts_col].astype(str).str.strip()
        mo = ts.str[4:6].astype(int).to_numpy()
        dy = ts.str[6:8].astype(int).to_numpy()
        hh = ts.str[8:10].astype(int).to_numpy()  # 1..24 hour-ending Local Standard Time
        ghi = (
            pd.to_numeric(df[ghi_col], errors="coerce").to_numpy(dtype=float) * (1000.0 / 3600.0)
        )
        # Filter missing / negative sentinels (e.g., -999) BEFORE any clipping
        valid = (~np.isnan(ghi)) & (ghi >= 0.0) & ~((mo == 2) & (dy == 29)) & (mo >= 1) & (mo <= 12)
        mo, dy, hh, ghi = mo[valid], dy[valid], hh[valid], ghi[valid]
        doy = _CUM_DAYS_NONLEAP[mo - 1] + dy
        local_hour = (hh - 1) % 24
        _, eot_min = solar_declination_and_eot(doy)
        lst_mid_hr = hh.astype(float) - 0.5
        solar_hour = (lst_mid_hr + (site.longitude - std_meridian_deg) / 15.0 + eot_min / 60.0) % 24.0
        return pd.DataFrame(
            {
                "month": mo,
                "day": dy,
                "doy": doy,
                "local_hour": local_hour,
                "solar_hour": solar_hour,
                "ghi": ghi,
            }
        )

    if site.solar.data_format == "nasa_power":
        df = pd.read_csv(fpath, skiprows=site.solar.skiprows)
        mo = pd.to_numeric(df["MO"], errors="coerce").to_numpy(dtype=float)
        dy = pd.to_numeric(df["DY"], errors="coerce").to_numpy(dtype=float)
        hr = pd.to_numeric(df["HR"], errors="coerce").to_numpy(dtype=float)  # 0..23 hour-beginning UTC
        ghi = pd.to_numeric(df["ALLSKY_SFC_SW_DWN"], errors="coerce").to_numpy(dtype=float)
        # Filter missing / negative sentinels (e.g., -999) BEFORE any clipping
        valid_raw = (
            (~np.isnan(ghi))
            & (ghi >= 0.0)
            & (~np.isnan(mo))
            & (~np.isnan(dy))
            & (~np.isnan(hr))
            & (mo >= 1)
            & (mo <= 12)
        )

        if "YEAR" in df.columns:
            yr = pd.to_numeric(df["YEAR"], errors="coerce").to_numpy(dtype=float)
            valid_raw = valid_raw & (~np.isnan(yr))
            utc_dt = pd.to_datetime(
                {
                    "year": yr[valid_raw].astype(int),
                    "month": mo[valid_raw].astype(int),
                    "day": dy[valid_raw].astype(int),
                    "hour": hr[valid_raw].astype(int),
                },
                utc=True,
                errors="coerce",
            )
            valid_dt = utc_dt.notna().to_numpy()
            utc_dt = utc_dt[valid_dt]
            ghi_v = ghi[valid_raw][valid_dt]

            # Shift UTC -> explicit Local Standard Time first, then drop local Feb 29 cleanly
            local_dt = utc_dt + pd.Timedelta(hours=tz_hours)
            keep_non_feb29 = ~((local_dt.dt.month == 2) & (local_dt.dt.day == 29))
            local_dt = local_dt[keep_non_feb29]
            ghi_v = ghi_v[keep_non_feb29.to_numpy()]

            loc_mo = local_dt.dt.month.to_numpy(dtype=int)
            loc_dy = local_dt.dt.day.to_numpy(dtype=int)
            local_hour = local_dt.dt.hour.to_numpy(dtype=int)
            doy = _CUM_DAYS_NONLEAP[loc_mo - 1] + loc_dy
            _, eot_min = solar_declination_and_eot(doy)
            lst_mid_hr = local_hour.astype(float) + local_dt.dt.minute.to_numpy(dtype=float) / 60.0 + 0.5
            solar_hour = (lst_mid_hr + (site.longitude - std_meridian_deg) / 15.0 + eot_min / 60.0) % 24.0
            return pd.DataFrame(
                {
                    "month": loc_mo,
                    "day": loc_dy,
                    "doy": doy,
                    "local_hour": local_hour,
                    "solar_hour": solar_hour,
                    "ghi": ghi_v,
                }
            )

        valid_no_yr = valid_raw & ~((mo == 2) & (dy == 29))
        mo_v = mo[valid_no_yr].astype(int)
        dy_v = dy[valid_no_yr].astype(int)
        hr_v = hr[valid_no_yr].astype(int)
        ghi_v = ghi[valid_no_yr]

        utc_doy = _CUM_DAYS_NONLEAP[mo_v - 1] + dy_v
        raw_local_hoy = (utc_doy - 1) * 24.0 + hr_v.astype(float) + tz_hours
        doy = ((np.floor(raw_local_hoy / 24.0).astype(int)) % 365) + 1
        local_hour = np.floor(raw_local_hoy % 24.0).astype(int)
        loc_mo = _DOY_TO_MONTH[doy - 1]
        loc_dy = _DOY_TO_DAY[doy - 1]
        keep_non_feb29 = ~((loc_mo == 2) & (loc_dy == 29))
        loc_mo = loc_mo[keep_non_feb29]
        loc_dy = loc_dy[keep_non_feb29]
        doy = doy[keep_non_feb29]
        local_hour = local_hour[keep_non_feb29]
        ghi_v = ghi_v[keep_non_feb29]
        _, eot_min = solar_declination_and_eot(doy)
        lst_mid_hr = (raw_local_hoy[keep_non_feb29] % 24.0) + 0.5
        solar_hour = (lst_mid_hr + (site.longitude - std_meridian_deg) / 15.0 + eot_min / 60.0) % 24.0
        return pd.DataFrame(
            {
                "month": loc_mo,
                "day": loc_dy,
                "doy": doy,
                "local_hour": local_hour,
                "solar_hour": solar_hour,
                "ghi": ghi_v,
            }
        )

    raise ValueError(f"Unsupported solar data_format: {site.solar.data_format}")


def load_site_hourly_irradiance(site: SiteConfig) -> pd.DataFrame:
    """Load all multi-year hourly GHI records (W/m^2) with exact DOY and solar time."""
    files = sorted(site.solar_ghi_dir.glob(site.solar.file_glob))
    files = [f for f in files if "TempNormals" not in f.name and "monthly_mean_temp" not in f.name]
    if not files:
        raise FileNotFoundError(f"No solar GHI CSVs found in {site.solar_ghi_dir} ({site.solar.file_glob})")
    frames = [parse_solar_csv_frame(fpath, site) for fpath in files]
    return pd.concat(frames, ignore_index=True)


# ---------------------------------------------------------------------------
# Erbs (1982) Decomposition & Hay-Davies (1980) POA Transposition
# ---------------------------------------------------------------------------


def erbs_decompose(
    ghi: np.ndarray,
    cos_z: np.ndarray,
    i0: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Estimate hourly DHI and DNI (W/m^2) from GHI using Erbs, Klein & Duffie (1982).

    Applies a daylight gate (`ghi > 0` and `cos_z > 0.05`), caps effective cosine of
    zenith at cos(85 deg) to prevent horizon division blowup at low high-latitude sun angles,
    and bounds DNI by the Kasten & Young (1989) + Meinel clear-sky envelope.
    """
    ghi_arr = np.asarray(ghi, dtype=float)
    cos_z_arr = np.asarray(cos_z, dtype=float)
    i0_arr = np.asarray(i0, dtype=float)

    day = (ghi_arr > 0.0) & (cos_z_arr > 0.05)
    cos_z_eff = np.maximum(cos_z_arr, COS_ZEN_HORIZON_CAP)
    kt = np.where(day, np.clip(ghi_arr / (i0_arr * cos_z_eff), 0.0, 1.0), 0.0)

    kd = np.where(
        kt <= 0.22,
        1.0 - 0.09 * kt,
        np.where(
            kt <= 0.80,
            0.9511 - 0.1604 * kt + 4.388 * kt**2 - 16.638 * kt**3 + 12.336 * kt**4,
            0.165,
        ),
    )
    dhi = np.where(day, kd * ghi_arr, 0.0)
    dni = np.where(day, np.maximum(ghi_arr - dhi, 0.0) / cos_z_eff, 0.0)
    dni = np.minimum(dni, i0_arr)

    # Meinel / Kasten & Young (1989) clear-sky envelope cap on Arctic Erbs DNI
    zen_deg = np.degrees(np.arccos(np.clip(cos_z_eff, 0.0, 1.0)))
    am = 1.0 / (cos_z_eff + 0.50572 * np.maximum(96.07995 - zen_deg, 1e-3) ** (-1.6364))
    dni_clear = i0_arr * (0.7 ** (am ** 0.678))
    dni = np.where(day, np.minimum(dni, dni_clear), 0.0)
    dhi = np.where(day, np.maximum(ghi_arr - dni * cos_z_eff, 0.0), 0.0)
    return dhi, dni


def hay_davies_poa(
    ghi: np.ndarray,
    doy: np.ndarray,
    solar_hour: np.ndarray,
    lat_deg: float,
    tilt_deg: float,
    *,
    azimuth_deg: float = DEFAULT_AZIMUTH_DEG,
    albedo: float | np.ndarray = DEFAULT_ALBEDO,
) -> np.ndarray:
    """Transpose hourly GHI (W/m^2) to fixed-tilt Plane-of-Array irradiance (Hay & Davies, 1980).

    Uses unit-vector dot product in East-North-Up coordinates (branch-cut-free through
    Arctic midnight sun) and preserves exact horizontal identity `POA == GHI` at `tilt_deg=0`.
    Applies `Rb <= 5.0` consistently to both beam and circumsolar diffuse, and treats positive
    measured GHI at low solar elevation (`cos_z <= 0.05`) as isotropic diffuse + ground reflection.
    """
    ghi_arr = np.asarray(ghi, dtype=float)
    doy_arr = np.asarray(doy, dtype=float)
    sh_arr = np.asarray(solar_hour, dtype=float)
    if float(tilt_deg) == 0.0:
        return np.clip(ghi_arr, 0.0, None)

    lat = math.radians(float(lat_deg))
    beta = math.radians(float(tilt_deg))
    gamma = math.radians(float(azimuth_deg))
    albedo_arr = np.asarray(albedo, dtype=float)

    decl, _ = solar_declination_and_eot(doy_arr)
    omega = np.deg2rad(15.0 * (sh_arr - 12.0))

    # Sun direction vector (East, North, Up) and zenith cosine
    cos_decl = np.cos(decl)
    sin_decl = np.sin(decl)
    s_east = -cos_decl * np.sin(omega)
    s_north = math.cos(lat) * sin_decl - math.sin(lat) * cos_decl * np.cos(omega)
    cos_z = math.sin(lat) * sin_decl + math.cos(lat) * cos_decl * np.cos(omega)

    # Panel surface normal vector (clockwise azimuth from North: 180 deg = due South)
    n_east = math.sin(beta) * math.sin(gamma)
    n_north = math.sin(beta) * math.cos(gamma)
    n_up = math.cos(beta)
    cos_aoi = np.maximum(s_east * n_east + s_north * n_north + cos_z * n_up, 0.0)

    i0 = SOLAR_CONSTANT_WM2 * (1.0 + 0.033 * np.cos(2.0 * math.pi * doy_arr / 365.0))
    dhi, dni = erbs_decompose(ghi_arr, cos_z, i0)

    day_beam = (ghi_arr > 0.0) & (cos_z > 0.05)
    twilight = (ghi_arr > 0.0) & (~day_beam)
    cos_z_eff = np.maximum(cos_z, COS_ZEN_HORIZON_CAP)
    ai = np.clip(dni / i0, 0.0, 1.0)
    rb = np.where(day_beam, np.minimum(cos_aoi / cos_z_eff, 5.0), 0.0)

    poa_beam = dni * cos_z_eff * rb
    poa_diff = dhi * (ai * rb + (1.0 - ai) * 0.5 * (1.0 + math.cos(beta)))
    poa_ground = ghi_arr * albedo_arr * 0.5 * (1.0 - math.cos(beta))
    poa_day = np.maximum(poa_beam + poa_diff + poa_ground, 0.0)
    poa_twilight = np.maximum(ghi_arr * 0.5 * (1.0 + math.cos(beta)) + poa_ground, 0.0)
    return np.where(day_beam, poa_day, np.where(twilight, poa_twilight, 0.0))


# ---------------------------------------------------------------------------
# PV Module Power Physics & Direct Multi-Year Empirical Yield
# ---------------------------------------------------------------------------


def stc_efficiency(silicon_type: int = 1, mono_type: int = 1) -> float:
    if silicon_type == 1:
        if mono_type == 1:
            return STC_EFF_PERC
        if mono_type == 2:
            return 0.254
        if mono_type == 3:
            return 0.261
    elif silicon_type == 2:
        return 0.204
    raise ValueError(f"Unsupported PV silicon_type={silicon_type}, mono_type={mono_type}")


def wire_inv_eff() -> float:
    return WIRE_EFF * INVERTER_EFF


def adjusted_eff(
    efficiency: float,
    ambient_temp_c: float | np.ndarray,
    irradiance_wm2: float | np.ndarray,
    *,
    t_stc: float = T_STC_C,
    temp_coeff: float = TEMP_COEFF,
    t_noct: float = T_NOCT_C,
    g_ref: float = G_NOCT_WM2,
    t_ref: float = T_REF_NOCT_C,
) -> float | np.ndarray:
    """NOCT cell-temperature adjusted PV module efficiency."""
    cell_temp = ambient_temp_c + (irradiance_wm2 / g_ref) * (t_noct - t_ref)
    return efficiency * (1.0 + temp_coeff * (cell_temp - t_stc))


def power_output_w(eff: float | np.ndarray, irradiance_wm2: float | np.ndarray, area_m2: float):
    return irradiance_wm2 * eff * float(area_m2)


def levelized_degradation_factor(
    annual_deg_rate: float = 0.0,
    lifetime_years: int = int(BASE_LIFETIME_YEARS),
) -> float:
    """Levelized multi-year PV degradation multiplier `(1 / N) * sum_{y=0}^{N-1} (1 - d)^y`."""
    n_years = int(lifetime_years)
    if n_years <= 0:
        raise ValueError(f"lifetime_years must be positive, got {lifetime_years}")
    d = float(annual_deg_rate)
    if not (0.0 <= d < 1.0):
        raise ValueError(f"annual_deg_rate must be in [0, 1), got {annual_deg_rate}")
    if d == 0.0:
        return 1.0
    return float(sum((1.0 - d) ** y for y in range(n_years)) / float(n_years))


def monthly_albedo_array(
    hourly_temps: Mapping[int, np.ndarray],
    albedo: float = DEFAULT_ALBEDO,
    *,
    snow_albedo_freezing_only: bool = False,
    base_albedo: float = DEFAULT_ALBEDO,
) -> np.ndarray:
    """Return 12-month ground albedo array (applying snow albedo only to months with mean T <= 0 C when requested)."""
    alb = float(albedo)
    if not snow_albedo_freezing_only:
        return np.full(12, alb, dtype=float)
    return np.array(
        [alb if float(np.mean(hourly_temps[m])) <= 0.0 else float(base_albedo) for m in range(1, 13)],
        dtype=float,
    )


def calc_empirical_pv_yield(
    hourly_df: pd.DataFrame,
    lat_deg: float,
    area_m2: float,
    hourly_temps: Mapping[int, np.ndarray],
    *,
    tilt_deg: float,
    azimuth_deg: float = DEFAULT_AZIMUTH_DEG,
    albedo: float = DEFAULT_ALBEDO,
    snow_albedo_freezing_only: bool = False,
    snow_loss_frac: float = 0.0,
    annual_deg_rate: float = 0.0,
    lifetime_years: int = int(BASE_LIFETIME_YEARS),
) -> tuple[float, dict[int, float], pd.DataFrame]:
    """Compute annual/monthly PV energy (kWh) and monthly stats directly from empirical hourly POA.

    Zero Gaussian KDE smoothing is used (eliminating boundary zero-leakage and quadrature error);
    each hour's transposed POA irradiance is paired with that month's exact diurnal temperature.
    Polar-night months (`max GHI <= 0`) produce exact 0.0 kWh.
    Optional `snow_loss_frac` and `annual_deg_rate` scale delivered energy while keeping POA unchanged.
    """
    snow_f = float(snow_loss_frac)
    if not (0.0 <= snow_f <= 1.0):
        raise ValueError(f"snow_loss_frac must be in [0, 1], got {snow_loss_frac}")
    deg_factor = levelized_degradation_factor(annual_deg_rate, lifetime_years=lifetime_years)
    yield_mult = (1.0 - snow_f) * deg_factor

    mo = hourly_df["month"].to_numpy(dtype=int)
    doy = hourly_df["doy"].to_numpy(dtype=float)
    sh = hourly_df["solar_hour"].to_numpy(dtype=float)
    lh = hourly_df["local_hour"].to_numpy(dtype=int)
    ghi = hourly_df["ghi"].to_numpy(dtype=float)
    mo_alb = monthly_albedo_array(
        hourly_temps,
        albedo=albedo,
        snow_albedo_freezing_only=snow_albedo_freezing_only,
    )
    albedo_hr = mo_alb[mo - 1]

    poa = hay_davies_poa(
        ghi,
        doy,
        sh,
        lat_deg,
        tilt_deg,
        azimuth_deg=azimuth_deg,
        albedo=albedo_hr,
    )

    stc = stc_efficiency()
    wi = wire_inv_eff()
    temp_lut = np.vstack([hourly_temps[m] for m in range(1, 13)])  # shape (12, 24)
    t_amb = temp_lut[mo - 1, lh]
    p_hr_w = power_output_w(adjusted_eff(stc, t_amb, poa) * wi, poa, area_m2)

    monthly_kwh: dict[int, float] = {}
    rows: list[dict[str, float | str]] = []
    total_kwh = 0.0
    for m_idx, month_name in enumerate(MONTHS_ORDERED, start=1):
        mask = mo == m_idx
        days = DAYS_IN_MONTH[month_name]
        ghi_m = ghi[mask]
        poa_m = poa[mask]
        t_m = t_amb[mask]
        if ghi_m.size == 0 or float(np.max(ghi_m)) <= 0.0:
            kwh_m = 0.0
            daylight_frac = 0.0
            mean_ghi = 0.0
            mean_poa = 0.0
            max_poa = 0.0
            std_poa = 0.0
        else:
            # Mean hourly output across all recorded years scaled to standard non-leap month hours
            mean_w = float(np.mean(p_hr_w[mask]))
            kwh_m = (mean_w / 1000.0) * (days * 24.0) * yield_mult
            daylight_frac = float(np.mean(ghi_m > 0.0))
            mean_ghi = float(np.mean(ghi_m))
            mean_poa = float(np.mean(poa_m))
            max_poa = float(np.max(poa_m))
            std_poa = float(np.std(poa_m))

        monthly_kwh[m_idx] = float(kwh_m)
        total_kwh += float(kwh_m)
        rows.append(
            {
                "Month": month_name,
                "Daylight Fraction": daylight_frac,
                "Mean GHI (W/m2)": mean_ghi,
                "Mean POA (W/m2)": mean_poa,
                "Max POA (W/m2)": max_poa,
                "Std POA (W/m2)": std_poa,
                "Mean Temp (C)": float(np.mean(t_m)) if t_m.size else float(np.mean(hourly_temps[m_idx])),
                f"Monthly Yield (kWh/{area_m2:g}m2)": float(kwh_m),
            }
        )

    return float(total_kwh), monthly_kwh, pd.DataFrame(rows)


def find_optimal_fixed_tilt(
    hourly_df: pd.DataFrame,
    lat_deg: float,
    hourly_temps: Mapping[int, np.ndarray],
    *,
    azimuth_deg: float = DEFAULT_AZIMUTH_DEG,
    albedo: float = DEFAULT_ALBEDO,
    snow_albedo_freezing_only: bool = False,
    tilt_min_deg: int = 0,
    tilt_max_deg: int = 85,
) -> int:
    """Select integer south-facing fixed tilt maximizing annual empirical 1 m^2 PV yield."""
    best_tilt = int(tilt_min_deg)
    best_kwh = -1.0
    for tilt in range(int(tilt_min_deg), int(tilt_max_deg) + 1):
        kwh, _, _ = calc_empirical_pv_yield(
            hourly_df,
            lat_deg,
            1.0,
            hourly_temps,
            tilt_deg=float(tilt),
            azimuth_deg=azimuth_deg,
            albedo=albedo,
            snow_albedo_freezing_only=snow_albedo_freezing_only,
        )
        if kwh > best_kwh:
            best_kwh = kwh
            best_tilt = tilt
    return best_tilt


# ---------------------------------------------------------------------------
# PV Economics & NREL Table B5 Lifecycle Emissions
# ---------------------------------------------------------------------------


def solar_capex(area_m2: float, capex_price_usd_per_wdc: float = CAPEX_USD_PER_WDC) -> float:
    """PV CAPEX in 2024 USD (NREL/TP-7A40-87303 $1.16/Wdc 2022 -> 2024 USD)."""
    return float(1000.0 * stc_efficiency() * capex_price_usd_per_wdc * float(area_m2))


def solar_om_cost(area_m2: float, om_price_usd_per_kwdc_yr: float = OM_USD_PER_KWDC_YR_2024) -> float:
    """PV annual fixed O&M in 2024 USD/yr (escalated from 2022 USD)."""
    kw_dc = stc_efficiency() * float(area_m2)
    return float(kw_dc * om_price_usd_per_kwdc_yr)


def pv_lca_sum_kg_per_kwdc(lifetime_years: float = BASE_LIFETIME_YEARS) -> float:
    return float(
        C_MODULE_TOTAL
        + C_BOS_TOTAL
        + C_INSTALL_TOTAL
        + C_EOL_TOTAL
        + C_USE_TOTAL * (float(lifetime_years) / BASE_LIFETIME_YEARS)
    )


def pv_intensity_g_per_kwh(
    annual_kwh: float,
    area_m2: float,
    lifetime_years: float = BASE_LIFETIME_YEARS,
    eta_stc: float = STC_EFF_PERC,
) -> float:
    """Lifecycle GHG intensity (g CO2e/kWh) for delivered `annual_kwh` on fixed `area_m2`.

    Embodied emissions (`1000 * c_total * eta_stc * area_m2`) depend solely on installed
    area/DC capacity and remain invariant to snow soiling or module degradation losses when
    `annual_kwh` represents net delivered annual generation.
    """
    if annual_kwh <= 0.0:
        return float("inf")
    p_dc_kw = float(eta_stc) * float(area_m2)
    c_total = pv_lca_sum_kg_per_kwdc(lifetime_years)
    return float((1000.0 * c_total * p_dc_kw) / (float(lifetime_years) * float(annual_kwh)))
