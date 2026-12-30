"""Onshore wind turbine resource, power, NREL cost, and Padey (2012) LCA models.

Cost scaling combines:
- Rotor/Nacelle Assembly (RNA), foundation, installation & O&M: Fingersh, Hand & Laxson
  (2006, NREL/TP-500-40566, https://doi.org/10.2172/897434), escalated 2002 -> 2024 USD
  with Wright's Law learning.
- Balance-of-System (BOS) linear per-kW rates (transport, site access/roads, electrical
  infrastructure, engineering/permits): Stehly, Duffy & Mulas Hernando (2024, Cost of Wind
  Energy Review: 2024 Edition, NREL/PR-5000-91775, https://doi.org/10.2172/2479271),
  modeled via NREL LandBOSSE (Eberle et al. 2019, https://doi.org/10.2172/1569457;
  Key, Roberts & Eberle 2022, https://doi.org/10.1177/0309524X211060234), escalated
  2023 -> 2024 USD via BLS CPI-U. Replaces Fingersh (2006) cubic BOS terms that diverge
  above their 5 MW calibration ceiling.
- Non-linear tall-tower scaling (`m_tower = 19.828 * H^2.0282` at $2.9/kg 2015 USD -> 2024 USD):
  Moné et al. (2017, 2015 Cost of Wind Energy Review, NREL/TP-6A20-66861,
  https://doi.org/10.2172/1351062) / NREL WISDEM (`nrel_csm_mass_2015` & `TowerCost2015`),
  validated against Lantz et al. (2019, NREL/TP-5000-73629, https://doi.org/10.2172/1515397).

Speeds are extrapolated from the anemometer height of each site (`H0 = 10.0 m` AGL). The Padey Table 2
regression is evaluated at its native 50 m reference height. Weibull parameters and Chebyshev
coefficients are read from the first-stage CSV and `data/cp_chebyshev_coeffs.json`.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Mapping

import numpy as np
import pandas as pd
from numba import njit
from numpy.polynomial.chebyshev import chebvander, chebval
from scipy.integrate import quad
from scipy.interpolate import RegularGridInterpolator

from mine_energy.config import SHARED_DATA_DIR
from mine_energy.economics import DAYS_IN_MONTH, MONTHS_ORDERED

# ---------------------------------------------------------------------------
# Turbine Operating Thresholds & Escalation / Learning Constants
# ---------------------------------------------------------------------------

# Wind turbine operating speed thresholds (m/s)
V_CUT_IN: float = 3.25
V_RATED: float = 9.75
V_CUT_OUT: float = 25.0
# Physical lower bound on rotor specific power P_r / (pi*R^2) [W/m^2] (IEC Class III low-wind floor;
# prevents unphysical ultra-low specific-power designs in Joint 11-Var while keeping all CS1-CS3 optima interior)
MIN_SPECIFIC_POWER_W_M2: float = 150.0
CHEB_DEGREE: int = 15
DEFAULT_H0_M: float = 10.0  # Standard ECCC/WMO anemometer height AGL
HELLMANN_ALPHA: float = 1.0 / 7.0  # Standard 1/7 Hellmann power-law shear exponent (sensitivity case)
RHO_AIR_0: float = 1.225  # kg/m^3 at ISA sea level (15 C, 101.325 kPa)
R_DRY_AIR: float = 287.05  # J/(kg*K) specific gas constant for dry air (IEC 61400-12-1)

# NREL 2002 -> 2024 component cost escalation (BLS/FRED PPI M13 annual averages; BLS CPI-U fallback)
# CPI source: https://www.bls.gov/cpi/tables/supplemental-files/historical-cpi-u-202412.pdf
# PPI source: U.S. BLS Public API (M13 annual averages, 2002 -> 2024; series IDs inline below)
# Base cost formulas: NREL Wind Turbine Design Cost and Scaling Model (Fingersh et al., 2006; 2002 USD)
CPI_2002_2024: float = 313.689 / 179.9
PPI_2002_2024: dict[str, float] = {
    "blade": 280.465 / 111.6,                          # PCU326199326199A (Fiberglass/reinforced plastics)
    "gearbox": 388.360 / 172.2,                        # PCU333612333612  (Speed changer, drive & gear mfg)
    "low_speed_shaft": 377.430 / 157.8,                # PCU333613333613  (Mech power transmission equip)
    "main_bearings": 359.197 / 170.7,                  # PCU332991332991  (Ball and roller bearing mfg)
    "mechanical_brake": 377.430 / 157.8,               # PCU333613333613  (Mech power transmission equip)
    "generator": 291.843 / 142.0,                      # PCU335312335312  (Motor and generator mfg)
    "vfd": 288.176 / 150.0,                            # PCU335314335314  (Relay and industrial control mfg)
    "electrical_connection": CPI_2002_2024,            # CPI-U fallback
    "pitch": 284.416 / 131.5,                          # PCU333995333995  (Fluid power cylinder & actuator)
    "yaw": 284.416 / 131.5,                            # PCU333995333995  (Fluid power cylinder & actuator)
    "control_safety": 288.176 / 150.0,                 # PCU335314335314  (Relay and industrial control mfg)
    "hydraulic_cooling": 297.964 / 131.4,              # PCU333415333415  (AC, warm air & refrig equip)
    "hub": 350.090 / 148.6,                            # PCU331511331511  (Iron foundries)
    "nose_cone": 280.465 / 111.6,                      # PCU326199326199A (Fiberglass/reinforced plastics)
    "mainframe": CPI_2002_2024,                        # CPI-U fallback
    "nacelle_cover": 280.465 / 111.6,                  # PCU326199326199A (Fiberglass/reinforced plastics)
    "foundation": 390.897 / 153.0,                     # PCU327320327320  (Ready-mix concrete mfg)
    "installation": CPI_2002_2024,                     # CPI-U fallback
}

# ---------------------------------------------------------------------------
# BOS & Tall-Tower Escalation Constants (Valid to 7 MW / 175 m)
# ---------------------------------------------------------------------------
# BLS CPI-U U.S. City Average, All Items (1982-84=100) annual averages:
#   2015 = 237.017, 2023 = 304.702, 2024 = 313.689
#   Source: https://www.bls.gov/cpi/tables/supplemental-files/historical-cpi-u-202412.pdf
CPI_2015_2024: float = 313.689 / 237.017
CPI_2023_2024: float = 313.689 / 304.702

# Stehly, Duffy & Mulas Hernando (2024), Cost of Wind Energy Review: 2024 Edition,
#   NREL/PR-5000-91775, https://doi.org/10.2172/2479271 (LandBOSSE-modeled 200 MW land-based
#   reference plant in 2023 USD; BOS breakdown without double-counting geometry-dependent
#   Fingersh `foundation` [$120/kW ref] or `installation` [$100/kW ref]).
# LandBOSSE methodology:
#   Eberle et al. (2019), NREL/TP-6A20-72201, https://doi.org/10.2172/1569457
#   Key, Roberts & Eberle (2022), Wind Engineering 46(3):896-913, https://doi.org/10.1177/0309524X211060234
BOS_TRANSPORT_2023_USD_PER_KW: float = 194.0   # Wind turbine transport (logistics/shipping)
BOS_ROADS_CIVIL_2023_USD_PER_KW: float = 47.0  # Site access, staging, and facilities
BOS_ELEC_IFACE_2023_USD_PER_KW: float = 72.0   # Electrical infrastructure
BOS_ENG_PERMITS_2023_USD_PER_KW: float = 50.0  # Development ($36/kW) + engineering & PM ($14/kW)
BOS_LINEAR_2024_USD_PER_KW: float = (
    BOS_TRANSPORT_2023_USD_PER_KW
    + BOS_ROADS_CIVIL_2023_USD_PER_KW
    + BOS_ELEC_IFACE_2023_USD_PER_KW
    + BOS_ENG_PERMITS_2023_USD_PER_KW
) * CPI_2023_2024

# Moné et al. (2017), 2015 Cost of Wind Energy Review, NREL/TP-6A20-66861,
#   https://doi.org/10.2172/1351062 (LBNL co-accession: https://doi.org/10.2172/1366436)
#   WISDEM `nrel_csm_mass_2015.py` & `turbine_costsse_2015.py` (`TowerCost2015`, where
#   assembly/overhead/profit/transport adders default to 0.0; CPI-only structural steel).
# Tall-tower cost/height benchmark:
#   Lantz et al. (2019), NREL/TP-5000-73629, https://doi.org/10.2172/1515397
WISDEM_TOWER_MASS_COEFF: float = 19.828        # kg / m^b
WISDEM_TOWER_MASS_EXP: float = 2.0282          # H_hub exponent
WISDEM_TOWER_COST_2015_USD_PER_KG: float = 2.9 # USD/kg (2015 USD)
WISDEM_TOWER_USD_COEFF_2024: float = (
    WISDEM_TOWER_COST_2015_USD_PER_KG * WISDEM_TOWER_MASS_COEFF * CPI_2015_2024
)

# Wright's Law learning multipliers (global cumulative wind GW: 2002 -> 2024)
# Sources:
#   - OPEX learning rate (9% up to 2018; 12-18% projected 2018-2040): LBNL
#     https://eta-publications.lbl.gov/sites/default/files/opex_paper_final.pdf
#   - CAPEX learning rate (7%):
#     https://www.sciencedirect.com/science/article/pii/S2589004222006496
#   - Wright's Law methodology: Rubin et al. (2015), Energy Policy 86, 198-218
#     https://doi.org/10.1016/j.enpol.2015.06.011
TOTAL_WIND_CAP_2002: float = 30.723  # GW global cumulative wind (2002)
TOTAL_WIND_CAP_2024: float = 1132.657  # GW global cumulative wind (2024)
LR_OPEX: float = 0.09
LR_CAPEX: float = 0.07
N_DOUBLINGS: float = math.log(TOTAL_WIND_CAP_2024 / TOTAL_WIND_CAP_2002, 2.0)
TECH_MULT_OPEX: float = (1.0 - LR_OPEX) ** N_DOUBLINGS
TECH_MULT_CAPEX: float = (1.0 - LR_CAPEX) ** N_DOUBLINGS

# Padey et al. (2012) Table 2 wind LCA matrix (g CO2e/kWh vs. 50 m mean speed & lifetime)
# Source: https://onlinelibrary.wiley.com/doi/epdf/10.1111/j.1530-9290.2012.00466.x
# Reference 2012 U.S. average hub height (83.8 m, informational):
#   https://www1.eere.energy.gov/wind/pdfs/2012_wind_technologies_market_report.pdf
PADEY_SPEEDS_MS: np.ndarray = np.array(
    [4.0, 4.5, 5.0, 5.5, 6.0, 6.5, 7.0, 7.5, 8.0, 8.5, 9.0], dtype=float
)
PADEY_LIFETIMES_YR: np.ndarray = np.array([10.0, 20.0, 30.0], dtype=float)
PADEY_I_G_PER_KWH: np.ndarray = np.array(
    [
        [76.7, 38.3, 25.6],
        [53.7, 26.9, 17.9],
        [40.2, 20.1, 13.4],
        [31.7, 15.9, 10.6],
        [26.1, 13.0, 8.7],
        [22.2, 11.1, 7.4],
        [19.4, 9.7, 6.5],
        [17.2, 8.6, 5.8],
        [15.7, 7.9, 5.2],
        [14.5, 7.3, 4.8],
        [13.6, 6.8, 4.5],
    ],
    dtype=float,
)
_PADEY_INTERP = RegularGridInterpolator(
    (PADEY_SPEEDS_MS, PADEY_LIFETIMES_YR),
    PADEY_I_G_PER_KWH,
    bounds_error=False,
    fill_value=None,
)

# ---------------------------------------------------------------------------
# Weibull physics & vertical extrapolation (Justus & Mikhail 1976)
# ---------------------------------------------------------------------------


@njit
def weibull_pdf(k: float, c: float, v: float) -> float:
    return (k / (c**k)) * (v ** (k - 1.0)) * math.exp(-((v / c) ** k))


@njit
def weibull_cdf_scalar(k: float, c: float, v: float) -> float:
    return 1.0 - math.exp(-((v / c) ** k))


@njit
def shear_coefficient(c0: float, h0: float) -> float:
    num = 0.37 - 0.0881 * math.log(c0)
    denom = 1.0 - 0.0881 * math.log(h0 / 10.0)
    return num / denom


@njit
def compute_c(h: float, c0: float, h0: float, alpha: float) -> float:
    return c0 * ((h / h0) ** alpha)


@njit
def compute_k(h: float, k0: float, h0: float) -> float:
    """Justus-Mikhail hub-height shape factor scaling."""
    num = 1.0 - 0.0881 * math.log(h0 / 10.0)
    denom = 1.0 - 0.0881 * math.log(h / 10.0)
    return k0 * (num / denom)


def density_adj(hub_height_m: float) -> float:
    """Air density ratio rho(H)/rho_0 at hub height (m)."""
    return math.exp(-0.297 / 3048.0 * float(hub_height_m))


def weibull_vmax_quantile(
    k: float, c: float, hours_per_month: float = 730.0, calm_frac: float = 0.0
) -> float:
    """Hybrid Weibull extreme-wind quantile where P(V > v_max) = (1 - f0)*exp(-(v/c)^k) = 1/N_h."""
    eff_n = max((1.0 - float(calm_frac)) * float(hours_per_month), 1.0 + 1e-12)
    return float(c * (math.log(eff_n) ** (1.0 / k)))


def load_speeds_from_eccc_csv(csv_path: Path) -> np.ndarray:
    """Load hourly wind speeds from an ECCC CSV, converting km/h -> m/s."""
    df = pd.read_csv(csv_path, usecols=["Wind Spd (km/h)"])
    speeds = pd.to_numeric(df["Wind Spd (km/h)"], errors="coerce").dropna().to_numpy(dtype=float)
    return speeds / 3.6


def load_monthly_air_density_from_eccc_csv(csv_path: Path) -> float:
    """Compute monthly mean station air density (kg/m^3) from ECCC Temp (C) & Stn Press (kPa).

    Uses IEC 61400-12-1 dry-air ideal gas equation rho = P / (R_dry * T_K) over paired valid rows.
    """
    df = pd.read_csv(csv_path, usecols=["Temp (°C)", "Stn Press (kPa)"])
    t_c = pd.to_numeric(df["Temp (°C)"], errors="coerce")
    p_kpa = pd.to_numeric(df["Stn Press (kPa)"], errors="coerce")
    valid = t_c.notna() & p_kpa.notna() & (t_c > -273.15) & (p_kpa > 0.0)
    if not bool(valid.any()):
        return RHO_AIR_0
    rho_vals = (p_kpa[valid].to_numpy(dtype=float) * 1000.0) / (
        R_DRY_AIR * (t_c[valid].to_numpy(dtype=float) + 273.15)
    )
    return float(np.mean(rho_vals))


def load_monthly_weibull_csv(csv_path: Path) -> dict[str, tuple[float, float]]:
    """Load {Month: (k, c)} directly from a Stage 1 weibull_parameters_summary.csv."""
    df = pd.read_csv(csv_path)
    k_col = "k" if "k" in df.columns else "k (Shape)"
    c_col = "c" if "c" in df.columns else "c (Scale)"
    abbr_to_full = {m[:3].lower(): m for m in MONTHS_ORDERED}
    full_lower_to_full = {m.lower(): m for m in MONTHS_ORDERED}
    out: dict[str, tuple[float, float]] = {}
    for _, row in df.iterrows():
        raw = str(row["Month"]).strip().lower()
        month = full_lower_to_full.get(raw) or abbr_to_full.get(raw)
        if month is not None:
            out[month] = (float(row[k_col]), float(row[c_col]))
    if set(out.keys()) != set(MONTHS_ORDERED):
        missing = set(MONTHS_ORDERED) - set(out.keys())
        raise ValueError(f"Incomplete Weibull CSV {csv_path}; missing months: {sorted(missing)}")
    return {m: out[m] for m in MONTHS_ORDERED}


def load_monthly_wind_extras_csv(csv_path: Path) -> tuple[dict[str, float], dict[str, float]]:
    """Load ({Month: calm_frac}, {Month: rho_stn_kg_m3}) from Stage 1 Weibull summary CSV.

    Defaults gracefully to calm_frac=0.0 and rho_stn=RHO_AIR_0 if a CSV omits those columns.
    """
    df = pd.read_csv(csv_path)
    abbr_to_full = {m[:3].lower(): m for m in MONTHS_ORDERED}
    full_lower_to_full = {m.lower(): m for m in MONTHS_ORDERED}
    has_calm = "Calm Fraction" in df.columns
    has_rho = "Mean Air Density (kg/m3)" in df.columns
    calm_out: dict[str, float] = {}
    rho_out: dict[str, float] = {}
    for _, row in df.iterrows():
        raw = str(row["Month"]).strip().lower()
        month = full_lower_to_full.get(raw) or abbr_to_full.get(raw)
        if month is not None:
            calm_out[month] = float(row["Calm Fraction"]) if has_calm else 0.0
            rho_out[month] = float(row["Mean Air Density (kg/m3)"]) if has_rho else RHO_AIR_0
    if set(calm_out.keys()) != set(MONTHS_ORDERED):
        missing = set(MONTHS_ORDERED) - set(calm_out.keys())
        raise ValueError(f"Incomplete Weibull CSV {csv_path}; missing months: {sorted(missing)}")
    return (
        {m: calm_out[m] for m in MONTHS_ORDERED},
        {m: rho_out[m] for m in MONTHS_ORDERED},
    )


# ---------------------------------------------------------------------------
# Chebyshev Cp(v, P_r) model
# ---------------------------------------------------------------------------


def scale_to_cheb(v: float | np.ndarray) -> float | np.ndarray:
    return 2.0 * (np.asarray(v, dtype=float) - V_CUT_IN) / (V_RATED - V_CUT_IN) - 1.0


def load_chebyshev_coeffs(json_path: Path | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Load degree-15 Chebyshev (A, B) arrays from shared data/cp_chebyshev_coeffs.json."""
    path = json_path or (SHARED_DATA_DIR / "cp_chebyshev_coeffs.json")
    raw = json.loads(path.read_text(encoding="utf-8"))
    a = np.array([float(raw[f"A_{i}"]) for i in range(CHEB_DEGREE + 1)], dtype=float)
    b = np.array([float(raw[f"B_{i}"]) for i in range(CHEB_DEGREE + 1)], dtype=float)
    return a, b


def fit_chebyshev_cp(
    nrel_dir: Path | None = None,
    out_json: Path | None = None,
) -> tuple[np.ndarray, np.ndarray, dict[str, float]]:
    """Fit bivariate degree-15 Chebyshev Cp(v, P_r) via OLS on NREL onshore curves."""
    data_dir = nrel_dir or (SHARED_DATA_DIR / "nrel_turbines")
    file_names = ["2.3MW_nrel.csv", "4MW_nrel.csv", "5.5MW_nrel.csv", "7MW_nrel.csv"]
    v_list, pr_list, cp_list = [], [], []
    per_turbine = []

    for fname in file_names:
        df = pd.read_csv(data_dir / fname)
        v = df["Wind Speed [m/s]"].to_numpy(dtype=float)
        cp = df["Cp [-]"].to_numpy(dtype=float)
        pr_kw = float(fname.split("MW")[0]) * 1000.0
        mask = (v >= V_CUT_IN) & (v <= V_RATED)
        v_fit, cp_fit = v[mask], cp[mask]
        pr_fit = np.full_like(v_fit, pr_kw)
        per_turbine.append((fname.replace(".csv", ""), v_fit, pr_fit, cp_fit))
        v_list.append(v_fit)
        pr_list.append(pr_fit)
        cp_list.append(cp_fit)

    v_all = np.concatenate(v_list)
    pr_all = np.concatenate(pr_list)
    cp_all = np.concatenate(cp_list)

    t_mat = chebvander(scale_to_cheb(v_all), CHEB_DEGREE)
    design = np.hstack([t_mat, pr_all[:, None] * t_mat])
    theta, *_ = np.linalg.lstsq(design, cp_all, rcond=None)
    a = theta[: CHEB_DEGREE + 1]
    b = theta[CHEB_DEGREE + 1 :]

    metrics: dict[str, float] = {}
    for label, v_fit, pr_fit, cp_fit in per_turbine:
        pred = calc_cp(v_fit, pr_fit, coeffs=(a, b))
        metrics[label] = float(np.sqrt(np.mean((cp_fit - pred) ** 2)))

    if out_json is not None:
        out_json.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            **{f"A_{i}": float(a[i]) for i in range(CHEB_DEGREE + 1)},
            **{f"B_{i}": float(b[i]) for i in range(CHEB_DEGREE + 1)},
        }
        out_json.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    return a, b, metrics


def calc_cp(
    v: float | np.ndarray,
    pr_kw: float | np.ndarray,
    coeffs: tuple[np.ndarray, np.ndarray] | None = None,
) -> float | np.ndarray:
    """Evaluate Chebyshev power coefficient Cp(v, P_r) with P_r in kW."""
    a, b = load_chebyshev_coeffs() if coeffs is None else coeffs
    x = scale_to_cheb(v)
    if np.isscalar(pr_kw):
        c = a + b * float(pr_kw)
        val = chebval(x, c)
        return float(val) if np.isscalar(v) else val

    pr_arr = np.asarray(pr_kw, dtype=float)
    x_arr = np.asarray(x, dtype=float)
    out = np.empty_like(x_arr)
    for i in range(x_arr.size):
        out.ravel()[i] = chebval(x_arr.ravel()[i], a + b * pr_arr.ravel()[i])
    return out.reshape(np.asarray(v).shape)


def calc_power_mech(
    radius_m: float,
    wind_speed_ms: float | np.ndarray,
    cp: float | np.ndarray,
    rho0: float | np.ndarray = RHO_AIR_0,
):
    """Mechanical aerodynamic power in Watts."""
    area = math.pi * (float(radius_m) ** 2)
    return 0.5 * rho0 * area * (wind_speed_ms**3) * cp


# ---------------------------------------------------------------------------
# Energy production & NREL 2002 cost model
# ---------------------------------------------------------------------------


def monthly_power_output_elec(
    pr_kw: float,
    radius_m: float,
    k: float,
    c: float,
    n_hours: float,
    hub_height_m: float,
    *,
    n_drivetrain: float = 1.0,
    rho_stn: float = RHO_AIR_0,
    calm_frac: float = 0.0,
    loss_fraction: float = 0.0,
    coeffs: tuple[np.ndarray, np.ndarray] | None = None,
) -> float:
    """Monthly electrical energy (kWh) integrating capped Region 2 (Chebyshev) + Region 3 (rated).

    NREL turbine CSV ``Cp`` is already net electrical ``Cp_e`` (drivetrain losses included,
    so ``n_drivetrain`` defaults to 1.0). Applies IEC 61400-12-1 air density (station Temp/Press
    scaled to hub height), Takle & Brown (1978) hybrid calm-fraction scaling ``(1 - calm_frac)``,
    and optional farm wake/turbulence/icing loss scaling ``(1 - loss_fraction)``.
    """
    cheb = load_chebyshev_coeffs() if coeffs is None else coeffs
    rho_hub = float(rho_stn) * density_adj(hub_height_m)
    pr_cap = float(pr_kw)

    def _integrand(v: float) -> float:
        cp_v = float(calc_cp(v, pr_cap, coeffs=cheb))
        pm_kw = float(calc_power_mech(radius_m, v, cp_v, rho0=rho_hub)) / 1000.0
        # Cap Region-2 net electrical power at generator rated capacity
        return min(pm_kw, pr_cap) * weibull_pdf(k, c, v)

    term1, _ = quad(_integrand, V_CUT_IN, V_RATED)
    cp_rated = float(calc_cp(V_RATED, pr_cap, coeffs=cheb))
    p_mech_rated_kw = float(calc_power_mech(radius_m, V_RATED, cp_rated, rho0=rho_hub)) / 1000.0
    if p_mech_rated_kw >= pr_cap:
        term2 = pr_cap * (weibull_cdf_scalar(k, c, V_CUT_OUT) - weibull_cdf_scalar(k, c, V_RATED))
    else:
        # High-specific-power fixed design (e.g. Enercon E-70) reaches P_r above V_RATED;
        # cap continuously by aerodynamic power to prevent Betz-violating jumps at V_RATED.
        def _integrand_r3(v: float) -> float:
            pm_kw = float(calc_power_mech(radius_m, v, cp_rated, rho0=rho_hub)) / 1000.0
            return min(pm_kw, pr_cap) * weibull_pdf(k, c, v)

        term2, _ = quad(_integrand_r3, V_RATED, V_CUT_OUT)
    return float(
        (term1 + term2)
        * (1.0 - float(calm_frac))
        * (1.0 - float(loss_fraction))
        * n_drivetrain
        * n_hours
    )


def monthly_energy_breakdown(
    pr_kw: float,
    radius_m: float,
    hub_height_m: float,
    monthly_weibull: Mapping[str, tuple[float, float]],
    *,
    h0_m: float = DEFAULT_H0_M,
    n_drivetrain: float = 1.0,
    monthly_calm_frac: Mapping[str, float] | None = None,
    monthly_rho_stn: Mapping[str, float] | None = None,
    loss_fraction: float = 0.0,
    use_hellmann: bool = False,
    coeffs: tuple[np.ndarray, np.ndarray] | None = None,
) -> dict[str, float]:
    """Return {Month: kWh} for a turbine at hub_height_m given site monthly Weibull (k0, c0)."""
    cheb = load_chebyshev_coeffs() if coeffs is None else coeffs
    out: dict[str, float] = {}
    for month in MONTHS_ORDERED:
        k0, c0 = monthly_weibull[month]
        calm_f = float(monthly_calm_frac[month]) if monthly_calm_frac is not None else 0.0
        rho_s = float(monthly_rho_stn[month]) if monthly_rho_stn is not None else RHO_AIR_0
        if use_hellmann:
            alpha = HELLMANN_ALPHA
            k_adj = float(k0)
        else:
            alpha = shear_coefficient(c0, h0_m)
            k_adj = compute_k(hub_height_m, k0, h0_m)
        c_adj = compute_c(hub_height_m, c0, h0_m, alpha)
        hours = DAYS_IN_MONTH[month] * 24.0
        out[month] = monthly_power_output_elec(
            pr_kw,
            radius_m,
            k_adj,
            c_adj,
            hours,
            hub_height_m,
            n_drivetrain=n_drivetrain,
            rho_stn=rho_s,
            calm_frac=calm_f,
            loss_fraction=loss_fraction,
            coeffs=cheb,
        )
    return out


def annual_energy_production(
    pr_kw: float,
    radius_m: float,
    hub_height_m: float,
    monthly_weibull: Mapping[str, tuple[float, float]],
    *,
    h0_m: float = DEFAULT_H0_M,
    n_drivetrain: float = 1.0,
    monthly_calm_frac: Mapping[str, float] | None = None,
    monthly_rho_stn: Mapping[str, float] | None = None,
    loss_fraction: float = 0.0,
    use_hellmann: bool = False,
    coeffs: tuple[np.ndarray, np.ndarray] | None = None,
) -> float:
    return float(
        sum(
            monthly_energy_breakdown(
                pr_kw,
                radius_m,
                hub_height_m,
                monthly_weibull,
                h0_m=h0_m,
                n_drivetrain=n_drivetrain,
                monthly_calm_frac=monthly_calm_frac,
                monthly_rho_stn=monthly_rho_stn,
                loss_fraction=loss_fraction,
                use_hellmann=use_hellmann,
                coeffs=coeffs,
            ).values()
        )
    )


def calc_icc(radius_m: float, pr_watts: float, hub_height_m: float) -> float:
    """Onshore wind Initial Capital Cost in 2024 USD (Fingersh RNA + LandBOSSE BOS + WISDEM tower).

    Combines:
    - Fingersh et al. (2006, NREL/TP-500-40566) RNA components (3 blades; 2002 -> 2024 USD with
      Wright's Law learning) and geometry-dependent foundation & installation (BOP, no learning).
    - Stehly et al. (2024, NREL/PR-5000-91775) LandBOSSE linear BOS ($/kW, 2023 -> 2024 USD,
      no Wright's Law learning) for transport, site access/roads, electrical interface, and
      engineering/permits.
    - Moné et al. (2017, NREL/TP-6A20-66861) WISDEM 2015 tall-tower scaling (`19.828 * H^2.0282`
      at $2.9/kg 2015 USD -> 2024 USD, CPI-only).
    """
    r = float(radius_m)
    pr = float(pr_watts)
    pr_kw = 0.001 * pr
    h = float(hub_height_m)

    # Fingersh et al. (2006, NREL/TP-500-40566) blade equation is per single blade -> 3x for 3-blade rotor
    # Clamp small-R polynomial components >= 0.0 before PPI/Wright scaling
    blade = (
        3.0
        * max(0.0, (0.4019 * r**3 - 955.24 + 2.7445 * r**2.5025) / 0.72)
        * PPI_2002_2024["blade"]
        * TECH_MULT_CAPEX
    )
    gearbox = (16.45 * pr_kw**1.249) * PPI_2002_2024["gearbox"] * TECH_MULT_CAPEX
    low_speed_shaft = max(0.0, 0.01 * (2 * r) ** 2.887) * PPI_2002_2024["low_speed_shaft"] * TECH_MULT_CAPEX
    main_bearings = (
        max(0.0, (0.64768 * r / 75.0 - 0.01068672) * (2 * r) ** 2.5)
        * PPI_2002_2024["main_bearings"]
        * TECH_MULT_CAPEX
    )
    mechanical_brake = max(0.0, 1.9894e-3 * pr - 0.1141) * PPI_2002_2024["mechanical_brake"] * TECH_MULT_CAPEX

    generator = (0.065 * pr) * PPI_2002_2024["generator"] * TECH_MULT_CAPEX
    vfd = (0.079 * pr) * PPI_2002_2024["vfd"] * TECH_MULT_CAPEX
    elec_conn = (0.04 * pr) * PPI_2002_2024["electrical_connection"] * TECH_MULT_CAPEX

    pitch = (0.480168 * (2 * r) ** 2.6578) * PPI_2002_2024["pitch"] * TECH_MULT_CAPEX
    yaw = (0.0678 * (2 * r) ** 2.964) * PPI_2002_2024["yaw"] * TECH_MULT_CAPEX
    control_safety = 35_000.0 * PPI_2002_2024["control_safety"] * TECH_MULT_CAPEX

    hydraulic_cooling = (0.012 * pr) * PPI_2002_2024["hydraulic_cooling"] * TECH_MULT_CAPEX
    hub = (2.0061666 * r**2.53 + 24_141.275) * PPI_2002_2024["hub"] * TECH_MULT_CAPEX
    nose_cone = max(0.0, 206.09 * r - 2899.185) * PPI_2002_2024["nose_cone"] * TECH_MULT_CAPEX
    mainframe = (11.9173875 * (2 * r) ** 1.953) * PPI_2002_2024["mainframe"] * TECH_MULT_CAPEX
    nacelle_cover = (1.1537e-2 * pr + 3849.7) * PPI_2002_2024["nacelle_cover"] * TECH_MULT_CAPEX

    # Civil/structural BOS: WISDEM 2015 H^2.0282 tower + geometry-dependent Fingersh foundation & installation (no TECH_MULT_CAPEX)
    tower = WISDEM_TOWER_USD_COEFF_2024 * (h**WISDEM_TOWER_MASS_EXP)
    foundation = (303.24 * (math.pi * r**2 * h) ** 0.4037) * PPI_2002_2024["foundation"]
    installation = (1.965 * (2 * h * r) ** 1.1736) * PPI_2002_2024["installation"]

    # Stehly et al. (2024) LandBOSSE linear BOS (already in 2023$ -> CPI_2023_2024 only, no TECH_MULT_CAPEX)
    roads_civil = pr_kw * BOS_ROADS_CIVIL_2023_USD_PER_KW * CPI_2023_2024
    elec_iface = pr_kw * BOS_ELEC_IFACE_2023_USD_PER_KW * CPI_2023_2024
    eng_permits = pr_kw * BOS_ENG_PERMITS_2023_USD_PER_KW * CPI_2023_2024
    transport = pr_kw * BOS_TRANSPORT_2023_USD_PER_KW * CPI_2023_2024

    return float(
        blade
        + gearbox
        + low_speed_shaft
        + main_bearings
        + mechanical_brake
        + generator
        + vfd
        + elec_conn
        + pitch
        + yaw
        + control_safety
        + hydraulic_cooling
        + hub
        + nose_cone
        + mainframe
        + nacelle_cover
        + tower
        + foundation
        + roads_civil
        + elec_iface
        + eng_permits
        + transport
        + installation
    )


def calculate_yearly_om(pr_watts: float, aep_wh: float) -> float:
    """Annual wind operating expenses (2024 USD/yr) with P_r in W and AEP in Wh/yr.

    Sources:
      - NREL 2002 Wind Cost & Scaling Model (Tables 1 & 2, Sec. 3.4.1)
      - Operating expense breakdown reference:
        https://www.sciencedirect.com/science/article/pii/S0306261918310201#b0250
      - CPI escalation (BLS historical CPI-U 2002 -> 2024):
        https://www.bls.gov/cpi/tables/supplemental-files/historical-cpi-u-202412.pdf
    """
    # Levelized replacement cost = $10.70/kW-yr ($0.0107/W-yr) per Fingersh et al. (2006) Sec. 3.4.1
    replacement = 0.0107 * float(pr_watts) * TECH_MULT_OPEX
    om = 7e-6 * float(aep_wh) * TECH_MULT_OPEX
    land_lease = 1.08e-6 * float(aep_wh)
    return float((replacement + om + land_lease) * CPI_2002_2024)


# ---------------------------------------------------------------------------
# Padey et al. (2012) wind lifecycle emissions
# ---------------------------------------------------------------------------


def weibull_mean_speed(k: float, c: float) -> float:
    return float(c * math.gamma(1.0 + 1.0 / k))


def annual_mean_wind_speed(
    monthly_weibull: Mapping[str, tuple[float, float]],
    *,
    h_new: float = 50.0,
    h_ref: float = DEFAULT_H0_M,
    monthly_calm_frac: Mapping[str, float] | None = None,
    use_hellmann: bool = False,
) -> float:
    """Hours-weighted annual mean wind speed (m/s) extrapolated from h_ref to h_new."""
    total_vh = 0.0
    total_h = 0.0
    for month in MONTHS_ORDERED:
        k0, c0 = monthly_weibull[month]
        calm_f = float(monthly_calm_frac[month]) if monthly_calm_frac is not None else 0.0
        if use_hellmann:
            alpha = HELLMANN_ALPHA
            k_adj = float(k0)
        else:
            alpha = shear_coefficient(c0, h_ref)
            k_adj = compute_k(h_new, k0, h_ref)
        c_adj = compute_c(h_new, c0, h_ref, alpha)
        hours = DAYS_IN_MONTH[month] * 24.0
        total_vh += (1.0 - calm_f) * weibull_mean_speed(k_adj, c_adj) * hours
        total_h += hours
    return total_vh / total_h


def intensity_g_per_kwh(v_mean_50m: float, lifetime: float = 30.0) -> float:
    """Padey et al. (2012) wind LCA intensity (g CO2e/kWh).

    Uses bilinear interpolation inside [4.0, 9.0] m/s and local log-log power-law
    extrapolation outside [4.0, 9.0] m/s (preserving monotone I ~ v^-3 behavior
    for low-wind sites such as Mayo CS2 where v_50m < 4.0 m/s).
    """
    lt = float(np.clip(lifetime, PADEY_LIFETIMES_YR.min(), PADEY_LIFETIMES_YR.max()))
    v_in = float(v_mean_50m)
    v_lo = float(PADEY_SPEEDS_MS[0])
    v_hi = float(PADEY_SPEEDS_MS[-1])
    if v_in < v_lo:
        v_next = float(PADEY_SPEEDS_MS[1])
        i0 = float(_PADEY_INTERP([[v_lo, lt]])[0])
        i1 = float(_PADEY_INTERP([[v_next, lt]])[0])
        beta = math.log(i1 / i0) / math.log(v_next / v_lo)
        return float(i0 * (max(v_in, 0.5) / v_lo) ** beta)
    if v_in > v_hi:
        v_prev = float(PADEY_SPEEDS_MS[-2])
        i0 = float(_PADEY_INTERP([[v_prev, lt]])[0])
        i1 = float(_PADEY_INTERP([[v_hi, lt]])[0])
        beta = math.log(i1 / i0) / math.log(v_hi / v_prev)
        return float(i1 * (v_in / v_hi) ** beta)
    return float(_PADEY_INTERP([[v_in, lt]])[0])


def wind_emissions_intensity_for_site(
    monthly_weibull: Mapping[str, tuple[float, float]],
    *,
    h_ref: float = DEFAULT_H0_M,
    hub_height_m: float | None = None,
    lifetime: float = 30.0,
    monthly_calm_frac: Mapping[str, float] | None = None,
    loss_fraction: float = 0.0,
    use_hellmann: bool = False,
) -> tuple[float, float]:
    """Return (intensity_g_per_kwh, v_mean_ref_ms) using Padey's 50 m speed reference.

    If `hub_height_m` is passed, it is accepted for API clarity while Padey Table 2 is
    evaluated at its published 50 m reference height extrapolated from site `h_ref`.
    Embodied turbine emissions remain invariant under ``loss_fraction`` by scaling
    intensity inversely with net delivered yield ``(1 - loss_fraction)``.
    """
    _ = hub_height_m
    v_mean_50m = annual_mean_wind_speed(
        monthly_weibull,
        h_new=50.0,
        h_ref=h_ref,
        monthly_calm_frac=monthly_calm_frac,
        use_hellmann=use_hellmann,
    )
    ei_gross = intensity_g_per_kwh(v_mean_50m, lifetime=lifetime)
    ei_net = ei_gross / max(1.0 - float(loss_fraction), 1e-6)
    return float(ei_net), float(v_mean_50m)
