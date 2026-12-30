"""LFP Lithium-ion smoothing battery model, empirical cost fits, and manufacturing LCA.

- Power ratings are held in kW and converted to MW for the regressions fitted on Power Rating (MW).
- Battery replacements are discounted to present value, `(1 + r)^(-t_replace)`.
- Fitted cost coefficients are read from `data/lithium_{installed,om}_model.json`.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import curve_fit

from mine_energy.config import SHARED_DATA_DIR
from mine_energy.economics import DEFAULT_DISCOUNT_RATE, DEFAULT_LIFETIME_YEARS

# ---------------------------------------------------------------------------
# Operating & Cost Regression Constants
# Sources:
#   - PNNL Energy Storage Grand Challenge (2023 LFP cost & performance):
#     https://www.pnnl.gov/projects/esgc-cost-performance/lithium-ion-battery
#   - Daily cycling assumption (1 cycle/day typical for 4-8 h batteries):
#     https://www.eia.gov/todayinenergy/detail.php?id=51798
#   - Solar-coupled smoothing context:
#     https://docs.nrel.gov/docs/fy22osti/78042.pdf
# ---------------------------------------------------------------------------

SMOOTHING: float = 6.0  # hours of intraday smoothing buffer
DAILY_CYCLES: float = 1.0  # full equivalent cycles/day (EIA 4-8 h battery benchmark)
FIT_MIN_POWER_MW: float = 1.0  # PNNL LFP_Costs_2023.csv calibration lower power bound (MW)
FIT_MAX_POWER_MW: float = 1000.0  # PNNL LFP_Costs_2023.csv calibration upper power bound (MW)
FIT_MIN_DURATION_H: float = 2.0  # PNNL LFP_Costs_2023.csv calibration lower duration bound (hr)
FIT_MAX_DURATION_H: float = 100.0  # PNNL LFP_Costs_2023.csv calibration upper duration bound (hr)

# Stage 2 search range for a freely sized battery: power (MW) and nameplate duration (h). Zero power
# means no battery. Power can exceed the 16 MW peak load because charging absorbs surplus wind.
FREE_POWER_MW: tuple[float, float] = (0.0, 40.0)
FREE_DURATION_H: tuple[float, float] = (FIT_MIN_DURATION_H, 24.0)
POWER_STEP_MW: float = 0.1

# BLS CPI-U annual average escalation from 2023 (304.702) -> 2024 (313.689) USD
# Source: https://www.bls.gov/cpi/tables/supplemental-files/historical-cpi-u-202412.pdf
CPI_2023_2024: float = 313.689 / 304.702

# LFP cradle-to-gate manufacturing emissions (kg CO2e / kWh pack):
#   - Cell-level LFP global median = 62.0 kg CO2e/kWh (5th-95th: 54-69 kg CO2e/kWh):
#     Peiseler et al. (2024), Nature Communications: https://doi.org/10.1038/s41467-024-54634-y
#   - Rest-of-pack overhead (enclosure, BMS, thermal management, cabling) = 21-44 kg CO2e/kWh
#     (taking 28.0 kg CO2e/kWh midpoint/conservative):
#     Glans, Rowe, ..., Kallitsis (2026), RCR: https://doi.org/10.1016/j.resconrec.2026.109203
#     (companion to Kallitsis et al. 2024, JCP: https://doi.org/10.1016/j.jclepro.2024.141725)
LFP_CELL_LCA_KG_PER_KWH: float = 62.0
LFP_PACK_OVERHEAD_KG_PER_KWH: float = 28.0
LFP_PACK_LCA_KG_PER_KWH: float = LFP_CELL_LCA_KG_PER_KWH + LFP_PACK_OVERHEAD_KG_PER_KWH  # 90.0 kg CO2e/kWh pack

# Default fallback parameters (exact match to data/lithium_{installed,om}_model.json)
_DEFAULT_INSTALLED_PARAMS: tuple[float, ...] = (
    190.07843442191466,
    0.0010113289531076478,
    195.0614764525273,
    7.6347470171288805,
    -0.0007729537901721334,
    1639.0285631029394,
)
_DEFAULT_OM_PARAMS: tuple[float, ...] = (
    1.2029530043094399,
    0.9380867773434348,
    0.022048823679279954,
)


def load_installed_cost_params(json_path: Path | None = None) -> tuple[float, ...]:
    path = json_path or (SHARED_DATA_DIR / "lithium_installed_model.json")
    if not path.is_file():
        return _DEFAULT_INSTALLED_PARAMS
    raw = json.loads(path.read_text(encoding="utf-8"))
    data = raw.get("installed_cost_model", raw)
    return (
        float(data["A"]),
        float(data["B"]),
        float(data["C_inf"]),
        float(data["F"]),
        float(data["H"]),
        float(data["E"]),
    )


def load_om_cost_params(json_path: Path | None = None) -> tuple[float, ...]:
    path = json_path or (SHARED_DATA_DIR / "lithium_om_model.json")
    if not path.is_file():
        return _DEFAULT_OM_PARAMS
    raw = json.loads(path.read_text(encoding="utf-8"))
    data = raw.get("O&M_cost_model", raw)
    return (float(data["C"]), float(data["D"]), float(data["E"]))


def installed_cost_formula_mw(
    duration_h: float | np.ndarray,
    power_mw: float | np.ndarray,
    params: tuple[float, ...],
) -> float | np.ndarray:
    """PNNL 2023 LFP installed cost regression (USD/kWh) with power in MW.

    Inputs are clamped strictly inside the regression evaluation to the PNNL
    LFP_Costs_2023.csv calibration domain ([1.0, 1000.0] MW, [2.0, 100.0] hr).
    """
    a, b, c_inf, f_val, h_val, e_val = params
    p_safe = np.clip(power_mw, FIT_MIN_POWER_MW, FIT_MAX_POWER_MW)
    d_safe = np.clip(duration_h, FIT_MIN_DURATION_H, FIT_MAX_DURATION_H)
    return a / (d_safe + b) + c_inf + e_val / (np.log(p_safe) + f_val) + h_val * (d_safe**2)


def om_cost_formula_mw(
    duration_h: float | np.ndarray,
    power_mw: float | np.ndarray,
    params: tuple[float, ...],
) -> float | np.ndarray:
    """PNNL 2023 LFP fixed O&M regression (USD/kW-yr) with power in MW.

    Inputs are clamped strictly inside the regression evaluation to the PNNL
    LFP_Costs_2023.csv calibration domain ([1.0, 1000.0] MW, [2.0, 100.0] hr).
    """
    c_val, d_val, e_val = params
    p_safe = np.clip(power_mw, FIT_MIN_POWER_MW, FIT_MAX_POWER_MW)
    d_safe = np.clip(duration_h, FIT_MIN_DURATION_H, FIT_MAX_DURATION_H)
    return c_val * (d_safe**d_val) * (p_safe ** (-e_val))


# ---------------------------------------------------------------------------
# LFP Battery Performance & Cost Model (PNNL ESGC Specs)
# Sources:
#   - RTE, DoD, calendar life, cycle life, decommissioning: PNNL ESGC
#     https://www.pnnl.gov/projects/esgc-cost-performance/lithium-ion-battery
#   - One-way charge/discharge efficiency = sqrt(RTE):
#     Eq. 13 in https://www.mdpi.com/2313-0105/9/9/459
#     Eq. 8  in https://www.sciencedirect.com/science/article/pii/S2352152X23006291
# ---------------------------------------------------------------------------


class BatteryModel:
    """LFP smoothing battery model (PNNL Energy Storage Grand Challenge specs)."""

    rte: float = 0.83
    primary_dod: float = 0.80
    secondary_dod: float = 0.60
    charge_discharge_efficiency: float = math.sqrt(rte)  # sqrt(RTE) per MDPI 2023 / J. Energy Storage 2023
    calendar_life_years: float = 16.0
    cycle_life_primary_dod: int = 2400
    cycle_life_secondary_dod: int = 8000

    def __init__(
        self,
        duration: float,
        rating: float,
        *,
        installed_params: tuple[float, ...] | None = None,
        om_params: tuple[float, ...] | None = None,
    ) -> None:
        self.rating: float = float(rating)  # kW
        self.duration: float = float(duration)  # hr
        self.energy_per_battery: float = self.rating * self.duration  # kWh

        self.rte = BatteryModel.rte
        self.calendar_life_years = BatteryModel.calendar_life_years
        self.calendar_EOL_frac = 0.80
        self.decom_rate = 2.65  # USD/kWh (excluded from CAPEX, matching other technologies)

        self.installed_model = load_installed_cost_params() if installed_params is None else installed_params
        self.om_model = load_om_cost_params() if om_params is None else om_params

        self.primary_dod = BatteryModel.primary_dod
        self.cycle_life_primary_dod = BatteryModel.cycle_life_primary_dod
        self.secondary_dod = BatteryModel.secondary_dod
        self.cycle_life_secondary_dod = BatteryModel.cycle_life_secondary_dod
        self.cycles_done = 0

    @property
    def rating_mw(self) -> float:
        return self.rating / 1000.0

    def installed_cost_per_kwh(self) -> float:
        """Installed cost (2024 USD/kWh), converting self.rating (kW) -> MW & escalating 2023->2024."""
        return float(installed_cost_formula_mw(self.duration, self.rating_mw, self.installed_model) * CPI_2023_2024)

    def om_cost_per_kw_year(self) -> float:
        """Fixed O&M cost (2024 USD/kW-yr), converting self.rating (kW) -> MW & escalating 2023->2024."""
        return float(om_cost_formula_mw(self.duration, self.rating_mw, self.om_model) * CPI_2023_2024)

    def capex(self) -> float:
        """Single-pack upfront capital cost (USD)."""
        if self.rating <= 0.0 or self.duration <= 0.0:
            return 0.0
        return self.installed_cost_per_kwh() * self.energy_per_battery

    def yearly_cost(self) -> float:
        """Annual fixed O&M cost (USD/yr), scaling energy-basis O&M linearly above FIT_MAX_DURATION_H."""
        if self.rating <= 0.0 or self.duration <= 0.0:
            return 0.0
        om_kw = self.om_cost_per_kw_year()
        if self.duration > FIT_MAX_DURATION_H:
            return (om_kw / FIT_MAX_DURATION_H) * self.energy_per_battery
        return om_kw * self.rating

    def service_life_years(self, cycles_per_day: float = DAILY_CYCLES) -> float:
        """Effective pack life (years) bounded by 16-yr calendar life and 60%-DoD cycle life.

        Per PNNL-33283 (https://www.osti.gov/servlets/purl/1975554), 2,400 cycles (80% DoD)
        and 8,000 cycles (60% DoD) are alternative DoD operating regimes, not sequential
        additive lives. At 1 cycle/day under 60% DoD, 8000 / 365 = 21.92 yr > 16 yr calendar life.
        """
        cpy = float(cycles_per_day) * 365.0
        if cpy <= 0.0:
            return float(self.calendar_life_years)
        cycle_years = self.cycle_life_secondary_dod / cpy
        return float(min(self.calendar_life_years, cycle_years))

    def pv_capex_with_replacements(
        self,
        project_lifetime_years: int = DEFAULT_LIFETIME_YEARS,
        discount_rate: float = DEFAULT_DISCOUNT_RATE,
        cycles_per_day: float = DAILY_CYCLES,
    ) -> float:
        """Present-value CAPEX including discounted pack replacements."""
        base_capex = self.capex()
        if base_capex <= 0.0 or project_lifetime_years <= 0:
            return 0.0
        life = self.service_life_years(cycles_per_day=cycles_per_day)
        n_packs = int(math.ceil(project_lifetime_years / life - 1e-12))
        pv_factor = sum((1.0 + discount_rate) ** (-k * life) for k in range(n_packs))
        return float(base_capex * pv_factor)

    def lifecycle_costs_with_replacements(
        self,
        project_lifetime_years: int = DEFAULT_LIFETIME_YEARS,
        cycles_per_day: float = DAILY_CYCLES,
        discount_rate: float = DEFAULT_DISCOUNT_RATE,
    ) -> tuple[float, float, float]:
        """Return (pv_total_capex, annual_om, operating_dod)."""
        pv_capex = self.pv_capex_with_replacements(
            project_lifetime_years=project_lifetime_years,
            discount_rate=discount_rate,
            cycles_per_day=cycles_per_day,
        )
        return pv_capex, self.yearly_cost(), float(self.secondary_dod)


def smoothing_duration_hours(smoothing_h: float = SMOOTHING) -> float:
    """Required rated battery duration (hours) at secondary DoD and discharge efficiency."""
    return float(smoothing_h / (BatteryModel.secondary_dod * BatteryModel.charge_discharge_efficiency))


def effective_dod_schedule(
    project_years: float,
    cycles_per_day: float | None = None,
) -> tuple[int, np.ndarray]:
    """Return (batteries_needed, dod_per_pack_array) across project horizon under 60%-DoD operation."""
    if project_years <= 0:
        return 0, np.array([], dtype=float)

    cpd = DAILY_CYCLES if cycles_per_day is None else float(cycles_per_day)
    cpy = cpd * 365.0
    secondary_years = (BatteryModel.cycle_life_secondary_dod / cpy) if cpy > 0 else float("inf")
    service_years = min(BatteryModel.calendar_life_years, secondary_years)
    batteries_needed = int(math.ceil(project_years / service_years - 1e-12))
    dods = np.full(batteries_needed, BatteryModel.secondary_dod, dtype=float)
    return batteries_needed, dods


# ---------------------------------------------------------------------------
# Lifecycle Pack Manufacturing Emissions (Peiseler et al. 2024 + Glans et al. 2026)
# ---------------------------------------------------------------------------


def pack_mfg_emissions(
    batt: BatteryModel,
    project_years: int = DEFAULT_LIFETIME_YEARS,
    cycles_per_day: float = DAILY_CYCLES,
    epsilon_pack_kg_per_kwh: float = LFP_PACK_LCA_KG_PER_KWH,
) -> tuple[float, float, float]:
    """Return (intensity_g_per_kwh_out, total_tco2e, lifetime_kwh_out)."""
    e_cap = batt.rating * batt.duration
    cpy = float(cycles_per_day) * 365.0
    service_life = batt.service_life_years(cycles_per_day=cycles_per_day)
    batteries_needed = int(math.ceil(project_years / service_life - 1e-12))

    effective_dod = float(batt.secondary_dod)
    lifetime_kwh_out = e_cap * cpy * effective_dod * batt.charge_discharge_efficiency * float(project_years)
    total_kg = float(epsilon_pack_kg_per_kwh) * e_cap * batteries_needed
    total_tco2e = total_kg / 1000.0
    intensity_g_per_kwh = (1000.0 * total_kg / lifetime_kwh_out) if lifetime_kwh_out > 0 else float("inf")
    return float(intensity_g_per_kwh), float(total_tco2e), float(lifetime_kwh_out)


def fit_om_cost_model(csv_path: Path | None = None, out_json: Path | None = None) -> dict[str, float]:
    """Fit 3-parameter fixed O&M curve on PNNL LFP_Costs_2023.csv via NLLS."""
    path = csv_path or (SHARED_DATA_DIR / "LFP_Costs_2023.csv")
    df = pd.read_csv(path)
    dur_col = "Duration (hr)" if "Duration (hr)" in df.columns else "Duration (hours)"
    om_col = "O&M Cost ($/kW-year)" if "O&M Cost ($/kW-year)" in df.columns else "Fixed O&M ($/kW-year)"
    duration = df[dur_col].to_numpy(dtype=float)
    rating_mw = df["Power Rating (MW)"].to_numpy(dtype=float)
    om_actual = df[om_col].to_numpy(dtype=float)

    def _model(x_tuple, c_val, d_val, e_val):
        dur, p_mw = x_tuple
        return c_val * (dur**d_val) * (p_mw ** (-e_val))

    popt, _ = curve_fit(_model, (duration, rating_mw), om_actual, p0=[1.5, 1.0, 0.05])
    pred = _model((duration, rating_mw), *popt)
    rmse = float(np.sqrt(np.mean((om_actual - pred) ** 2)))
    result = {"C": float(popt[0]), "D": float(popt[1]), "E": float(popt[2]), "RMSE": rmse}
    if out_json is not None:
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result
