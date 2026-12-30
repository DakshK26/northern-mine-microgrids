"""Pressurized Water Reactor (PWR) Small Modular Reactor (SMR) model.

- `PWR_EFF = 0.25` (IAEA SMR Catalogue, 2024).
- Monthly generation is day-weighted (days_m / 365). Annual fixed and variable O&M and fuel costs
  reflect capacity and capacity factor.
- Table D-2 (`SMR-20MWe (Mine)`, 2018 CAD) Median CAPEX (`13,565 CAD/kW`), Median Fixed O&M
  (`243 CAD/kW-yr`), and Variable O&M (`3 CAD/MWh`), converted via the 2018 Bank of Canada FX
  (`1.2957 CAD/USD`) and escalated via BLS CPI-U (`2018->2024`).
- Fuel cost is the WNA front-end UO2 5% LEU sum (`$3,950/kgU`, consistent with
  `BURNUP = 35 MWd/kgU` and the 3-yr cycle in Xu 2003).
- Warner & Heath (2012) harmonized LWR median of `12.0 g CO2e/kWh`.
- Discrete modular increment `SMR_MODULE_MW = 5.0 MWe` for system sizing.
- No technology carries a northern construction premium in the main results, so the premium inside
  the Butcher et al. (2018) mine-SMR rate is divided out (`NORTHERN_CONSTRUCTION_FACTOR`).
- Reactors follow load between `MIN_OUTPUT_FRACTION` and full available output, with no fuel saving.
"""

from __future__ import annotations

import numpy as np

from mine_energy.economics import (
    DAYS_ARRAY,
    DEFAULT_DISCOUNT_RATE,
    DEFAULT_LIFETIME_YEARS,
    MONTHS_ORDERED,
    calculate_lcoe,
)

# ---------------------------------------------------------------------------
# Reactor Design Constants
# ---------------------------------------------------------------------------

# Burnup & 3-year refuel cycle based on Xu (2003) burnup curve:
#   https://core.ac.uk/download/pdf/4384578.pdf
REFUEL_CYCLE: float = 3.0  # years (36 months)
BURNUP: float = 35.0  # MWd/kgU

# Thermal efficiency:
#   - 25% for ~25 MWe class PWR SMR (used here):
#     IAEA SMR Catalogue (2024) https://aris.iaea.org/publications/SMR_Catalogue_2024.pdf
#     IAEA PRIS https://pris.iaea.org/PRIS/CountryStatistics/ReactorDetails.aspx
#   - Reference note: ~50 MWe class PWR uses 31.3%
#     (https://www.sciencedirect.com/science/article/pii/S0306454923003407);
#     large PWR uses ~34% (https://www.sciencedirect.com/science/article/pii/B9780128239162000011).
PWR_EFF: float = 0.25

# Discrete modular reactor sizing increment in Stage 2 (0..8 units = 0..40 MWe,
# priced via Butcher et al. 2018 Table D-2 exact two-part CAPEX & Fixed O&M below)
SMR_MODULE_MW: float = 5.0  # MWe per module

# North American nuclear capacity factor average (~90%):
#   https://world-nuclear.org/our-association/publications/world-nuclear-performance-report/global-nuclear-industry-performance
OPERATIONAL_FRACTION: float = 0.90

# Lowest output while following load, as a fraction of available output. The European Utilities
# Requirements ask for daily load cycling between 50% and 100% of rated power at 3-5% of rated power per
# minute, so an hourly model needs no further ramp limit (NEA, 2011, Technical and Economic Aspects of
# Load Following with Nuclear Power Plants, reporting the EUR):
#   https://www.oecd-nea.org/upload/docs/application/pdf/2021-12/technical_and_economic_aspects_of_load_following_with_nuclear_power_plants.pdf
# The same report states that plants save no fuel cost at reduced output. Annual cost and emissions
# therefore stay at their full-output values.
MIN_OUTPUT_FRACTION: float = 0.50

# ---------------------------------------------------------------------------
# Cost Constants (converted from 2018 CAD -> 2018 USD -> 2024 USD via BLS CPI-U)
# Source (CAPEX, Fixed O&M, Variable O&M):
#   Canadian SMR Roadmap (2018), Economics & Finance WG (Butcher et al., 2018),
#   Appendix D, Table D-2 (`SMR - 20 MWe (Mine)`, pp. 74-78):
#   https://smrroadmap.ca/wp-content/uploads/2018/12/Economics-Finance-WG.pdf
#   Notes on Table D-1/D-2/D-3 scope:
#     - Two-part CAPEX separates C$75M fixed CNSC development/EA costs (Table D-1 p. 74)
#       from the C$9,815/kW overnight capital rate (including 2.4x Northern on-site
#       multiplier; divided out below), matching Table D-2 Medians verbatim across all three mine classes:
#       3 MWe -> C$34,815/kW, 10 MWe -> C$17,315/kW, 20 MWe -> C$13,565/kW.
#     - Two-part Fixed O&M is fitted via OLS on `fom_per_kw = C_fom_fixed / kW + c_fom_var`
#       to Table D-2 / B-5 3 / 10 / 20 MWe Medians (998 / 357 / 243 CAD/kW-yr).
#     - Table D-2/C-3 excludes Interest During Construction (IDC; Table C-3 p. 73),
#       decommissioning (modeled separately at C$1.75M/MWe in Table D-3 p. 77),
#       and NWMO spent-fuel disposal fees.
# Source (5% LEU UO2 Fuel Cost):
#   World Nuclear Association (WNA), Economics of Nuclear Power, front-end 1 kg UO2
#   fuel build-up (~4.5-5% LEU, consistent with BURNUP=35 MWd/kgU & 3-yr cycle):
#   8.9 kg U3O8 * $200 ($1,780) + 7.5 kgU * $55 ($410) + 7.3 SWU * $200 ($1,460)
#   + $300 fabrication = $3,950/kgU (~$18.81/MWh at PWR_EFF=0.25):
#   https://world-nuclear.org/information-library/economic-aspects/economics-of-nuclear-power
# Reference LWR fuel benchmark (unused directly): $9.33/MWh (2020 USD), OECD-NEA:
#   https://www.oecd-nea.org/upload/docs/application/pdf/2020-12/egc-2020_2020-12-09_18-26-46_781.pdf
# ---------------------------------------------------------------------------

CAD_PER_USD_2018: float = 1.2957  # Bank of Canada 2018 annual avg (Table D-3 p. 78 20-yr avg: 1.255)
CPI_2018_2024: float = 313.689 / 251.107  # BLS CPI-U 2018 -> 2024

# Butcher et al. (2018) Table D-1 / D-2 exact two-part CAPEX (2018 CAD -> 2024 USD)
C_DEV_FIXED_2018_CAD: float = 75_000_000.0  # C$75M CNSC development/EA costs (Table D-1 p. 74 / D-2)
CAPEX_OVERNIGHT_2018_CAD_PER_KW: float = 9_815.0  # Overnight rate (3/10/20 MWe -> 34,815/17,315/13,565 CAD/kW)
C_DEV_FIXED_USD: float = (C_DEV_FIXED_2018_CAD / CAD_PER_USD_2018) * CPI_2018_2024  # ~$72,309,819 (2024 USD)
CAPEX_OVERNIGHT_PUBLISHED_PER_KW: float = (CAPEX_OVERNIGHT_2018_CAD_PER_KW / CAD_PER_USD_2018) * CPI_2018_2024  # ~$9,462.94/kW
# Butcher et al. (2018) Table B-2 multiplies on-site construction, 55% of construction cost, by 2.0-2.7
# for remote sites (2.4 in the mine case). Wind, PV, geothermal and battery costs carry no such factor.
NORTHERN_CONSTRUCTION_FACTOR: float = 0.45 + 0.55 * 2.4  # 1.77
CAPEX_OVERNIGHT_PER_KW: float = CAPEX_OVERNIGHT_PUBLISHED_PER_KW / NORTHERN_CONSTRUCTION_FACTOR  # ~$5,346.30/kW

# Butcher et al. (2018) Table D-2 / B-5 two-part Fixed O&M OLS fit to 3 / 10 / 20 MWe (998 / 357 / 243 CAD/kW-yr)
FOM_FIXED_2018_CAD_PER_YR: float = 2_690_404.858299595  # ~$2.690M 2018 CAD/yr fixed component
FOM_VAR_2018_CAD_PER_KW_YR: float = 99.21255060728745  # ~$99.21 2018 CAD/kW-yr variable capacity component
FOM_FIXED_USD_PER_YR: float = (FOM_FIXED_2018_CAD_PER_YR / CAD_PER_USD_2018) * CPI_2018_2024  # ~$2,593,903/yr
FOM_VAR_USD_PER_KW_YR: float = (FOM_VAR_2018_CAD_PER_KW_YR / CAD_PER_USD_2018) * CPI_2018_2024  # ~$95.65/kW-yr

# 20 MWe Table D-2 reference unit values (kept for reference/reporting)
CAPEX_2018_CAD_PER_KW: float = 13_565.0  # Table D-2 p. 75 20 MWe Median (2018 CAD/kW)
FIXED_OM_2018_CAD_PER_KW_YR: float = 243.0  # Table D-2 p. 75 20 MWe Median (2018 CAD/kW-yr)
VAR_OM_2018_CAD_PER_MWH: float = 3.0  # Table D-2 p. 75 Variable O&M (2018 CAD/MWh)

CAPITAL_COST_PER_KW: float = (CAPEX_2018_CAD_PER_KW / CAD_PER_USD_2018) * CPI_2018_2024  # ~$13,078.48/kW at 20 MWe
O_AND_M_COST_PER_KW_YEAR: float = (FIXED_OM_2018_CAD_PER_KW_YR / CAD_PER_USD_2018) * CPI_2018_2024  # ~$234.29/kW-yr at 20 MWe
VAR_OM_COST_PER_KWH: float = (VAR_OM_2018_CAD_PER_MWH / 1000.0 / CAD_PER_USD_2018) * CPI_2018_2024  # ~$0.002892/kWh
FUEL_COST_PER_KG: float = 3950.0  # USD/kgU (~4.5-5% LEU UO2, WNA front-end table)

# ---------------------------------------------------------------------------
# Lifecycle GHG Emissions Constants (Harmonized LWR Meta-Analysis)
# Source: Warner & Heath (2012), Journal of Industrial Ecology, 16(s1), S73-S92:
#   https://onlinelibrary.wiley.com/doi/10.1111/j.1530-9290.2012.00472.x
#   Harmonized LWR median = 12 g CO2e/kWh (IQR = 17, range = 3.7-110);
#   baseline: L0 = 40 yr, CF0 = 0.92, eta0 = 0.33; splits = 78% / 14% / 8%.
# ---------------------------------------------------------------------------

MEDIAN_CO2E_KWH: float = 12.0  # Harmonized median LWR intensity (g CO2e/kWh)
OPERATIONAL_LIFETIME: float = 40.0  # Reference LWR lifetime (yr)
CAP_FACTOR_BASE: float = 0.92
THERMAL_EFF_BASE: float = 0.33
OPERATIONAL_CONTR: float = 0.78  # 78% from operations / fuel cycle
UPSTREAM_CONTR: float = 0.14  # 14% from upstream construction / manufacturing
DOWNSTREAM_CONTR: float = 0.08  # 8% from decommissioning / end-of-life


# ---------------------------------------------------------------------------
# Power & Fuel Mass Sizing
# Burnup-to-power relation: https://onlinelibrary.wiley.com/doi/10.1155/2012/293467
# ---------------------------------------------------------------------------


def power_calculation(u_mass_kg: float, eta: float = PWR_EFF) -> float:
    """Average electrical power output (W) from uranium fuel batch mass (kgU) at CF = 1.0."""
    mass_kg = float(u_mass_kg)
    eff = float(eta)
    if mass_kg < 0.0:
        raise ValueError(f"u_mass_kg must be non-negative, got {u_mass_kg}")
    if eff <= 0.0:
        raise ValueError(f"eta must be positive, got {eta}")
    energy_mwd = BURNUP * mass_kg * eff
    power_mw = energy_mwd / (365.0 * REFUEL_CYCLE)
    return power_mw * 1e6


def fuel_batch_u_for_target_power(target_mwe: float, eta: float = PWR_EFF) -> float:
    """Uranium core inventory batch mass (kgU per 3-year refuel cycle) for target MWe rating.

    Convention: Sizes the full-rating core inventory at CF = 1.0 (continuous rated output
    over the 3-year `REFUEL_CYCLE`). Annual fuel burn in `calculate_yearly_costs` is
    scaled by `operational_fraction` (`CF = 0.90` default), matching `calculate_annual_energy`.
    """
    mwe = float(target_mwe)
    eff = float(eta)
    if mwe < 0.0:
        raise ValueError(f"target_mwe must be non-negative, got {target_mwe}")
    if eff <= 0.0:
        raise ValueError(f"eta must be positive, got {eta}")
    return (mwe * 365.0 * REFUEL_CYCLE) / (BURNUP * eff)


def calculate_annual_energy(
    fuel_mass_kg: float,
    eta: float = PWR_EFF,
    operational_fraction: float = OPERATIONAL_FRACTION,
) -> tuple[float, float]:
    """Return (actual_annual_generation_kwh, installed_capacity_kw)."""
    op_frac = float(operational_fraction)
    if op_frac < 0.0 or op_frac > 1.0:
        raise ValueError(f"operational_fraction must be in [0, 1], got {operational_fraction}")
    capacity_kw = power_calculation(fuel_mass_kg, eta=eta) / 1e3
    annual_gen_kwh = capacity_kw * 8760.0 * op_frac
    return annual_gen_kwh, capacity_kw


def monthly_energy_array(annual_gen_kwh: float) -> np.ndarray:
    """Day-weighted monthly generation array (kWh) matching non-leap calendar lengths."""
    return float(annual_gen_kwh) * (DAYS_ARRAY / 365.0)


def monthly_energy_dict(annual_gen_kwh: float) -> dict[str, float]:
    """Day-weighted monthly generation dict {Month: kWh}."""
    arr = monthly_energy_array(annual_gen_kwh)
    return {m: float(v) for m, v in zip(MONTHS_ORDERED, arr)}


def calculate_capex(
    capacity_kw: float,
    capex_per_kw: float = CAPEX_OVERNIGHT_PER_KW,
    fixed_dev_cost: float = C_DEV_FIXED_USD,
    capex_mult: float = 1.0,
) -> float:
    """Upfront two-part capital cost (2024 USD) from Butcher et al. (2018), without the northern factor.

    `capex_per_kw=CAPEX_OVERNIGHT_PUBLISHED_PER_KW` gives the published Table D-2 values.
    Returns 0.0 when `capacity_kw <= 0.0`, otherwise
    `(fixed_dev_cost + capex_per_kw * capacity_kw) * capex_mult`.
    """
    cap_kw = float(capacity_kw)
    mult = float(capex_mult)
    if cap_kw < 0.0:
        raise ValueError(f"capacity_kw must be non-negative, got {capacity_kw}")
    if mult < 0.0:
        raise ValueError(f"capex_mult must be non-negative, got {capex_mult}")
    if cap_kw <= 0.0:
        return 0.0
    return (float(fixed_dev_cost) + float(capex_per_kw) * cap_kw) * mult


def calculate_yearly_costs(
    capacity_kw: float,
    fuel_batch_kg: float,
    operational_fraction: float = OPERATIONAL_FRACTION,
    om_per_kw_yr: float = FOM_VAR_USD_PER_KW_YR,
    fuel_cost_per_kg: float = FUEL_COST_PER_KG,
    var_om_per_kwh: float = VAR_OM_COST_PER_KWH,
    fom_fixed_usd_per_yr: float = FOM_FIXED_USD_PER_YR,
) -> float:
    """Annual two-part fixed O&M + variable O&M + CF-adjusted fuel cost (2024 USD/yr).

    Returns 0.0 when `capacity_kw <= 0.0`. Because `fuel_batch_u_for_target_power` returns
    the full-rating (CF = 1.0) core inventory, annual fuel consumption is scaled here by
    `operational_fraction` (`(fuel_batch_kg / REFUEL_CYCLE) * operational_fraction`).
    """
    cap_kw = float(capacity_kw)
    batch_kg = float(fuel_batch_kg)
    op_frac = float(operational_fraction)
    if cap_kw < 0.0:
        raise ValueError(f"capacity_kw must be non-negative, got {capacity_kw}")
    if batch_kg < 0.0:
        raise ValueError(f"fuel_batch_kg must be non-negative, got {fuel_batch_kg}")
    if op_frac < 0.0 or op_frac > 1.0:
        raise ValueError(f"operational_fraction must be in [0, 1], got {operational_fraction}")
    if cap_kw <= 0.0:
        return 0.0
    fixed_om = float(fom_fixed_usd_per_yr) + float(om_per_kw_yr) * cap_kw
    annual_gen_kwh = cap_kw * 8760.0 * op_frac
    variable_om = float(var_om_per_kwh) * annual_gen_kwh
    annual_fuel = float(fuel_cost_per_kg) * (batch_kg / REFUEL_CYCLE) * op_frac
    return fixed_om + variable_om + annual_fuel


def scale_fuel_cycle_gpkwh(
    gpkwh_base: float,
    eta: float = PWR_EFF,
    base_eta: float = THERMAL_EFF_BASE,
) -> float:
    eff = float(eta)
    if eff <= 0.0:
        raise ValueError(f"eta must be positive, got {eta}")
    return float(gpkwh_base) * (float(base_eta) / eff)


def scale_amortized_gpkwh(
    base_gpkwh: float,
    lifetime_years: float = DEFAULT_LIFETIME_YEARS,
    base_lifetime_years: float = OPERATIONAL_LIFETIME,
    operational_fraction: float = OPERATIONAL_FRACTION,
) -> float:
    life = float(lifetime_years)
    op_frac = float(operational_fraction)
    if life <= 0.0:
        raise ValueError(f"lifetime_years must be positive, got {lifetime_years}")
    if op_frac <= 0.0 or op_frac > 1.0:
        raise ValueError(f"operational_fraction must be in (0, 1], got {operational_fraction}")
    return float(base_gpkwh) * (float(base_lifetime_years) * CAP_FACTOR_BASE) / (life * op_frac)


def calculate_emissions_intensity(
    lifetime_years: float = DEFAULT_LIFETIME_YEARS,
    eta: float = PWR_EFF,
    operational_fraction: float = OPERATIONAL_FRACTION,
) -> float:
    """Lifecycle GHG emissions intensity (g CO2e/kWh) scaled from Warner & Heath (2012) harmonized median."""
    op_scaled = scale_fuel_cycle_gpkwh(MEDIAN_CO2E_KWH * OPERATIONAL_CONTR, eta=eta)
    up_scaled = scale_amortized_gpkwh(
        MEDIAN_CO2E_KWH * UPSTREAM_CONTR,
        lifetime_years=lifetime_years,
        operational_fraction=operational_fraction,
    )
    down_scaled = scale_amortized_gpkwh(
        MEDIAN_CO2E_KWH * DOWNSTREAM_CONTR,
        lifetime_years=lifetime_years,
        operational_fraction=operational_fraction,
    )
    return float(op_scaled + up_scaled + down_scaled)


def evaluate_smr_reference(
    target_mwe: float = 20.0,
    lifetime_years: int = DEFAULT_LIFETIME_YEARS,
    discount_rate: float = DEFAULT_DISCOUNT_RATE,
    eta: float = PWR_EFF,
) -> dict:
    """Evaluate a mine-scale reference SMR unit (default 20 MWe, Butcher Table D-2) and return a JSON-serializable summary."""
    fuel_mass_kg = fuel_batch_u_for_target_power(target_mwe, eta=eta)
    annual_gen_kwh, capacity_kw = calculate_annual_energy(fuel_mass_kg, eta=eta)
    capex_usd = calculate_capex(capacity_kw)
    annual_om_usd = calculate_yearly_costs(capacity_kw, fuel_mass_kg)
    lcoe_val = calculate_lcoe(
        capex=capex_usd,
        annual_o_and_m=annual_om_usd,
        annual_generation=annual_gen_kwh,
        discount_rate=discount_rate,
        lifetime=lifetime_years,
    )
    intensity = calculate_emissions_intensity(lifetime_years=lifetime_years, eta=eta)
    return {
        "Target Power Rating (MW)": float(target_mwe),
        "Thermal Efficiency": float(eta),
        "Capacity Factor": float(OPERATIONAL_FRACTION),
        "Fuel Mass per Refuel Cycle (kg)": float(fuel_mass_kg),
        "Installed Capacity (kW)": float(capacity_kw),
        "Levelized Cost of Energy (USD/kWh)": float(lcoe_val),
        "Annual Energy (kWh)": float(annual_gen_kwh),
        "Monthly Energy (kWh)": monthly_energy_dict(annual_gen_kwh),
        "Annual Cost (USD/year)": float(annual_om_usd),
        "Initial Capital Cost (USD)": float(capex_usd),
        "Emissions Intensity (g CO2e/kWh)": float(intensity),
    }
