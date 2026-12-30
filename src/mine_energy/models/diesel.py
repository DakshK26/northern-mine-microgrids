"""Diesel baseline generator economics (Lazard v11.0 + overhauls) and ECCC CFR lifecycle emissions.

- Economics: BLS CPI-U 2017->2024 escalation (`313.689 / 245.120`) and the Lazard LCOE v11.0
  major overhaul/replacement rule (`65%` of initial CAPEX every `25,000` operating hours).
- Emissions: fuel well-to-wheel intensity from Environment and Climate Change Canada (ECCC)
  Clean Fuel Regulations (`SOR/2022-140`, `93 g CO2e/MJ * 38.65 MJ/L = 3,594.45 g CO2e/L`), and
  Alsema (2000) Table 5-1 for genset hardware manufacturing (`~0.50 g CO2e/kWh`).
- Fuel use: `DIESEL_CONV = 10.6 kWh/L` and `ENGINE_EFF = 0.39` (Diavik 206.70 GWh historical
  reference; Victor Mine Table A2-1 gives 119.73 GWh/yr of hourly electrical demand).
"""

from __future__ import annotations

from numba import njit

from mine_energy.economics import DEFAULT_DISCOUNT_RATE, DEFAULT_LIFETIME_YEARS, calculate_lcoe

# ---------------------------------------------------------------------------
# Economics Constants (escalated from 2017 USD -> 2024 USD via BLS CPI-U)
# Source: Lazard LCOE v11.0 (Nov 2017), Distributed Diesel Reciprocating Engine:
#   https://efis.psc.mo.gov/Document/Display/13643
# ---------------------------------------------------------------------------

CPI_2017_2024: float = 313.689 / 245.120  # BLS CPI-U 2017 (245.120) -> 2024 (313.689) = 1.279736

# Generator CAPEX: $650/kW midpoint (range $500-$800/kW; conservatively omits N+1 redundancy)
CAPEX_KW: float = 650.0 * CPI_2017_2024  # ~$831.83/kW (2024 USD)

# O&M: $10/kW-yr fixed + $10/MWh ($0.01/kWh) variable, escalated via CPI_2017_2024
FIXED_C: float = 10.0 * CPI_2017_2024  # ~$12.80 / (kW-yr)
VARIABLE_COST: float = 0.01 * CPI_2017_2024  # ~$0.01280 / kWh

# Major overhaul / engine replacement schedule (Lazard LCOE v11.0 verbatim footnote):
#   65% of initial capital cost every 25,000 operating hours (~2.85 yr at continuous prime power).
OVERHAUL_INTERVAL_HOURS: float = 25_000.0
OVERHAUL_CAPEX_FRACTION: float = 0.65

# Delivered remote-mine diesel price: 1.31 CAD/L (2019) -> 1.55 CAD/L (2024) -> 1.13 USD/L.
# Source: Diavik Diamond Mine Sustainable Development Report (2019):
#   https://www.miningnorth.com/_rsc/site-content/library/publications/2019_Diavik_Sustainable_Development_Report_Final.pdf
DIESEL_PRICE: float = 1.13  # USD / L

# Diesel energy content: 10.6 kWh/L (consistent with Diavik 206.70 GWh ref & Victor 119.73 GWh hourly load)
# Source: https://www.dpi.nsw.gov.au/__data/assets/pdf_file/0011/665660/comparing-running-costs-of-diesel-lpg-and-electrical-pumpsets.pdf
DIESEL_CONV: float = 10.6  # kWh / L

# Average diesel genset electrical efficiency in mining applications: 39%
# Source: Lambert & Hassani (2023), Applied Energy 340, 121036:
#   https://www.sciencedirect.com/science/article/pii/S0306261923004002
ENGINE_EFF: float = 0.39

# ---------------------------------------------------------------------------
# Lifecycle Emissions Constants
# - Fuel Well-to-Wheel (WTW): ECCC Clean Fuel Regulations (SOR/2022-140, Sec. 5(3) & Schedule 2)
#   Baseline diesel CI = 93.0 g CO2e/MJ (HHV); diesel energy density = 38.65 MJ/L (HHV)
#   -> 3,594.45 g CO2e/L WTW (~2.681 kg CO2/L NIR combustion + ~0.91 kg/L Canadian upstream WTT)
# - Hardware Manufacturing (5 kW reference genset): Alsema (2000), Report NWS-E-2000-15, Table 5-1:
#   https://www.researchgate.net/publication/266339822_Environmental_Life_Cycle_Assessment_of_Solar_Home_Systems/stats
# ---------------------------------------------------------------------------

ECCC_CFR_DIESEL_CI_G_PER_MJ: float = 93.0
ECCC_CFR_DIESEL_HHV_MJ_PER_L: float = 38.65
ECCC_CFR_DIESEL_WTW_G_PER_L: float = ECCC_CFR_DIESEL_CI_G_PER_MJ * ECCC_CFR_DIESEL_HHV_MJ_PER_L

ALSEMA_ANNUAL_MWH: float = 12.775  # Annual MWh output of reference genset
ALSEMA_LIFETIME_YEARS: float = 10.0
BASE_GENSET_KW: float = 5.0
MFG_BASE_KG_PER_MWH: float = 4.4  # Genset hardware manufacturing
DOWNSTREAM_EMM: float = 0.0  # Downstream/EOL assumed negligible (no source located)
ALSEMA_LIFETIME_MWH: float = ALSEMA_ANNUAL_MWH * ALSEMA_LIFETIME_YEARS
MFG_TOTAL_KG: float = MFG_BASE_KG_PER_MWH * ALSEMA_LIFETIME_MWH  # Total hardware kg CO2e


# ---------------------------------------------------------------------------
# Diesel Overhaul PV Multiplier & Baseline Generator Model
# ---------------------------------------------------------------------------


@njit
def diesel_pv_capex_multiplier(
    annual_eq_hours: float,
    lifetime: int = DEFAULT_LIFETIME_YEARS,
    discount_rate: float = DEFAULT_DISCOUNT_RATE,
    overhaul_interval_hours: float = OVERHAUL_INTERVAL_HOURS,
    overhaul_fraction: float = OVERHAUL_CAPEX_FRACTION,
) -> float:
    """Present-value CAPEX multiplier (1 + discounted major overhauls every 25,000 op. hours)."""
    mult = 1.0
    if annual_eq_hours <= 0.0 or lifetime <= 0 or overhaul_interval_hours <= 0.0:
        return mult
    interval_yr = overhaul_interval_hours / annual_eq_hours
    k = 1
    while True:
        t_k = k * interval_yr
        if t_k >= float(lifetime):
            break
        mult += overhaul_fraction / ((1.0 + discount_rate) ** t_k)
        k += 1
    return mult


class DieselGenerator:
    """Simplified diesel generator baseline for an off-grid mine."""

    def __init__(
        self,
        energy_needed: float,
        diesel_conv: float = DIESEL_CONV,
        generator_eff: float = ENGINE_EFF,
        diesel_price: float = DIESEL_PRICE,
        peak_demand_kw: float | None = None,
    ) -> None:
        self.energy_needed = float(energy_needed)
        self.diesel_conv = float(diesel_conv)
        self.generator_eff = float(generator_eff)
        self.diesel_price = float(diesel_price)
        self.HOURS_RAN = 8760.0
        if peak_demand_kw is not None:
            self.nameplate_cap = float(peak_demand_kw)
            self.eq_hrs = self.energy_needed / self.nameplate_cap if self.nameplate_cap > 0.0 else 0.0
        else:
            self.nameplate_cap = self.energy_needed / self.HOURS_RAN  # kW
            self.eq_hrs = self.HOURS_RAN

    def calc_diesel_needed(self) -> float:
        """Annual diesel fuel required in litres."""
        return self.energy_needed / (self.diesel_conv * self.generator_eff)

    def calc_diesel_cost(self, diesel_used: float, diesel_price: float | None = None) -> float:
        price = self.diesel_price if diesel_price is None else float(diesel_price)
        return float(diesel_used) * price

    def capex(
        self,
        capex_per_kw: float = CAPEX_KW,
        *,
        discount_rate: float = DEFAULT_DISCOUNT_RATE,
        lifetime: int = DEFAULT_LIFETIME_YEARS,
        include_overhauls: bool = True,
        capex_multiplier: float = 1.0,
    ) -> float:
        """PV capital cost including discounted 25,000-hr Lazard v11.0 overhauls."""
        mult = (
            diesel_pv_capex_multiplier(
                self.eq_hrs,
                lifetime,
                discount_rate,
                OVERHAUL_INTERVAL_HOURS,
                OVERHAUL_CAPEX_FRACTION,
            )
            if include_overhauls
            else 1.0
        )
        return float(capex_per_kw) * float(capex_multiplier) * self.nameplate_cap * mult

    def yearly(
        self,
        fuel_used: float | None = None,
        fixed_cost_per_kw: float = FIXED_C,
        variable_cost_per_kwh: float = VARIABLE_COST,
    ) -> float:
        litres = self.calc_diesel_needed() if fuel_used is None else float(fuel_used)
        return (
            float(fixed_cost_per_kw) * self.nameplate_cap
            + float(variable_cost_per_kwh) * self.energy_needed
            + self.calc_diesel_cost(litres)
        )

    def lcoe(
        self,
        discount_rate: float = DEFAULT_DISCOUNT_RATE,
        lifetime: int = DEFAULT_LIFETIME_YEARS,
        capex_multiplier: float = 1.0,
    ) -> float:
        return calculate_lcoe(
            self.capex(
                discount_rate=discount_rate,
                lifetime=lifetime,
                capex_multiplier=capex_multiplier,
            ),
            self.yearly(),
            self.energy_needed,
            discount_rate=discount_rate,
            lifetime=lifetime,
        )

    def emissions_intensity_g_per_kwh(self, lifetime: int = DEFAULT_LIFETIME_YEARS) -> float:
        lifetime_mwh = (self.energy_needed / 1e3) * float(lifetime)
        return adjusted_diesel_intensity_g_per_kwh(
            eta_new=self.generator_eff,
            lifetime_mwh=lifetime_mwh,
            nameplate_kw=self.nameplate_cap,
            diesel_conv=self.diesel_conv,
        )


def adjusted_diesel_intensity_g_per_kwh(
    eta_new: float,
    lifetime_mwh: float,
    nameplate_kw: float,
    baseline_kw: float = BASE_GENSET_KW,
    diesel_conv: float = DIESEL_CONV,
) -> float:
    """ECCC Clean Fuel Regulations WTW intensity + Alsema (2000) hardware manufacturing (g CO2e/kWh)."""
    size_ratio = nameplate_kw / baseline_kw
    wtw = ECCC_CFR_DIESEL_WTW_G_PER_L / (float(diesel_conv) * float(eta_new))
    mfg = (MFG_TOTAL_KG * size_ratio) / float(lifetime_mwh)
    return float(wtw + mfg + DOWNSTREAM_EMM)
