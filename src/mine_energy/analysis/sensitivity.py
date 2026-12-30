"""One-at-a-time sensitivity cases, wind resampling and the first-stage changes that each case needs.

  1. Circular block bootstrap of the hourly wind record, ranked by annual output of the reference turbine
     (also used by the Monte Carlo draws):
     - `build_wind_bootstrap_pool(site, block_hours=168, n_boot=1000, seed=42)`
     - `select_wind_bootstrap_quantile(pool_or_site, q, ...)`
  2. `SENSITIVITY_SCENARIOS`, nine groups with a source for each value:
     - `ablation`           : Enercon E-70 wind & fixed GETEM 150 C hydro/EGS reference designs
     - `discount`           : Real WACC (4.07% .. 12.00%) across both stages
     - `diesel_carbon`      : Delivered diesel price ($0.94..$2.40/L) + federal OBPS/NWT C$80-170/t adders
     - `capex`              : Technology-specific published CAPEX ranges + no SMR (0 MW)
     - `wind`               : Empirical Hellmann 1/7, P05/P95 block bootstrap, Stehly/Lee wake losses, IEA Ice 2-4
     - `solar`              : Marion/Pawluk snow loss (1-12%), Jordan degradation (0.2-1.0%/yr), Stein snow albedo
     - `geothermal`         : KRR +/-interior & +/-full LOOCV RMSE, +/-15 C, GETEM 2016 EGS
     - `constraints_storage`: No diesel cost ceiling, storage rules and limits on annual diesel energy
     - `social`             : Survey precision, alternative polls and combined acceptance cases
  3. `prepare_scenario_stage1` repeats the first-stage steps that a case changes.
"""

from __future__ import annotations

import fcntl
import json
import math
from collections.abc import Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

import numpy as np
import pandas as pd
from scipy.optimize import brentq

from mine_energy.optimization.stage1_geothermal import write_infeasible_geo_placeholder
from mine_energy.config import SiteConfig
from mine_energy.economics import (
    DAYS_IN_MONTH,
    MONTH_ABBR,
    MONTHS_ORDERED,
)
from mine_energy.models import diesel as diesel_mod
from mine_energy.models import dispatch as dispatch_mod
from mine_energy.models import geothermal as geo_mod
from mine_energy.models import nuclear as nuclear_mod
from mine_energy.models import wind as wind_mod
from mine_energy.optimization import stage1 as stage1_mod

# ===========================================================================
# 1. Source-Backed Constants & Scenario Schema
# ===========================================================================

# Bank of Canada 2024 annual average FX rate (1.3698 CAD/USD):
#   https://www.bankofcanada.ca/rates/exchange/annual-average-exchange-rates
CAD_PER_USD_2024: float = 1.3698

# Diesel fuel GHG factors for federal OBPS / NWT carbon-pricing adders:
#   - Scope 1 combustion: 2.681 kg CO2/L (ECCC National Inventory Report stationary diesel CO2 factor)
#   - Well-to-Wheel (WTW): 3.59445 kg CO2e/L (ECCC CFR SOR/2022-140: 93 g CO2e/MJ * 38.65 MJ/L)
DIESEL_BASE_PRICE_USD_PER_L: float = 1.13
DIESEL_SCOPE1_KG_CO2E_PER_L: float = 2.681
DIESEL_WTW_KG_CO2E_PER_L: float = diesel_mod.ECCC_CFR_DIESEL_WTW_G_PER_L / 1000.0

# Diavik Diamond Mine real reference wind turbine: Enercon E-70 (2.3 MW, 71 m rotor -> R=35.5 m, 64 m hub)
#   https://arctic-council.org/about/working-groups/acap/home/projects/arctic-black-carbon-case-studies-platform/diavik-wind-farm-yellow-knife-canada
ENERCON_E70_FIXED_DESIGN: tuple[float, float, float] = (35.5, 2300.0, 64.0)

# GETEM 2016 generic binary hydrothermal & EGS reference plant parameters:
#   - Mines (2016, INL/EXT-16-38751): 150 C resource, Isobutane ORC, 110 kg/s hydro (Table 10) / 40 kg/s EGS
#   - Verbatim GETEM App. A5 p. 62 ("Injection Well Only Stimulated") drilled wells are handled natively
#     by `GeothermalPlantModel(..., egs_mode=True)`: 2/0.90 + 1/(0.90*0.75) = 3.7037 drilled wells
#     (effective multiplier 1.2346x), 500 m piping, $2.5M/0.75 stim, $500K well test, 5% makeup $300/acre-ft,
#     failed wells excluded from 1%/yr O&M (App. A10 p. 102) and included in drilling LCA, SF=1.0, acc_geo=0.56.
GETEM_TARGET_TEMP_C: float = 150.0
GETEM_FIXED_FLUID: str = "Isobutane"
GETEM_HYDRO_FLOW_KG_S: float = 110.0
GETEM_EGS_FLOW_KG_S: float = 40.0
EGS_SOCIAL_WEIGHTS: dict[str, float] = {"geo": 0.56}  # Friser et al. (2025) QC EGS stimulation acceptance

# Exact Butcher et al. (2018) Table D-2 two-part SMR CAPEX multipliers (0.00% error across 3/5/10/15/20 MWe):
#   Median: C$75M fixed + C$9,815/kW | Low: C$45M + C$8,289/kW | High: C$125M + C$10,919/kW
# These published rates contain the northern construction factor, which the main results leave out.
# SMR multipliers apply to the rate without it, so each case keeps its published absolute cost.
# Scenario names keep the ratios to the published median, so they match the saved runs.
SMR_NORTH: float = nuclear_mod.NORTHERN_CONSTRUCTION_FACTOR
SMR_BUTCHER_LOW_MULTIPLIERS: dict[str, float] = {
    "smr_fixed": 45.0 / 75.0,
    "smr": SMR_NORTH * 8289.0 / 9815.0,
}
SMR_BUTCHER_HIGH_MULTIPLIERS: dict[str, float] = {
    "smr_fixed": 125.0 / 75.0,
    "smr": SMR_NORTH * 10919.0 / 9815.0,
}

# All-in overnight cost of a 20 MWe reactor in the main results (USD/kW, development cost included)
SMR_20MW_USD_PER_KW: float = nuclear_mod.calculate_capex(20_000.0) / 20_000.0

# Northern cost factors applied together to every technology. Denholm et al. (2024, NREL/TP-6A40-85879)
# scale capital and O&M costs from the contiguous United States to Alaska (values read from its Fig. 7).
# The SMR keeps the factor of its own source, on construction only. Diesel fuel already has the
# delivered price of a remote northern mine.
#   https://www.nrel.gov/docs/fy24osti/85879.pdf
NORTHERN_COST_SOURCE: str = "Denholm et al. (2024, NREL/TP-6A40-85879) Fig. 7 Alaska factors (capital and O&M); SMR: Butcher et al. (2018) Table B-2"
NORTHERN_OM_MULTIPLIERS: dict[str, float] = {"wind": 1.85, "solar": 1.50, "geo": 1.49, "battery": 1.55}
NORTHERN_CAPEX_MULTIPLIERS: dict[str, float] = NORTHERN_OM_MULTIPLIERS | {"smr": SMR_NORTH, "smr_fixed": 1.0}


def _smr_fuel_multiplier(cad_2018_per_mwh: float) -> float:
    """Ratio of a published levelized fuel cost (2018 CAD/MWh) to the modeled fuel cost."""
    fuel_kg = nuclear_mod.fuel_batch_u_for_target_power(1.0)
    base = nuclear_mod.FUEL_COST_PER_KG * fuel_kg / nuclear_mod.REFUEL_CYCLE / 8760.0  # USD/MWh
    return cad_2018_per_mwh / nuclear_mod.CAD_PER_USD_2018 * nuclear_mod.CPI_2018_2024 / base


# Post-hoc multi-day storage dispatch diagnostic durations (hours; PNNL regression clamped at [2, 100] h)
STORAGE_DIAGNOSTIC_HOURS: tuple[float, ...] = (48.0, 72.0, 120.0, 168.0)


def _carbon_adder_usd_per_l(cad_per_t: float, kg_co2e_per_l: float) -> float:
    """Convert carbon price (CAD/t CO2e) and diesel EF (kg CO2e/L) to USD/L adder."""
    return float((cad_per_t / CAD_PER_USD_2024) * (kg_co2e_per_l / 1000.0))


@dataclass(frozen=True)
class SensitivityScenario:
    """Declarative specification for one OAT or hardware-ablation sensitivity scenario."""

    name: str
    group: str
    label: str
    source: str
    discount_rate: float | None = None
    diesel_price_usd_per_l: float | None = None
    capex_multipliers: dict[str, float] | None = None
    om_multipliers: dict[str, float] | None = None
    smr_min_frac: float = nuclear_mod.MIN_OUTPUT_FRACTION
    free_storage: bool = True
    xu: tuple[float, float, float, float] | None = None
    enforce_diesel_ceiling: bool = True
    max_diesel_backup_frac: float | None = None
    batt_duration_h: float | None = None
    social_weights: dict[str, float] | None = None
    wind_fixed_design: tuple[float, float, float] | None = None
    wind_use_hellmann: bool = False
    wind_use_empirical_hourly: bool = True
    wind_boot_q: float | None = None
    wind_loss_fraction: float = 0.0
    solar_snow_loss_frac: float = 0.0
    solar_annual_deg_rate: float = 0.0
    solar_albedo: float | None = None
    solar_albedo_freezing_only: bool = False
    geo_fixed_target_temp_c: float | None = None
    geo_fixed_fluid: str | None = None
    geo_fixed_flow_kg_s: float | None = None
    geo_temp_shift_c: float = 0.0
    geo_krr_shift_mode: str | None = None
    geo_egs_mode: bool = False
    geo_failed_well_mult: float = 1.0

    @property
    def needs_stage1_wind(self) -> bool:
        return (
            self.discount_rate is not None
            or self.wind_fixed_design is not None
            or self.wind_use_hellmann
            or not self.wind_use_empirical_hourly
            or self.wind_boot_q is not None
            or self.wind_loss_fraction != 0.0
        )

    @property
    def needs_stage1_solar(self) -> bool:
        return (
            self.discount_rate is not None
            or self.solar_snow_loss_frac != 0.0
            or self.solar_annual_deg_rate != 0.0
            or self.solar_albedo is not None
        )

    @property
    def needs_stage1_geo(self) -> bool:
        return (
            self.discount_rate is not None
            or self.geo_fixed_target_temp_c is not None
            or self.geo_temp_shift_c != 0.0
            or self.geo_krr_shift_mode is not None
            or self.geo_egs_mode
            or self.geo_failed_well_mult != 1.0
        )


def _build_scenario_registry() -> dict[str, SensitivityScenario]:
    """Construct the canonical 9-group OAT + ablation scenario registry."""
    scenarios: list[SensitivityScenario] = [
        # -------------------------------------------------------------------
        # 1. Generic Reference Hardware Ablation (`ablation`)
        # -------------------------------------------------------------------
        SensitivityScenario(
            name="ablation_wind_e70",
            group="ablation",
            label="Generic Wind (Enercon E-70 2.3 MW, R=35.5 m, H=64 m) + Optimal Geo",
            source="Diavik Wind Farm Enercon E-70 reference hardware (Arctic Council ACAP)",
            wind_fixed_design=ENERCON_E70_FIXED_DESIGN,
        ),
        SensitivityScenario(
            name="ablation_geo_getem_hydro",
            group="ablation",
            label="Optimal Wind + Fixed GETEM Hydro (150 C, 110 kg/s, Isobutane)",
            source="GETEM 2016 INL/EXT-16-38751 Table 10 & NREL Earthshot hydrothermal reference",
            geo_fixed_target_temp_c=GETEM_TARGET_TEMP_C,
            geo_fixed_fluid=GETEM_FIXED_FLUID,
            geo_fixed_flow_kg_s=GETEM_HYDRO_FLOW_KG_S,
        ),
        SensitivityScenario(
            name="ablation_geo_getem_egs",
            group="ablation",
            label="Optimal Wind + Fixed GETEM EGS (150 C, 2:1 triplet, 40 kg/s, Isobutane)",
            source=(
                "Verbatim GETEM 2016 INL/EXT-16-38751 Tables 8-10 & App. A5/A10 EGS (2:1 triplet, 40 kg/s, "
                "500 m, 3.704 drilled wells [2/0.90+1/(0.90*0.75)], $2.5M/0.75 stim, $500K well test, "
                "5% makeup $300/acre-ft, failed wells excl. from O&M & incl. in drilling LCA, SF=1.0) "
                "+ Friser et al. (2025) EGS acc_geo=0.56"
            ),
            geo_fixed_target_temp_c=GETEM_TARGET_TEMP_C,
            geo_fixed_fluid=GETEM_FIXED_FLUID,
            geo_fixed_flow_kg_s=GETEM_EGS_FLOW_KG_S,
            geo_egs_mode=True,
            geo_failed_well_mult=1.0,
            social_weights=EGS_SOCIAL_WEIGHTS,
        ),
        SensitivityScenario(
            name="ablation_both_generic",
            group="ablation",
            label="Both Generic (Enercon E-70 + Fixed GETEM Hydro 150 C, 110 kg/s)",
            source="Diavik Enercon E-70 + GETEM 2016 baseline hydrothermal reference",
            wind_fixed_design=ENERCON_E70_FIXED_DESIGN,
            geo_fixed_target_temp_c=GETEM_TARGET_TEMP_C,
            geo_fixed_fluid=GETEM_FIXED_FLUID,
            geo_fixed_flow_kg_s=GETEM_HYDRO_FLOW_KG_S,
        ),
        # -------------------------------------------------------------------
        # 2. Real Discount Rate (`discount`)
        # Sources: Butcher et al. (2018) Canadian SMR Roadmap App. C-E (4.07%
        #   regulated/loan-guarantee real WACC); Ovalle (2020) MassMin NI 43-101
        #   (5.0% 35-project cluster, 7.18% overall mean, 8.36% excl.-5% mean);
        #   CIM / NI 43-101 base-metal (10%) & early-stage PEA/remote hurdle (12%).
        # -------------------------------------------------------------------
        SensitivityScenario(
            name="discount_4p07",
            group="discount",
            label="Discount rate 4.07% (Butcher regulated/loan-guarantee WACC)",
            source="Butcher et al. (2018) Canadian SMR Roadmap App. C-E regulated/loan-guarantee real WACC (4.07%)",
            discount_rate=0.0407,
        ),
        SensitivityScenario(
            name="discount_5p00",
            group="discount",
            label="Discount rate 5.00% (Ovalle 35-project cluster / CIM gold)",
            source="Ovalle (2020) MassMin 35-project flat-5% cluster & CIM advanced gold benchmark (5.0%)",
            discount_rate=0.0500,
        ),
        SensitivityScenario(
            name="discount_7p18",
            group="discount",
            label="Discount rate 7.18% (NI 43-101 baseline)",
            source="Ovalle (2020) MassMin NI 43-101 / SEDAR 100-project mining-industry real WACC mean (7.18%)",
            discount_rate=0.0718,
        ),
        SensitivityScenario(
            name="discount_8p36",
            group="discount",
            label="Discount rate 8.36% (Ovalle excl. flat-5% mean)",
            source="Ovalle (2020) MassMin NI 43-101 mean excluding flat-5% projects (8.36%)",
            discount_rate=0.0836,
        ),
        SensitivityScenario(
            name="discount_10p00",
            group="discount",
            label="Discount rate 10.00% (CIM base-metal benchmark)",
            source="CIM / NI 43-101 standard operating base-metal mining real discount rate (10.0%)",
            discount_rate=0.1000,
        ),
        SensitivityScenario(
            name="discount_12p00",
            group="discount",
            label="Discount rate 12.00% (CIM early-stage PEA / remote hurdle)",
            source="CIM / NI 43-101 early-stage PEA / remote Northern junior-mining hurdle rate (12.0%)",
            discount_rate=0.1200,
        ),
        # -------------------------------------------------------------------
        # 3. Delivered Diesel Price & Federal OBPS/NWT Carbon Pricing (`diesel_carbon`)
        # Sources: Butcher et al. (2018) Table D-2 Mine (Barge) Low/Med ($0.94/$1.07/L);
        #   Diavik 2019 SDR ($1.13/L base); GNWT PPD remote NWT break-even communities
        #   ($1.45-$1.99/L); Butcher Table D-2 2.15x Plane/Barge fly-in (~$2.40/L);
        #   Federal OBPS / NWT GGPPA C$80/t (2024) -> C$170/t (2030) converted at
        #   Bank of Canada 2024 FX (1.3698 CAD/USD) on Scope 1 (2.681 kg CO2/L) &
        #   ECCC CFR WTW (3.59445 kg CO2e/L).
        # -------------------------------------------------------------------
        SensitivityScenario(
            name="diesel_0p94",
            group="diesel_carbon",
            label="Diesel $0.94/L (Butcher Mine Barge Low)",
            source="Butcher et al. (2018) Table D-2 Mine (Barge) Low C$26.70/MMBtu -> $0.94/L (2024 USD)",
            diesel_price_usd_per_l=0.94,
        ),
        SensitivityScenario(
            name="diesel_1p07",
            group="diesel_carbon",
            label="Diesel $1.07/L (Butcher Mine Barge Median)",
            source="Butcher et al. (2018) Table D-2 Mine (Barge) Median C$30.34/MMBtu -> $1.07/L (2024 USD)",
            diesel_price_usd_per_l=1.07,
        ),
        SensitivityScenario(
            name="diesel_1p13",
            group="diesel_carbon",
            label="Diesel $1.13/L (Diavik baseline)",
            source="Diavik 2019 SDR 1.31 CAD/L -> 1.55 CAD/L -> $1.13 USD/L baseline",
            diesel_price_usd_per_l=1.13,
        ),
        SensitivityScenario(
            name="diesel_1p45",
            group="diesel_carbon",
            label="Diesel $1.45/L (GNWT PPD remote NWT lower)",
            source="GNWT PPD break-even remote NWT community lower bound C$1.99/L -> $1.45/L (2024 USD)",
            diesel_price_usd_per_l=1.45,
        ),
        SensitivityScenario(
            name="diesel_1p99",
            group="diesel_carbon",
            label="Diesel $1.99/L (GNWT PPD remote NWT upper)",
            source="GNWT PPD break-even remote NWT community upper bound C$2.73/L -> $1.99/L (2024 USD)",
            diesel_price_usd_per_l=1.99,
        ),
        SensitivityScenario(
            name="diesel_2p40",
            group="diesel_carbon",
            label="Diesel $2.40/L (Butcher 2.15x fly-in equivalent)",
            source="Butcher et al. (2018) Table D-2 2.15x Plane/Barge all-season fly-in diesel equivalent (~$2.40/L)",
            diesel_price_usd_per_l=2.40,
        ),
        SensitivityScenario(
            name="carbon_scope1_80cad",
            group="diesel_carbon",
            label="Diesel + C$80/t Scope 1 ($1.2866/L)",
            source="Federal OBPS/NWT C$80/t (2024) on ECCC NIR Scope 1 (2.681 kg CO2/L, FX=1.3698)",
            diesel_price_usd_per_l=DIESEL_BASE_PRICE_USD_PER_L
            + _carbon_adder_usd_per_l(80.0, DIESEL_SCOPE1_KG_CO2E_PER_L),
        ),
        SensitivityScenario(
            name="carbon_scope1_170cad",
            group="diesel_carbon",
            label="Diesel + C$170/t Scope 1 ($1.4627/L)",
            source="Federal OBPS/NWT C$170/t (2030) on ECCC NIR Scope 1 (2.681 kg CO2/L, FX=1.3698)",
            diesel_price_usd_per_l=DIESEL_BASE_PRICE_USD_PER_L
            + _carbon_adder_usd_per_l(170.0, DIESEL_SCOPE1_KG_CO2E_PER_L),
        ),
        SensitivityScenario(
            name="carbon_wtw_80cad",
            group="diesel_carbon",
            label="Diesel + C$80/t WTW ($1.3399/L)",
            source="Federal OBPS/NWT C$80/t (2024) on ECCC CFR WTW (3.59445 kg CO2e/L, FX=1.3698)",
            diesel_price_usd_per_l=DIESEL_BASE_PRICE_USD_PER_L
            + _carbon_adder_usd_per_l(80.0, DIESEL_WTW_KG_CO2E_PER_L),
        ),
        SensitivityScenario(
            name="carbon_wtw_170cad",
            group="diesel_carbon",
            label="Diesel + C$170/t WTW ($1.5761/L)",
            source="Federal OBPS/NWT C$170/t (2030) on ECCC CFR WTW (3.59445 kg CO2e/L, FX=1.3698)",
            diesel_price_usd_per_l=DIESEL_BASE_PRICE_USD_PER_L
            + _carbon_adder_usd_per_l(170.0, DIESEL_WTW_KG_CO2E_PER_L),
        ),
        # -------------------------------------------------------------------
        # 4. Technology CAPEX Bands + No-SMR (`capex`)
        # Sources:
        #   - Wind: Wiser et al. (2024) LBNL low vs Stehly (0.67x) to Diavik Arctic / AACE Class 5 (2.00x)
        #   - PV: NREL 2024 ATB 2035 Adv/Mod (0.75x), Ramasamy (2023) MSP/MMP (0.828x), AACE Class 4 (1.50x)
        #   - Geo: Lowry (2017) GeoVision Int-1 (0.50x), AACE Class 4/5 parametric bounds (1.50x, 2.00x)
        #   - Battery: Cole & Karmakar (2023, NREL/TP-6A40-85332) 2030 (0.75x-1.24x) & 2050 (0.70x-1.54x)
        #   - SMR: Exact Butcher et al. (2018) Table D-2 two-part Low/High, OPG Darlington Unit 1 + common
        #     (2.09x), NuScale CFPP (2.25x), and No-SMR counterfactual (0 MW)
        # -------------------------------------------------------------------
        SensitivityScenario(
            name="capex_wind_0p67",
            group="capex",
            label="Wind CAPEX 0.67x (LBNL low U.S. region / Stehly)",
            source="Wiser et al. (2024, LBNL) lowest U.S. region ($1,320/kW) vs Stehly et al. (2024) $1,968/kW (0.67x)",
            capex_multipliers={"wind": 0.67},
        ),
        SensitivityScenario(
            name="capex_wind_2p00",
            group="capex",
            label="Wind CAPEX 2.00x (Diavik Arctic / AACE Class 5)",
            source="Diavik 9.2 MW Arctic mine empirical C$3,370/kW (Romero 2016) & AACE 18R-97 Class 5 (+100%, 2.00x)",
            capex_multipliers={"wind": 2.00},
        ),
        SensitivityScenario(
            name="capex_pv_0p75",
            group="capex",
            label="PV CAPEX 0.75x (NREL 2024 ATB 2035 Advanced)",
            source="NREL 2024 ATB 2035 Advanced vs Moderate utility-scale PV spread (-25%, 0.75x)",
            capex_multipliers={"solar": 0.75},
        ),
        SensitivityScenario(
            name="capex_pv_0p828",
            group="capex",
            label="PV CAPEX 0.828x (Ramasamy MSP/MMP)",
            source="Ramasamy et al. (2023, NREL/TP-7A40-87303) MSP ($0.96/Wdc) / MMP ($1.16/Wdc) ratio (0.828x)",
            capex_multipliers={"solar": 0.828},
        ),
        SensitivityScenario(
            name="capex_pv_1p50",
            group="capex",
            label="PV CAPEX 1.50x (AACE Class 4 upper)",
            source="AACE International 18R-97 Class 4 upper feasibility bound (+50%, 1.50x)",
            capex_multipliers={"solar": 1.50},
        ),
        SensitivityScenario(
            name="capex_geo_0p50",
            group="capex",
            label="Geothermal CAPEX 0.50x (GeoVision Int-1)",
            source="Lowry et al. (2017, SAND2017-9977) DOE GeoVision Intermediate-1 drilling reduction (-50%, 0.50x)",
            capex_multipliers={"geo": 0.50},
        ),
        SensitivityScenario(
            name="capex_geo_1p50",
            group="capex",
            label="Geothermal CAPEX 1.50x (AACE Class 4)",
            source="AACE International 18R-97 Class 4 upper feasibility bound (+50%, 1.50x; parametric Arctic bound)",
            capex_multipliers={"geo": 1.50},
        ),
        SensitivityScenario(
            name="capex_geo_2p00",
            group="capex",
            label="Geothermal CAPEX 2.00x (AACE Class 5)",
            source="AACE International 18R-97 Class 5 upper concept-screening bound (+100%, 2.00x; parametric remote bound)",
            capex_multipliers={"geo": 2.00},
        ),
        SensitivityScenario(
            name="capex_batt_2030_low_0p75",
            group="capex",
            label="Battery CAPEX 0.75x (Cole & Karmakar 2030 Low/Mid)",
            source="Cole & Karmakar (2023, NREL/TP-6A40-85332) 2030 Low/Mid ($245/$326/kWh = 0.75x)",
            capex_multipliers={"battery": 0.75},
        ),
        SensitivityScenario(
            name="capex_batt_2030_high_1p24",
            group="capex",
            label="Battery CAPEX 1.24x (Cole & Karmakar 2030 High/Mid)",
            source="Cole & Karmakar (2023, NREL/TP-6A40-85332) 2030 High/Mid ($403/$326/kWh = 1.24x)",
            capex_multipliers={"battery": 1.24},
        ),
        SensitivityScenario(
            name="capex_batt_2050_low_0p70",
            group="capex",
            label="Battery CAPEX 0.70x (Cole & Karmakar 2050 Low/Mid)",
            source="Cole & Karmakar (2023, NREL/TP-6A40-85332) 2050 Low/Mid ($159/$226/kWh = 0.70x)",
            capex_multipliers={"battery": 0.70},
        ),
        SensitivityScenario(
            name="capex_batt_2050_high_1p54",
            group="capex",
            label="Battery CAPEX 1.54x (Cole & Karmakar 2050 High/Mid)",
            source="Cole & Karmakar (2023, NREL/TP-6A40-85332) 2050 High/Mid ($348/$226/kWh = 1.54x)",
            capex_multipliers={"battery": 1.54},
        ),
        SensitivityScenario(
            name="capex_smr_roadmap_low",
            group="capex",
            label="SMR CAPEX Butcher Table D-2 Low (C$45M + C$8,289/kW)",
            source="Butcher et al. (2018) Table D-2 exact two-part Low (C$45M dev + C$8,289/kW; 0.777x at 20 MWe)",
            capex_multipliers=SMR_BUTCHER_LOW_MULTIPLIERS,
        ),
        SensitivityScenario(
            name="capex_smr_roadmap_high",
            group="capex",
            label="SMR CAPEX Butcher Table D-2 High (C$125M + C$10,919/kW)",
            source="Butcher et al. (2018) Table D-2 exact two-part High (C$125M dev + C$10,919/kW; 1.266x at 20 MWe)",
            capex_multipliers=SMR_BUTCHER_HIGH_MULTIPLIERS,
        ),
        SensitivityScenario(
            name="capex_smr_darlington",
            group="capex",
            label="SMR CAPEX US$18,738/kW (OPG Darlington Unit 1 + common)",
            source="OPG Darlington BWRX-300 Unit 1 + site common (C$7.7B/300 MW = US$18,738/kW)",
            capex_multipliers={"smr": 18738.0 / SMR_20MW_USD_PER_KW},
        ),
        SensitivityScenario(
            name="capex_smr_UAMPS",
            group="capex",
            label="SMR CAPEX US$20,130/kW (NuScale CFPP)",
            source="NuScale UAMPS CFPP cancelled cost ($9.3B/462 MW = US$20,130/kW)",
            capex_multipliers={"smr": 20130.0 / SMR_20MW_USD_PER_KW},
        ),
        SensitivityScenario(
            name="smr_zero",
            group="capex",
            label="No-SMR Counterfactual (0 MWe upper bound)",
            source="Non-nuclear counterfactual removing SMR option (xu[3]=0.0 MW)",
            xu=(100.0, 600.0, 15.0, 0.0),
        ),
        SensitivityScenario(
            name="wind_zero",
            group="capex",
            label="No wind turbines",
            source="Counterfactual removing wind (xu[0]=0)",
            xu=(0.0, 600.0, 15.0, 40.0),
        ),
        SensitivityScenario(
            name="pv_zero",
            group="capex",
            label="No PV",
            source="Counterfactual removing PV (xu[1]=0)",
            xu=(100.0, 0.0, 15.0, 40.0),
        ),
        SensitivityScenario(
            name="geo_zero",
            group="capex",
            label="No geothermal plants",
            source="Counterfactual removing geothermal (xu[2]=0)",
            xu=(100.0, 600.0, 0.0, 40.0),
        ),
        SensitivityScenario(
            name="capex_smr_low_without_northern_allowance",
            group="capex",
            label="SMR CAPEX Butcher Table D-2 Low without its northern factor",
            source="Butcher et al. (2018) Table D-2 Low over Median, both parts (C$45M/C$75M; C$8,289/C$9,815 per kW)",
            capex_multipliers={"smr_fixed": 45.0 / 75.0, "smr": 8289.0 / 9815.0},
        ),
        SensitivityScenario(
            name="capex_smr_roadmap_median",
            group="capex",
            label="SMR CAPEX Butcher Table D-2 Median with its northern factor (C$75M + C$9,815/kW)",
            source="Butcher et al. (2018) Tables B-2 and D-2: 2.4x on on-site construction (55% of the total), SMR only",
            capex_multipliers={"smr": SMR_NORTH, "smr_fixed": 1.0},
        ),
        SensitivityScenario(
            name="northern_costs_all",
            group="capex",
            label="Northern cost factors on every technology",
            source=NORTHERN_COST_SOURCE,
            capex_multipliers=NORTHERN_CAPEX_MULTIPLIERS,
            om_multipliers=NORTHERN_OM_MULTIPLIERS,
        ),
        SensitivityScenario(
            name="smr_fuel_butcher_low",
            group="capex",
            label="SMR fuel at C$43/MWh (Butcher 3-20 MWe, low)",
            source="Butcher et al. (2018) App. B.3: levelized fuel cost of C$43-55/MWh for 3-20 MWe reactors",
            om_multipliers={"smr_fuel": _smr_fuel_multiplier(43.0)},
        ),
        SensitivityScenario(
            name="smr_fuel_butcher_high",
            group="capex",
            label="SMR fuel at C$55/MWh (Butcher 3-20 MWe, high)",
            source="Butcher et al. (2018) App. B.3: levelized fuel cost of C$43-55/MWh for 3-20 MWe reactors",
            om_multipliers={"smr_fuel": _smr_fuel_multiplier(55.0)},
        ),
        # -------------------------------------------------------------------
        # 5. Wind Resource, Shear, Wake Losses & Icing (`wind`)
        # Sources:
        #   - Direct 8,760-h empirical hourly Stage 1B (Justus-Mikhail & Hellmann 1/7)
        #   - 168-h circular block bootstrap P05/P95 (L=168 h, B=1000, seed=42)
        #   - Stehly et al. (2024) NREL/PR-5000-91775 total farm losses (18.8%)
        #   - Lee & Fields (2021) Wind Energy Science 6, 311-365 preconstruction losses (9.5%-22.5%)
        #   - IEA Wind Task 19 Ice Classes 2 (0.5-5% -> 2.75%), 3 (3-12% -> 7.5%), 4 (10-25% -> 17.5%)
        # -------------------------------------------------------------------
        SensitivityScenario(
            name="wind_weibull_justus",
            group="wind",
            label="Wind Weibull AEP (Justus-Mikhail Shear)",
            source="Monthly fitted Weibull Stage 1B energy with chronological dispatch and matched Justus-Mikhail shear",
            wind_use_empirical_hourly=False,
            wind_use_hellmann=False,
        ),
        SensitivityScenario(
            name="wind_empirical_hellmann",
            group="wind",
            label="Wind Empirical 8,760-h + Hellmann 1/7 Shear",
            source="Direct 8,760-h ECCC empirical hourly Stage 1B + Stage 2 with standard 1/7 Hellmann power-law shear",
            wind_use_empirical_hourly=True,
            wind_use_hellmann=True,
        ),
        SensitivityScenario(
            name="wind_boot_p05",
            group="wind",
            label="Wind 168-h Synoptic Block Bootstrap P05 (5th pct)",
            source="Day-aligned circular 168-h synoptic block bootstrap (L=168h, B=1000, seed=42) P05 clipped AEP",
            wind_boot_q=0.05,
        ),
        SensitivityScenario(
            name="wind_boot_p95",
            group="wind",
            label="Wind 168-h Synoptic Block Bootstrap P95 (95th pct)",
            source="Day-aligned circular 168-h synoptic block bootstrap (L=168h, B=1000, seed=42) P95 clipped AEP",
            wind_boot_q=0.95,
        ),
        SensitivityScenario(
            name="wind_loss_stehly_18p8",
            group="wind",
            label="Wind Farm Losses 18.8% (Stehly et al. 2024)",
            source="Stehly et al. (2024, NREL/PR-5000-91775) reference 18.8% wake/avail/elec loss",
            wind_loss_fraction=0.188,
        ),
        SensitivityScenario(
            name="wind_loss_lee_low_9p5",
            group="wind",
            label="Wind Farm Losses 9.5% (Lee & Fields Low)",
            source="Lee & Fields (2021, Wind Energ. Sci. 6:311-365, doi:10.5194/wes-6-311-2021) lower bound (9.5%)",
            wind_loss_fraction=0.095,
        ),
        SensitivityScenario(
            name="wind_loss_lee_high_22p5",
            group="wind",
            label="Wind Farm Losses 22.5% (Lee & Fields High)",
            source="Lee & Fields (2021, Wind Energ. Sci. 6:311-365, doi:10.5194/wes-6-311-2021) upper bound (22.5%)",
            wind_loss_fraction=0.225,
        ),
        SensitivityScenario(
            name="wind_ice_class2",
            group="wind",
            label="Wind Icing Loss 2.75% (IEA Task 19 Class 2 midpoint)",
            source="IEA Wind Task 19 (Lehtomaki et al. 2018) Ice Class 2 (0.5-5% AEP loss; midpoint 2.75%)",
            wind_loss_fraction=0.0275,
        ),
        SensitivityScenario(
            name="wind_ice_class3",
            group="wind",
            label="Wind Icing Loss 7.5% (IEA Task 19 Class 3 midpoint)",
            source="IEA Wind Task 19 (Lehtomaki et al. 2018) Ice Class 3 (3-12% AEP loss; midpoint 7.5%)",
            wind_loss_fraction=0.075,
        ),
        SensitivityScenario(
            name="wind_ice_class4",
            group="wind",
            label="Wind Icing Loss 17.5% (IEA Task 19 Class 4 midpoint)",
            source="IEA Wind Task 19 (Lehtomaki et al. 2018) Ice Class 4 (10-25% AEP loss; midpoint 17.5%)",
            wind_loss_fraction=0.175,
        ),
        # -------------------------------------------------------------------
        # 6. Solar Snow Loss, Degradation & Seasonal Snow Albedo (`solar`)
        # Sources:
        #   - Marion et al. (2013) & Pawluk et al. (2019) tilt snow shedding (1%, 6.5%, 12%)
        #   - Jordan et al. (2016) Prog. Photovolt. PV degradation (0.2%, 0.5%, 1.0%/yr)
        #   - Stein et al. (2026, IEA-PVPS T13-40:2026) Arctic snow albedo (0.80, 0.90)
        #     applied strictly during sub-zero snow-cover months (T_mean <= 0 C; 0.20 in summer)
        # -------------------------------------------------------------------
        SensitivityScenario(
            name="solar_snow_1p0",
            group="solar",
            label="Solar Snow Loss 1.0% (steep-tilt shedding)",
            source="Marion et al. (2013) / Pawluk et al. (2019) low annual snow loss (1.0%)",
            solar_snow_loss_frac=0.01,
        ),
        SensitivityScenario(
            name="solar_snow_6p5",
            group="solar",
            label="Solar Snow Loss 6.5% (midpoint)",
            source="Marion et al. (2013) / Pawluk et al. (2019) midpoint annual snow loss (6.5%)",
            solar_snow_loss_frac=0.065,
        ),
        SensitivityScenario(
            name="solar_snow_12p0",
            group="solar",
            label="Solar Snow Loss 12.0% (high snow retention)",
            source="Marion et al. (2013) / Pawluk et al. (2019) upper annual snow loss (12.0%)",
            solar_snow_loss_frac=0.12,
        ),
        SensitivityScenario(
            name="solar_deg_0p2",
            group="solar",
            label="Solar Degradation 0.2%/yr (30-yr levelized)",
            source="Jordan et al. (2016) Prog. Photovolt. 25th-pct c-Si degradation (0.2%/yr)",
            solar_annual_deg_rate=0.002,
        ),
        SensitivityScenario(
            name="solar_deg_0p5",
            group="solar",
            label="Solar Degradation 0.5%/yr (30-yr levelized median)",
            source="Jordan et al. (2016) Prog. Photovolt. median c-Si degradation (0.5%/yr)",
            solar_annual_deg_rate=0.005,
        ),
        SensitivityScenario(
            name="solar_deg_1p0",
            group="solar",
            label="Solar Degradation 1.0%/yr (30-yr levelized upper)",
            source="Jordan et al. (2016) Prog. Photovolt. 75th-pct degradation (1.0%/yr)",
            solar_annual_deg_rate=0.010,
        ),
        SensitivityScenario(
            name="solar_albedo_0p80",
            group="solar",
            label="Solar Seasonal Snow Albedo 0.80 (T <= 0 C months)",
            source="Stein et al. (2026, IEA-PVPS T13-40:2026) snow albedo 0.80 during snow-cover months (T<=0 C; 0.20 summer)",
            solar_albedo=0.80,
            solar_albedo_freezing_only=True,
        ),
        SensitivityScenario(
            name="solar_albedo_0p90",
            group="solar",
            label="Solar Seasonal Snow Albedo 0.90 (T <= 0 C months)",
            source="Stein et al. (2026, IEA-PVPS T13-40:2026) fresh snow albedo 0.90 during snow-cover months (T<=0 C; 0.20 summer)",
            solar_albedo=0.90,
            solar_albedo_freezing_only=True,
        ),
        # -------------------------------------------------------------------
        # 7. Geothermal Subsurface Temperature & Verbatim GETEM EGS (`geothermal`)
        # Sources:
        #   - Dynamic KRR LOOCV RMSE (Grasby, Majorowicz & Ko 2009 GSC OF 6167)
        #   - +/-15 C geological extrapolation envelope
        #   - Verbatim GETEM 2016 Tables 8-10 EGS (2:1 triplet, 40 kg/s, 500 m, $2.5M/0.75 stim,
        #     $500K well test, 5% makeup $300/acre-ft, 1/(0.90*0.75) drill, SF=1.0, acc_geo=0.56)
        # -------------------------------------------------------------------
        SensitivityScenario(
            name="geo_krr_minus_interior_loocv",
            group="geothermal",
            label="Geothermal T(z) - Interior LOOCV RMSE",
            source="MonotoneRBFKRR dynamic interior LOOCV RMSE downward temperature shift",
            geo_krr_shift_mode="-interior_loocv",
        ),
        SensitivityScenario(
            name="geo_krr_plus_interior_loocv",
            group="geothermal",
            label="Geothermal T(z) + Interior LOOCV RMSE",
            source="MonotoneRBFKRR dynamic interior LOOCV RMSE upward temperature shift",
            geo_krr_shift_mode="+interior_loocv",
        ),
        SensitivityScenario(
            name="geo_krr_minus_full_loocv",
            group="geothermal",
            label="Geothermal T(z) - Full LOOCV RMSE",
            source="MonotoneRBFKRR dynamic full LOOCV RMSE downward temperature shift",
            geo_krr_shift_mode="-full_loocv",
        ),
        SensitivityScenario(
            name="geo_krr_plus_full_loocv",
            group="geothermal",
            label="Geothermal T(z) + Full LOOCV RMSE",
            source="MonotoneRBFKRR dynamic full LOOCV RMSE upward temperature shift",
            geo_krr_shift_mode="+full_loocv",
        ),
        SensitivityScenario(
            name="geo_temp_minus_15c",
            group="geothermal",
            label="Geothermal T(z) - 15 C",
            source="Conservative subsurface thermal uncertainty (-15 C, GSC OF 6167 isotherm step)",
            geo_temp_shift_c=-15.0,
        ),
        SensitivityScenario(
            name="geo_temp_plus_15c",
            group="geothermal",
            label="Geothermal T(z) + 15 C",
            source="Favorable subsurface thermal uncertainty (+15 C, GSC OF 6167 isotherm step)",
            geo_temp_shift_c=15.0,
        ),
        SensitivityScenario(
            name="geo_getem_egs",
            group="geothermal",
            label="Geothermal Verbatim GETEM 2016 EGS (2:1 triplet, <=40 kg/s, stim+makeup, acc=0.56)",
            source=(
                "Verbatim GETEM 2016 INL/EXT-16-38751 Tables 8-10 & App. A5/A10 EGS (2:1 triplet, <=40 kg/s, "
                "500 m, 3.704 drilled wells [2/0.90+1/(0.90*0.75)], $2.5M/0.75 stim, $500K well test, "
                "5% makeup $300/acre-ft, failed wells excl. from O&M & incl. in drilling LCA, SF=1.0) "
                "+ Friser et al. (2025) EGS acc_geo=0.56"
            ),
            geo_egs_mode=True,
            geo_failed_well_mult=1.0,
            social_weights=EGS_SOCIAL_WEIGHTS,
        ),
        # -------------------------------------------------------------------
        # 8. Constraints & Storage Duration (`constraints_storage`)
        # Sources:
        #   - Unconstrained diesel LCOE ceiling (`enforce_diesel_ceiling=False`)
        #   - PNNL ESGC LFP smoothing duration fixed at {4, 6, 12, 24} h, with free battery power
        #   - Residual diesel backup fraction caps {10%, 5%, 2%, 1%, 0%}
        # -------------------------------------------------------------------
        SensitivityScenario(
            name="no_diesel_ceiling",
            group="constraints_storage",
            label="No Diesel LCOE Ceiling (enforce_diesel_ceiling=False)",
            source="Removes LCOE <= LCOE_diesel feasibility ceiling to reveal full Pareto front",
            enforce_diesel_ceiling=False,
        ),
        SensitivityScenario(
            name="batt_dur_4h",
            group="constraints_storage",
            label="Battery Smoothing Duration 4 h",
            source="PNNL ESGC short-duration 4 h LFP smoothing window",
            batt_duration_h=4.0,
        ),
        SensitivityScenario(
            name="batt_dur_6h",
            group="constraints_storage",
            label="Battery Smoothing Duration 6 h",
            source="PNNL ESGC / EIA 6 h baseline LFP smoothing window",
            batt_duration_h=6.0,
        ),
        SensitivityScenario(
            name="batt_dur_12h",
            group="constraints_storage",
            label="Battery Smoothing Duration 12 h",
            source="PNNL ESGC extended intraday 12 h LFP storage window",
            batt_duration_h=12.0,
        ),
        SensitivityScenario(
            name="batt_dur_24h",
            group="constraints_storage",
            label="Battery Smoothing Duration 24 h",
            source="PNNL ESGC full-diurnal 24 h LFP storage window",
            batt_duration_h=24.0,
        ),
        SensitivityScenario(
            name="diesel_cap_10pct",
            group="constraints_storage",
            label="Max Diesel Backup <= 10%",
            source="Deep-decarbonization diesel backup cap <= 10% of annual demand",
            max_diesel_backup_frac=0.10,
        ),
        SensitivityScenario(
            name="diesel_cap_5pct",
            group="constraints_storage",
            label="Max Diesel Backup <= 5%",
            source="Deep-decarbonization diesel backup cap <= 5% of annual demand",
            max_diesel_backup_frac=0.05,
        ),
        SensitivityScenario(
            name="diesel_cap_2pct",
            group="constraints_storage",
            label="Max Diesel Backup <= 2%",
            source="Near-zero diesel backup cap <= 2% of annual demand",
            max_diesel_backup_frac=0.02,
        ),
        SensitivityScenario(
            name="diesel_cap_1pct",
            group="constraints_storage",
            label="Max Diesel Backup <= 1%",
            source="Ultra-low diesel backup cap <= 1% of annual demand",
            max_diesel_backup_frac=0.01,
        ),
        SensitivityScenario(
            name="diesel_cap_0pct",
            group="constraints_storage",
            label="Zero Diesel Backup (0%)",
            source="100% clean autonomous reliability constraint (0% residual diesel)",
            max_diesel_backup_frac=0.00,
        ),
        SensitivityScenario(
            name="storage_rule",
            group="constraints_storage",
            label="Battery sized by the residual-peak rule (6 h smoothing)",
            source="Rule-based sizing: power up to the peak load left by firm supply, 6 h smoothing duration",
            free_storage=False,
        ),
        SensitivityScenario(
            name="smr_constant_output",
            group="constraints_storage",
            label="SMR without load following",
            source="Reactors run at constant available output",
            smr_min_frac=1.0,
        ),
        SensitivityScenario(
            name="smr_min_20pct",
            group="constraints_storage",
            label="SMR load following down to 20%",
            source="Deepest range that the European Utilities Requirements allow plants to offer (NEA, 2011)",
            smr_min_frac=0.2,
        ),
        # -------------------------------------------------------------------
        # 9. Social Acceptance Weights (`social`)
        # Two-Tier Empirical Decomposition + Verified Canadian Stakeholder Profiles:
        #   - Tier 1: Within-survey 95% sampling MOE (+/-2.5% Ipsos, +/-2.6% Leger/Friser, +/-1.89% Abacus)
        #   - Tier 2: Verified Canadian inter-survey & framing bounds (Angus Reid 2023/2025,
        #     Ipsos Oct 2023, Leger/Friser 2025, Ipsos/EFI Sept 2026, Abacus/CEC 2023, Abacus 2024)
        #   - Stakeholder S1-S3 grounded strictly in regional/community Canadian polls
        #     (Ipsos AB/ON/QC, Ipsos/EFI BC, Friser EGS, Abacus, Mercer et al. 2020 / NCC 4RIGHT)
        # -------------------------------------------------------------------
        SensitivityScenario(
            name="social_tier1_moe_low",
            group="social",
            label="Tier-1 Sampling MOE Low (-95% MOE all techs)",
            source="Within-survey 95% MOE lower bound: Ipsos -2.5%, Leger/Friser -2.6%, Abacus -1.89%",
            social_weights={"wind": 0.835, "solar": 0.875, "geo": 0.644, "nuclear": 0.485, "diesel": 0.4511},
        ),
        SensitivityScenario(
            name="social_tier1_moe_high",
            group="social",
            label="Tier-1 Sampling MOE High (+95% MOE all techs)",
            source="Within-survey 95% MOE upper bound: Ipsos +2.5%, Leger/Friser +2.6%, Abacus +1.89%",
            social_weights={"wind": 0.885, "solar": 0.925, "geo": 0.696, "nuclear": 0.535, "diesel": 0.4889},
        ),
        SensitivityScenario(
            name="social_tier1_moe_nuclear_low",
            group="social",
            label="Tier-1 Sampling MOE Nuclear Low (0.485)",
            source="Ipsos Canada Oct 2023 (n=2,000, +/-2.5% MOE) nuclear build-new lower bound (0.485)",
            social_weights={"nuclear": 0.485},
        ),
        SensitivityScenario(
            name="social_tier1_moe_nuclear_high",
            group="social",
            label="Tier-1 Sampling MOE Nuclear High (0.535)",
            source="Ipsos Canada Oct 2023 (n=2,000, +/-2.5% MOE) nuclear build-new upper bound (0.535)",
            social_weights={"nuclear": 0.535},
        ),
        SensitivityScenario(
            name="social_tier2_wind_low_0p72",
            group="social",
            label="Tier-2 Wind Low (0.72, Angus Reid Feb 2025)",
            source="Angus Reid Institute (Feb 2025, n=2,012, +/-1.5%) wind further development support (0.72)",
            social_weights={"wind": 0.72},
        ),
        SensitivityScenario(
            name="social_tier2_wind_high_0p88",
            group="social",
            label="Tier-2 Wind High (0.88, Ipsos Oct 2023 use)",
            source="Ipsos Canada (Oct 2023, n=2,000) wind electricity-use support (0.88)",
            social_weights={"wind": 0.88},
        ),
        SensitivityScenario(
            name="social_tier2_solar_low_0p77",
            group="social",
            label="Tier-2 Solar Low (0.77, Angus Reid Feb 2025)",
            source="Angus Reid Institute (Feb 2025, n=2,012) solar further development support (0.77)",
            social_weights={"solar": 0.77},
        ),
        SensitivityScenario(
            name="social_tier2_solar_high_0p92",
            group="social",
            label="Tier-2 Solar High (0.92, Ipsos Oct 2023 use)",
            source="Ipsos Canada (Oct 2023, n=2,000) solar electricity-use support (0.92)",
            social_weights={"solar": 0.92},
        ),
        SensitivityScenario(
            name="social_tier2_geo_low_0p52",
            group="social",
            label="Tier-2 Geothermal Low (0.52, Friser local EGS pilot)",
            source="Leger Dossier 70921-005 / Friser et al. (2025) local EGS pilot acceptance (0.52)",
            social_weights={"geo": 0.52},
        ),
        SensitivityScenario(
            name="social_tier2_geo_egs_0p56",
            group="social",
            label="Tier-2 Geothermal EGS (0.56, Friser provincial EGS)",
            source="Leger Dossier 70921-005 / Friser et al. (2025) provincial EGS stimulation acceptance (0.56)",
            social_weights={"geo": 0.56},
        ),
        SensitivityScenario(
            name="social_tier2_geo_high_0p76",
            group="social",
            label="Tier-2 Geothermal High (0.76, Ipsos/EFI Sept 2026 BC)",
            source="Ipsos / Energy Futures Institute (Sept 2026, n=800 BC) standalone geothermal support (0.76)",
            social_weights={"geo": 0.76},
        ),
        SensitivityScenario(
            name="social_tier2_nuclear_low_0p43",
            group="social",
            label="Tier-2 Nuclear Low (0.43, ARI <50 km / Abacus SMR active)",
            source="Angus Reid (Jan 2023, <50 km) & Abacus/CNA (Feb 2019, active SMR support) national low (0.43)",
            social_weights={"nuclear": 0.43},
        ),
        SensitivityScenario(
            name="social_tier2_nuclear_high_0p63",
            group="social",
            label="Tier-2 Nuclear High (0.63, ARI Feb 2025 / Ipsos refurb)",
            source="Angus Reid Institute (Feb 2025, n=2,012) & Ipsos Oct 2023 refurbish national high (0.63)",
            social_weights={"nuclear": 0.63},
        ),
        SensitivityScenario(
            name="social_tier2_diesel_low_0p29",
            group="social",
            label="Tier-2 Diesel Low (0.29, Abacus/CEC CER complement)",
            source="Abacus Data / Clean Energy Canada (Jul 2023, n=2,000, 71% CER support -> 0.29 non-support)",
            social_weights={"diesel": 0.29},
        ),
        SensitivityScenario(
            name="social_tier2_diesel_direct_0p36",
            group="social",
            label="Tier-2 Diesel Direct Oppose (0.36, Abacus Dec 2024)",
            source="Abacus Data / Environmental Defence (Dec 2024, n=2,700) direct opposition to phase-out (0.36)",
            social_weights={"diesel": 0.36},
        ),
        SensitivityScenario(
            name="social_tier2_diesel_high_0p51",
            group="social",
            label="Tier-2 Diesel High (0.51, ARI Feb 2025 fossil proxy)",
            source="Angus Reid Institute (Feb 2025, n=2,012) crude-oil expansion fossil proxy upper bound (0.51)",
            social_weights={"diesel": 0.51},
        ),
        SensitivityScenario(
            name="tier2_clean_parity",
            group="social",
            label="Tier-2 Clean Parity (all clean=0.75, diesel=0.47)",
            source="Structural decomposition isolating clean-vs-diesel preference only (equal clean=0.75)",
            social_weights={"wind": 0.75, "solar": 0.75, "geo": 0.75, "nuclear": 0.75, "diesel": 0.47},
        ),
        SensitivityScenario(
            name="tier2_no_diesel_gap",
            group="social",
            label="Tier-2 No Diesel Gap (nuclear=diesel=0.51)",
            source="Structural decomposition testing sensitivity to SMR vs diesel polling gap (both=0.51)",
            social_weights={"wind": 0.86, "solar": 0.90, "geo": 0.67, "nuclear": 0.51, "diesel": 0.51},
        ),
        SensitivityScenario(
            name="polling_profile_A",
            group="social",
            label="Polling profile A (W=0.83, S=0.90, G=0.76, N=0.66, D=0.51)",
            source=(
                "Verified Canadian sub-population polls: wind 0.83 (Ipsos AB), solar 0.90 (Ipsos min), "
                "geo 0.76 (Ipsos/EFI BC), nuclear 0.66 (Ipsos ON), diesel 0.51 (ARI Feb 2025)"
            ),
            social_weights={"wind": 0.83, "solar": 0.90, "geo": 0.76, "nuclear": 0.66, "diesel": 0.51},
        ),
        SensitivityScenario(
            name="polling_profile_B",
            group="social",
            label="Polling profile B (W=0.86, S=0.90, G=0.52, N=0.34, D=0.36)",
            source=(
                "Verified Canadian polls: wind 0.86 & solar 0.90 (Ipsos), geo 0.52 (Friser local EGS pilot), "
                "nuclear 0.34 (Ipsos QC), diesel 0.36 (Abacus Dec 2024 direct oppose)"
            ),
            social_weights={"wind": 0.86, "solar": 0.90, "geo": 0.52, "nuclear": 0.34, "diesel": 0.36},
        ),
        SensitivityScenario(
            name="polling_profile_C",
            group="social",
            label="Polling profile C (W=0.71, S=0.57, G=0.52, N=0.45, D=0.29)",
            source=(
                "Mercer et al. (2020, doi:10.3390/su12156050) / NCC 4RIGHT (n=211 off-grid Labrador: "
                "wind 0.71, solar 0.57, nuclear <=0.45 non-oppose) + Friser geo 0.52 + Abacus/CEC diesel 0.29 "
                "(exploratory proxy; FPIC governance cannot be reduced to a scalar)"
            ),
            social_weights={"wind": 0.71, "solar": 0.57, "geo": 0.52, "nuclear": 0.45, "diesel": 0.29},
        ),
    ]
    return {s.name: s for s in scenarios}


SENSITIVITY_SCENARIOS: dict[str, SensitivityScenario] = _build_scenario_registry()


# ===========================================================================
# 2. Shared Wind Circular 168-h Block Bootstrap
# ===========================================================================


def _load_monthly_chronological_wind_10m(site: SiteConfig) -> dict[int, np.ndarray]:
    """Load non-leap hourly 10 m wind speed arrays (m/s) for months 1..12."""
    out: dict[int, np.ndarray] = {}
    for m_idx, month_name in enumerate(MONTHS_ORDERED, start=1):
        n_days = DAYS_IN_MONTH[month_name]
        n_hrs = n_days * 24
        csv_path = site.wind_months_dir / f"{MONTH_ABBR[m_idx]}.csv"
        if not csv_path.is_file():
            raise FileNotFoundError(f"Missing monthly wind CSV: {csv_path}")

        header = pd.read_csv(csv_path, nrows=0).columns
        if "Day" in header and "Time (LST)" in header:
            df = pd.read_csv(csv_path, usecols=["Day", "Time (LST)", "Wind Spd (km/h)"])
            grid_w = np.full((n_days, 24), np.nan, dtype=float)
            days_col = pd.to_numeric(df["Day"], errors="coerce").to_numpy()
            hours_col = pd.to_numeric(df["Time (LST)"].astype(str).str.split(":").str[0], errors="coerce").to_numpy()
            speeds_ms = pd.to_numeric(df["Wind Spd (km/h)"], errors="coerce").to_numpy(dtype=float) / 3.6
            for d_val, h_val, spd in zip(days_col, hours_col, speeds_ms):
                if np.isnan(d_val) or np.isnan(h_val) or np.isnan(spd):
                    continue
                d_i = int(d_val)
                h_i = int(h_val)
                if 1 <= d_i <= n_days and 0 <= h_i <= 23:
                    grid_w[d_i - 1, h_i] = max(float(spd), 0.0)
            arr = dispatch_mod._fill_month_grid(grid_w, min_val=0.0, default_val=0.0)
        else:
            raw = wind_mod.load_speeds_from_eccc_csv(csv_path)
            if raw.size >= n_hrs:
                arr = np.clip(raw[:n_hrs], 0.0, None)
            elif raw.size > 0:
                reps = int(math.ceil(n_hrs / raw.size))
                arr = np.clip(np.tile(raw, reps)[:n_hrs], 0.0, None)
            else:
                arr = np.zeros(n_hrs, dtype=float)
        out[m_idx] = np.ascontiguousarray(arr, dtype=np.float64)
    return out


def build_wind_bootstrap_pool(
    site: SiteConfig,
    *,
    block_hours: int = 168,
    n_boot: int = 1000,
    seed: int = 42,
    ref_stage1_dir: Path | None = None,
    turbine_design: tuple[float, float, float] | None = None,
) -> tuple[np.ndarray, list[dict[int, np.ndarray]]]:
    """Build circular block-bootstrap pool ranked by baseline-turbine clipped empirical AEP (kWh/yr).

    Performs day-aligned circular block resampling (`L = block_hours`, default 168 h = 7-day
    synoptic block, `B = n_boot`) independently per month using `np.random.default_rng(seed)`
    to preserve monthly seasonality, multi-day calm persistence, and diurnal phase, then sorts
    replicates ascending by usable clipped annual energy production (kWh/yr).
    """
    L = int(block_hours)
    B = int(n_boot)
    if L <= 0:
        raise ValueError(f"block_hours must be positive, got {block_hours}")
    if B <= 0:
        raise ValueError(f"n_boot must be positive, got {n_boot}")

    monthly_raw = _load_monthly_chronological_wind_10m(site)
    rng = np.random.default_rng(int(seed))
    offsets = np.arange(L, dtype=np.int64)

    # Resolve reference turbine geometry & monthly Weibull/density for clipped-AEP ranking
    s1_ref = Path(ref_stage1_dir) if ref_stage1_dir is not None else site.stage1_dir
    if turbine_design is not None:
        r_ref, pr_kw_ref, h_ref_hub = (float(turbine_design[0]), float(turbine_design[1]), float(turbine_design[2]))
    else:
        wt_json = s1_ref / "optimized_turbine.json"
        if wt_json.is_file():
            w_meta = json.loads(wt_json.read_text(encoding="utf-8"))
            r_ref = float(w_meta["Best Radius (m)"])
            pr_kw_ref = float(w_meta["Best Rated Power (kW)"])
            h_ref_hub = float(w_meta["Hub Height (m)"])
        else:
            r_ref, pr_kw_ref, h_ref_hub = 61.0, 3000.0, 90.0

    wb_csv = s1_ref / "weibull_parameters_summary.csv"
    if not wb_csv.is_file():
        wb_csv = site.stage1_dir / "weibull_parameters_summary.csv"
    weibull_ref = wind_mod.load_monthly_weibull_csv(wb_csv)
    _, rho_stn_ref = wind_mod.load_monthly_wind_extras_csv(wb_csv)
    cheb_coeffs = wind_mod.load_chebyshev_coeffs()
    h0_m = float(site.wind.anemometer_height_m)
    rho_h_ratio = wind_mod.density_adj(h_ref_hub)
    cp_rated_ref = float(wind_mod.calc_cp(wind_mod.V_RATED, pr_kw_ref, coeffs=cheb_coeffs))

    boot_by_month: dict[int, np.ndarray] = {}
    annual_aep_kwh = np.zeros(B, dtype=np.float64)

    for m_idx, month_name in enumerate(MONTHS_ORDERED, start=1):
        series = monthly_raw[m_idx]
        n_hrs = series.shape[0]
        n_blocks = int(math.ceil(n_hrs / L))
        if L % 24 == 0 and n_hrs >= 24:
            n_days = n_hrs // 24
            starts = 24 * rng.integers(0, n_days, size=(B, n_blocks), dtype=np.int64)
        else:
            starts = rng.integers(0, n_hrs, size=(B, n_blocks), dtype=np.int64)
        idx = (starts[:, :, None] + offsets[None, None, :]) % n_hrs
        idx_flat = idx.reshape(B, n_blocks * L)[:, :n_hrs]
        samples = series[idx_flat]
        boot_by_month[m_idx] = np.ascontiguousarray(samples, dtype=np.float64)

        k0, c0 = weibull_ref[month_name]
        alpha = wind_mod.shear_coefficient(c0, h0_m)
        k_adj = wind_mod.compute_k(h_ref_hub, k0, h0_m)
        c_adj = wind_mod.compute_c(h_ref_hub, c0, h0_m, alpha)
        v_hub = np.where(samples > 0.0, c_adj * ((samples / c0) ** (k0 / k_adj)), 0.0)
        rho_hub = float(rho_stn_ref[month_name]) * rho_h_ratio

        p_kw = np.zeros_like(v_hub, dtype=np.float64)
        m2 = (v_hub >= wind_mod.V_CUT_IN) & (v_hub < wind_mod.V_RATED)
        m3 = (v_hub >= wind_mod.V_RATED) & (v_hub <= wind_mod.V_CUT_OUT)
        if np.any(m2):
            cp_v = wind_mod.calc_cp(v_hub[m2], pr_kw_ref, coeffs=cheb_coeffs)
            p_kw[m2] = wind_mod.calc_power_mech(r_ref, v_hub[m2], cp_v, rho0=rho_hub) / 1000.0
        if np.any(m3):
            pm_m3 = wind_mod.calc_power_mech(r_ref, v_hub[m3], cp_rated_ref, rho0=rho_hub) / 1000.0
            p_kw[m3] = np.minimum(pm_m3, pr_kw_ref)
        np.clip(p_kw, 0.0, pr_kw_ref, out=p_kw)
        annual_aep_kwh += np.sum(p_kw, axis=1)

    order = np.argsort(annual_aep_kwh, kind="mergesort")
    annual_aep_sorted = np.ascontiguousarray(annual_aep_kwh[order], dtype=np.float64)
    replicates_sorted: list[dict[int, np.ndarray]] = [
        {m_idx: boot_by_month[m_idx][int(b_idx)] for m_idx in range(1, 13)}
        for b_idx in order
    ]
    return annual_aep_sorted, replicates_sorted


def select_wind_bootstrap_quantile(
    pool_or_site: SiteConfig | tuple[np.ndarray, Sequence[dict[int, np.ndarray]]] | Sequence[dict[int, np.ndarray]],
    q: float,
    *,
    block_hours: int = 168,
    n_boot: int = 1000,
    seed: int = 42,
) -> dict[int, np.ndarray]:
    """Select the circular block-bootstrap replicate at quantile `q` in [0, 1]."""
    q_val = float(q)
    if not math.isfinite(q_val) or q_val < 0.0 or q_val > 1.0:
        raise ValueError(f"Quantile q must be in [0.0, 1.0], got {q}")

    if isinstance(pool_or_site, SiteConfig):
        _, replicates = build_wind_bootstrap_pool(
            pool_or_site,
            block_hours=block_hours,
            n_boot=n_boot,
            seed=seed,
        )
    elif (
        isinstance(pool_or_site, tuple)
        and len(pool_or_site) == 2
        and isinstance(pool_or_site[0], np.ndarray)
    ):
        replicates = pool_or_site[1]
    else:
        replicates = pool_or_site  # type: ignore[assignment]

    if not replicates:
        raise ValueError("Bootstrap replicate pool is empty")
    idx = int(np.clip(round(q_val * (len(replicates) - 1)), 0, len(replicates) - 1))
    return {int(m): np.asarray(arr, dtype=np.float64).copy() for m, arr in replicates[idx].items()}


# ===========================================================================
# 3. Geothermal Helpers (Target-Temp Depth Bisection & Infeasible Fallback)
# ===========================================================================


def find_depth_for_temp(
    plant: geo_mod.GeothermalPlantModel,
    target_temp_c: float,
    *,
    max_depth_m: float = 5100.0,
) -> float:
    """Invert site `plant.temp_at_depth(z)` on `[min(depths_m), min(max(depths_m), max_depth_m)]`."""
    z_min = float(min(plant.cfg.depths_m))
    z_max = min(float(max(plant.cfg.depths_m)), float(max_depth_m))
    t_min = plant.temp_at_depth(z_min)
    t_max = plant.temp_at_depth(z_max)
    if t_min >= target_temp_c:
        return z_min
    if t_max <= target_temp_c:
        return z_max
    return float(brentq(lambda z: plant.temp_at_depth(z) - target_temp_c, z_min, z_max, xtol=0.1))


def _resolve_geo_temp_shift(site: SiteConfig, scen: SensitivityScenario) -> float:
    """Resolve static or dynamic KRR LOOCV temperature shift (degC) for `site`."""
    if scen.geo_krr_shift_mode is None:
        return float(scen.geo_temp_shift_c)

    g = site.geothermal
    metrics = geo_mod.krr_rmse_metrics(
        np.asarray(g.depths_m, dtype=float),
        np.asarray(g.temperatures_c, dtype=float),
        alpha=g.krr_alpha,
        gamma=g.krr_gamma,
        n_constraints=g.krr_n_constraints,
    )
    mode = scen.geo_krr_shift_mode
    if mode == "-interior_loocv":
        return -float(metrics["interior_loocv_rmse"])
    if mode == "+interior_loocv":
        return +float(metrics["interior_loocv_rmse"])
    if mode == "-full_loocv":
        return -float(metrics["loocv_rmse"])
    if mode == "+full_loocv":
        return +float(metrics["loocv_rmse"])
    raise ValueError(f"Unknown geo_krr_shift_mode: {mode!r}")


# ===========================================================================
# 4. File lock and first-stage preparation
# ===========================================================================


@contextmanager
def _advisory_lock(lock_path: Path) -> Iterator[None]:
    """Cross-process advisory file lock for concurrent writers."""
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with lock_path.open("a+", encoding="utf-8") as fp:
        fcntl.flock(fp.fileno(), fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(fp.fileno(), fcntl.LOCK_UN)


def prepare_scenario_stage1(
    base_cfg: SiteConfig,
    run_cfg: SiteConfig,
    scen: SensitivityScenario,
    src_s1: Path,
    *,
    wind_pool: tuple[np.ndarray, list[dict[int, np.ndarray]]] | None,
    xu: tuple[float, float, float, float],
    discount_rate: float,
    lifetime: int,
    seed: int,
    threads: int,
    verbose: bool = False,
) -> tuple[tuple[float, float, float, float], dict[int, np.ndarray] | None, list[str]]:
    """Re-run the Stage 1 steps a scenario changes, inside a copy of the baseline Stage 1 directory.

    Returns Stage 2 upper bounds, resampled station wind speeds (or None) and notes.
    """
    s1_dir = run_cfg.stage1_dir
    notes_list: list[str] = []
    # 1. Stage 1 Wind (if perturbed)
    wind_speeds_override: dict[int, np.ndarray] | None = None
    if scen.wind_boot_q is not None:
        pool = (
            wind_pool
            if wind_pool is not None
            else build_wind_bootstrap_pool(base_cfg, ref_stage1_dir=src_s1)
        )
        wind_speeds_override = select_wind_bootstrap_quantile(pool, scen.wind_boot_q)

    if scen.needs_stage1_wind:
        if wind_speeds_override is None and not (s1_dir / "weibull_parameters_summary.csv").is_file():
            stage1_mod.fit_site_weibull(
                run_cfg,
                threads=threads,
                seed=seed,
                verbose=verbose,
                out_dir=s1_dir,
            )
        eff_fixed_design = scen.wind_fixed_design
        fixed_alternatives = []
        if eff_fixed_design is None and scen.wind_boot_q is not None:
            wt_base_json = s1_dir / "optimized_turbine.json"
            if wt_base_json.is_file():
                w_base = json.loads(wt_base_json.read_text(encoding="utf-8"))
                eff_fixed_design, *fixed_alternatives = (
                    (float(w["Best Radius (m)"]), float(w["Best Rated Power (kW)"]), float(w["Hub Height (m)"]))
                    for w in (w_base, *w_base.get("alternatives", []))
                )
        stage1_mod.optimize_site_turbine(
            run_cfg,
            threads=threads,
            seed=seed,
            discount_rate=discount_rate,
            lifetime=lifetime,
            verbose=verbose,
            loss_fraction=scen.wind_loss_fraction,
            use_empirical_hellmann=scen.wind_use_hellmann,
            use_empirical_hourly=scen.wind_use_empirical_hourly,
            wind_speeds_override=wind_speeds_override,
            fixed_design=eff_fixed_design,
            fixed_alternatives=fixed_alternatives,
            out_dir=s1_dir,
        )

    # 2. Stage 1 Solar (if perturbed)
    if scen.needs_stage1_solar:
        albedo = (
            float(scen.solar_albedo)
            if scen.solar_albedo is not None
            else 0.20
        )
        stage1_mod.evaluate_site_solar_unit(
            run_cfg,
            discount_rate=discount_rate,
            lifetime=lifetime,
            albedo=albedo,
            snow_albedo_freezing_only=scen.solar_albedo_freezing_only,
            snow_loss_frac=scen.solar_snow_loss_frac,
            annual_deg_rate=scen.solar_annual_deg_rate,
        )

    # 3. Stage 1 Geothermal (if perturbed)
    if scen.needs_stage1_geo:
        temp_shift_c = _resolve_geo_temp_shift(base_cfg, scen)
        fixed_geo_design: tuple[str, float, float] | None = None
        if scen.geo_fixed_target_temp_c is not None:
            plant = geo_mod.GeothermalPlantModel.from_site(
                base_cfg.geothermal,
                base_cfg.temp_data_dir / "monthly_mean_temp.csv",
                temp_shift_c=temp_shift_c,
            )
            target_depth = find_depth_for_temp(plant, scen.geo_fixed_target_temp_c)
            fixed_geo_design = (
                scen.geo_fixed_fluid or GETEM_FIXED_FLUID,
                target_depth,
                float(scen.geo_fixed_flow_kg_s or GETEM_HYDRO_FLOW_KG_S),
            )
        try:
            stage1_mod.optimize_site_geothermal(
                run_cfg,
                threads=threads,
                seed=seed,
                discount_rate=discount_rate,
                lifetime=lifetime,
                temp_shift_c=temp_shift_c,
                egs_mode=scen.geo_egs_mode,
                failed_well_mult=scen.geo_failed_well_mult,
                fixed_design=fixed_geo_design,
                verbose=verbose,
            )
        except stage1_mod.GeothermalInfeasibleError as exc:
            # Physically infeasible geothermal design (e.g., CS1 5.1 km GETEM 150 C where
            # parasitic pumping > ORC power, or extreme cold shift): fall back cleanly to 0 geo plants.
            # BrokenProcessPool / worker crashes propagate loudly instead of being silently swallowed.
            f_name = fixed_geo_design[0] if fixed_geo_design else GETEM_FIXED_FLUID
            d_val = fixed_geo_design[1] if fixed_geo_design else 0.0
            m_val = fixed_geo_design[2] if fixed_geo_design else 0.0
            write_infeasible_geo_placeholder(
                s1_dir,
                fluid=f_name,
                depth_m=d_val,
                flow_kg_s=m_val,
                reason=str(exc),
            )
            xu = (xu[0], xu[1], 0.0, xu[3])
            notes_list.append(f"Geothermal infeasible ({exc}); constrained n_geoplants=0")

    return xu, wind_speeds_override, notes_list
