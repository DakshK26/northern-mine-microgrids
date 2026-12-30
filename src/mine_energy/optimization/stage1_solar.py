"""PV yield from 13 years of hourly irradiance, and the unit and reference PV systems.

Files written to `site.stage1_dir`:
  - `irradiance_parameters_summary.csv` (monthly GHI, plane-of-array irradiance, temperature and yield per m^2)
  - `unit_panel.json` (1 m^2 reference used in system sizing and dispatch)
  - `big_panel.json` (100,000 m^2 reference)

Method:
  - Hourly Erbs (1982) decomposition and Hay-Davies (1980) transposition at the south-facing tilt with
    the highest annual yield. Months without irradiance give exactly 0 kWh.
  - Utility-scale PV CAPEX ($1.16/Wdc -> $1.243/Wdc 2024 USD) and fixed O&M
    ($16.58/kWdc-yr -> $17.77/kWdc-yr) both from Ramasamy et al. (2023, NREL/TP-7A40-87303).

Primary Sources:
  - Irradiance datasets: CWEEDS 2011 (CS1 Eureka) & NASA POWER 2005-2017 (CS2 Mayo, CS3 Fort Smith)
  - Solar geometry, POA transposition, PV cell temp, PERC efficiency, CAPEX/O&M & LCA:
    see `mine_energy.models.solar`
"""

from __future__ import annotations

import json
from typing import Any

import pandas as pd

from mine_energy.config import SiteConfig
from mine_energy.economics import (
    DEFAULT_DISCOUNT_RATE,
    DEFAULT_LIFETIME_YEARS,
    MONTH_ABBR,
    calculate_lcoe,
)
from mine_energy.models import solar as solar_mod

# ===========================================================================
# 1. Monthly plane-of-array summary
# ===========================================================================


def _build_monthly_summary(
    site: SiteConfig,
    *,
    albedo: float = solar_mod.DEFAULT_ALBEDO,
    snow_albedo_freezing_only: bool = False,
    snow_loss_frac: float = 0.0,
    annual_deg_rate: float = 0.0,
    lifetime: int = DEFAULT_LIFETIME_YEARS,
) -> tuple[int, pd.DataFrame, pd.DataFrame]:
    """Load multi-year hourly GHI, optimize fixed south tilt, and return (tilt, hourly_df, summary_df)."""
    hourly_df = solar_mod.load_site_hourly_irradiance(site)
    hourly_temps = solar_mod.load_hourly_temps(site.temp_data_dir)
    opt_tilt = solar_mod.find_optimal_fixed_tilt(
        hourly_df,
        site.latitude,
        hourly_temps,
        azimuth_deg=solar_mod.DEFAULT_AZIMUTH_DEG,
        albedo=albedo,
        snow_albedo_freezing_only=snow_albedo_freezing_only,
    )
    _, _, summary_df = solar_mod.calc_empirical_pv_yield(
        hourly_df,
        site.latitude,
        1.0,
        hourly_temps,
        tilt_deg=float(opt_tilt),
        azimuth_deg=solar_mod.DEFAULT_AZIMUTH_DEG,
        albedo=albedo,
        snow_albedo_freezing_only=snow_albedo_freezing_only,
        snow_loss_frac=snow_loss_frac,
        annual_deg_rate=annual_deg_rate,
        lifetime_years=lifetime,
    )
    summary_df = summary_df.rename(columns={"Monthly Yield (kWh/1m2)": "Monthly Yield (kWh/m2)"})
    summary_df["Optimal Tilt (deg)"] = int(opt_tilt)
    return int(opt_tilt), hourly_df, summary_df


# ===========================================================================
# 2. Unit (1 m^2) & Utility-Scale (100,000 m^2) Fixed-Tilt Empirical PV Eval
# ===========================================================================


def evaluate_site_solar_unit(
    site: SiteConfig,
    *,
    reference_big_area_m2: float = 100_000.0,
    discount_rate: float = DEFAULT_DISCOUNT_RATE,
    lifetime: int = DEFAULT_LIFETIME_YEARS,
    albedo: float = solar_mod.DEFAULT_ALBEDO,
    snow_albedo_freezing_only: bool = False,
    snow_loss_frac: float = 0.0,
    annual_deg_rate: float = 0.0,
    capex_mult: float = 1.0,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Evaluate 1 m^2 (`unit_panel.json`) and 100,000 m^2 (`big_panel.json`) PV systems."""
    site.stage1_dir.mkdir(parents=True, exist_ok=True)
    hourly_temps = solar_mod.load_hourly_temps(site.temp_data_dir)
    opt_tilt, hourly_df, summary_df = _build_monthly_summary(
        site,
        albedo=albedo,
        snow_albedo_freezing_only=snow_albedo_freezing_only,
        snow_loss_frac=snow_loss_frac,
        annual_deg_rate=annual_deg_rate,
        lifetime=lifetime,
    )
    summary_df.to_csv(site.stage1_dir / "irradiance_parameters_summary.csv", index=False)
    deg_factor = solar_mod.levelized_degradation_factor(annual_deg_rate, lifetime_years=lifetime)
    mo_alb = solar_mod.monthly_albedo_array(
        hourly_temps,
        albedo=albedo,
        snow_albedo_freezing_only=snow_albedo_freezing_only,
    )

    def _build_panel_dict(area: float) -> dict[str, Any]:
        annual_kwh, monthly_num, _ = solar_mod.calc_empirical_pv_yield(
            hourly_df,
            site.latitude,
            area,
            hourly_temps,
            tilt_deg=float(opt_tilt),
            azimuth_deg=solar_mod.DEFAULT_AZIMUTH_DEG,
            albedo=albedo,
            snow_albedo_freezing_only=snow_albedo_freezing_only,
            snow_loss_frac=snow_loss_frac,
            annual_deg_rate=annual_deg_rate,
            lifetime_years=lifetime,
        )
        monthly_named = {MONTH_ABBR[m]: float(monthly_num[m]) for m in range(1, 13)}
        capex_usd = solar_mod.solar_capex(area) * float(capex_mult)
        om_usd = solar_mod.solar_om_cost(area)
        lcoe_val = calculate_lcoe(capex_usd, om_usd, annual_kwh, discount_rate=discount_rate, lifetime=lifetime)
        intensity = solar_mod.pv_intensity_g_per_kwh(annual_kwh, area, lifetime_years=float(lifetime))
        return {
            "Ideal Area (m2)": float(area),
            "Optimal Tilt (deg)": int(opt_tilt),
            "Azimuth (deg)": float(solar_mod.DEFAULT_AZIMUTH_DEG),
            "Ground Albedo": float(albedo),
            "Snow Albedo Freezing Months Only": bool(snow_albedo_freezing_only),
            "Monthly Albedo": [round(float(v), 4) for v in mo_alb],
            "Snow Loss Fraction": float(snow_loss_frac),
            "Annual Degradation Rate": float(annual_deg_rate),
            "Levelized Degradation Factor": float(deg_factor),
            "Transposition Model": "Erbs (1982) + Hay-Davies (1980)",
            "Resource Method": "Direct multi-year empirical hourly POA (no KDE)",
            "Levelized Cost of Energy (USD/kWh)": lcoe_val,
            "Annual Energy Output (kWh)": annual_kwh,
            "Monthly Energy Output (kWh)": monthly_named,
            "Annual O&M Cost (USD/year)": om_usd,
            "Integration Error (kWh)": 0.0,
            "Initial Capital Cost (USD)": capex_usd,
            "Emissions Intensity (g CO2e/kWh)": intensity,
        }

    unit_payload = _build_panel_dict(1.0)
    big_payload = _build_panel_dict(reference_big_area_m2)

    (site.stage1_dir / "unit_panel.json").write_text(json.dumps(unit_payload, indent=2) + "\n", encoding="utf-8")
    (site.stage1_dir / "big_panel.json").write_text(json.dumps(big_payload, indent=2) + "\n", encoding="utf-8")
    return unit_payload, big_payload
