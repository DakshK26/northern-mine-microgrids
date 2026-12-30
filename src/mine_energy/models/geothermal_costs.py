"""GETEM 2016 / GEOPHIRES v2.0 equipment costing, O&M labor, and Lacirignola + Xie LCA models.

Primary Sources:
  - Mines (2016) GETEM User Manual (INL/EXT-16-38751):
    Table 9 (p. 29), App. A7 (pp. 71-72), App. A8 (pp. 78, 83), App. A10 (pp. 100-102),
    App. A11 Binary Component Costs & Installation Multiplier (pp. 125-130)
  - Beckers & McCabe (2019) GEOPHIRES v2.0: https://doi.org/10.1186/s40517-019-0119-6
  - Akindipe & Witter (2025, NREL/CP-5700-92793) well drilling dataset (`data/Geothermal_Well_Costs_2025.csv`)
  - Lacirignola et al. (2014) plant LCA: https://doi.org/10.1186/s40517-014-0008-y
  - Xie et al. (2025/2026) working-fluid leakage: https://doi.org/10.1115/1.4069563
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd

from mine_energy.config import SHARED_DATA_DIR
from mine_energy.models.geothermal_constants import (
    AVG_DIAM_M,
    AVG_DIST_M,
    CASING_COST_PER_FT,
    FLUID_ANNUAL_LEAK_RATE,
    FLUID_CHARGE_PER_KW,
    FLUID_EOL_LOSS_FRAC,
    FLUID_GWP_100,
    FLUID_USD_PER_KG,
    HP_PER_KW,
    INDIRECT_COST_FACTOR,
    LCA_A1,
    LCA_A2,
    LCA_A3,
    LCA_A4,
    LCA_A5,
    LCA_DIESEL_MJ_PER_M,
    LCA_SF,
    PPI_CONSTR_LABOR_2002_TO_2024,
    PPI_HEX_2002_TO_2024,
    PPI_PROC_2002_TO_2024,
    PPI_PUMP_2001_TO_2024,
    PPI_PUMP_2002_TO_2024,
    PPI_STEEL_2002_TO_2024,
    PPI_TG_MULTIPLIER,
    PUMP_INSTALL_PER_FT,
    PUMP_WORKOVER_RATE,
    STEEL_2001_TO_2024,
)

# ---------------------------------------------------------------------------
# 1. Well Drilling CAPEX Quadratic Curve Fit (Akindipe & Witter, 2025, NREL/CP-5700-92793)
# ---------------------------------------------------------------------------


def fit_drilling_cost_quadratic(csv_path: Path | None = None) -> tuple[float, float, float]:
    """Fit quadratic well drilling cost curve (2024 MUSD vs. depth_m)."""
    path = csv_path or (SHARED_DATA_DIR / "Geothermal_Well_Costs_2025.csv")
    df = pd.read_csv(path, usecols=["Depth_m", "Cost_2024_MUSD"])
    a, b, c = np.polyfit(df["Depth_m"].to_numpy(dtype=float), df["Cost_2024_MUSD"].to_numpy(dtype=float), 2)
    return float(a), float(b), float(c)


def predict_well_drilling_musd(depth_m: float, coeffs: tuple[float, float, float]) -> float:
    """Evaluate single-well drilling cost (2024 MUSD) at `depth_m`."""
    a, b, c = coeffs
    return float(a * (depth_m**2) + b * depth_m + c)


# ---------------------------------------------------------------------------
# 2. Field Gathering System & Downhole/Surface Brine Pumps
# Sources: GETEM User Manual Table 9 (p. 29), App. A7 (pp. 71-72), pp. 78, 83, 102
# ---------------------------------------------------------------------------


def surface_piping_cost(diameter_m: float, distance_m: float = AVG_DIST_M) -> float:
    """GETEM App. A7 (pp. 71-72) insulated surface piping cost per well (2024 USD)."""
    d_in = float(diameter_m) * 39.3701
    cost_ft_2001 = 0.4249 * d_in**2 - 0.0472 * d_in + 40.863
    return float(cost_ft_2001 * STEEL_2001_TO_2024 * (float(distance_m) / 0.3048))


def prod_pump_column_and_install_cost(pump_setting_depth_m: float) -> float:
    """Production well downhole pump column casing ($44.75/ft) & installation (GETEM Table 9 p. 29)."""
    if pump_setting_depth_m <= 0.0:
        return 0.0
    depth_ft = float(pump_setting_depth_m) * 3.28084
    return float(
        CASING_COST_PER_FT * depth_ft
        + PUMP_INSTALL_PER_FT * depth_ft
        + PUMP_WORKOVER_RATE * max(1.0, depth_ft / 1000.0)
    )


def prod_and_inj_pump_equipment_cost(
    breakdown: dict | None,
    *,
    n_prod_wells: int = 1,
) -> float:
    """Installed downhole production pump(s) & centralized injection pump(s) (GETEM pp. 78, 83)."""
    if breakdown is None:
        return 0.0

    prod_hp = max(float(breakdown.get("Prod_pump_kW", 0.0)), 0.0) * HP_PER_KW
    if prod_hp <= 0.0 or n_prod_wells <= 0:
        prod_cost = 0.0
    else:
        hp_per_prod = prod_hp / float(n_prod_wells)
        prod_each = (1750.0 * (hp_per_prod**0.7) + 5750.0 * (hp_per_prod**0.2)) * PPI_PUMP_2001_TO_2024
        prod_cost = float(n_prod_wells) * prod_each

    inj_hp = max(float(breakdown.get("Inj_pump_kW", 0.0)), 0.0) * HP_PER_KW
    n_inj_pumps = int(math.ceil(inj_hp / 2000.0)) if inj_hp > 0.0 else 0
    if n_inj_pumps == 0:
        inj_cost = 0.0
    else:
        hp_each = inj_hp / float(n_inj_pumps)
        inj_cost = (
            float(n_inj_pumps) * (1750.0 * (hp_each**0.7)) * (3.0 * (hp_each**-0.11)) * PPI_PUMP_2001_TO_2024
        )
    return float(prod_cost + inj_cost)


def well_capex(
    pump_setting_depth_m: float,
    diameter_m: float = AVG_DIAM_M,
    distance_m: float = AVG_DIST_M,
    n_wells: int = 2,
    n_prod_wells: int = 1,
    breakdown: dict | None = None,
) -> float:
    """Field gathering system CAPEX (piping, prod pump column/install, brine pumps + 12% indirects)."""
    piping_total = float(n_wells) * surface_piping_cost(diameter_m, distance_m)
    pump_col_total = float(n_prod_wells) * prod_pump_column_and_install_cost(pump_setting_depth_m)
    pump_equip_total = prod_and_inj_pump_equipment_cost(breakdown, n_prod_wells=n_prod_wells)
    return float((piping_total + pump_col_total + pump_equip_total) * (1.0 + INDIRECT_COST_FACTOR))


# ---------------------------------------------------------------------------
# 3. Binary ORC Surface Plant CAPEX (GETEM 2016 pp. 125-130)
# ---------------------------------------------------------------------------


def orc_surface_capex(net_plant_kw: float, meta: dict, breakdown: dict) -> float:
    """GETEM 2016 verbatim binary ORC surface plant CAPEX (2024 USD).

    Evaluates 10 MW_net base equipment correlations (2002$), scales each component per GETEM
    pp. 125-127 to `net_plant_kw` (`P_ORC_kW = P_gen_gross - P_wf_pump - P_ACC`, exclusive of brine well pumps),
    escalates via BLS PPIs/CEPCI, applies GETEM pp. 129-130 installation multiplier (~2.8x with MCCA),
    and adds the Xie et al. (2025/2026) 2 kg/kW working-fluid initial charge.
    """
    s = float(net_plant_kw)
    gross = float(breakdown["P_gross_kW"])
    t_gf = float(meta["T_brine_in_K"] - 273.15)
    eta_ii = float(meta.get("eta_second_law_ref_10c", meta["eta_second_law"]))

    if s <= 0.0 or gross <= 0.0 or not math.isfinite(eta_ii) or not (0.0 < eta_ii < 1.0):
        raise ValueError(f"Invalid ORC sizing inputs: net_plant_kw={s}, gross={gross}, eta_ii={eta_ii}")

    # 1) Turbine-generator evaluated on GETEM 10 MW_net base, then size-scaled (p. 125)
    p_net_10 = 10_000.0
    gross_10 = p_net_10 * (gross / s)
    turb_cap = 11_186.0  # 15,000 hp binary turbine size cap
    g_exp = min(gross_10, turb_cap)
    size_ratio = 1.0 if gross_10 <= turb_cap else (gross_10 / turb_cap)
    c10_tg_2002 = 7400.0 * (g_exp**0.6) / p_net_10 * size_ratio + 1800.0 * (gross_10**0.67) / p_net_10
    tsf = 1.0 if s >= 10_000.0 else (-2.0218e-6 * t_gf**2 + 3.58909e-4 * t_gf + 0.6642)
    tg_2002 = ((s / 10_000.0) ** tsf) * (10_000.0 * c10_tg_2002)
    tg_2024 = tg_2002 * PPI_TG_MULTIPLIER

    # 2) Working-fluid pump (p. 127; fixes -0.00001977 -> -0.0001977)
    wfp1 = 0.0006714 * t_gf**2 - 0.25379 * t_gf + 32.06071
    wfp2 = -0.0001977 * t_gf**2 + 0.0559291 * t_gf - 0.3329714
    wfpsf = 3.872e-7 * t_gf**3 - 0.00019008 * t_gf**2 + 0.029802 * t_gf - 0.7779
    wfp_2002 = ((s / 10_000.0) ** wfpsf) * (10_000.0 * wfp1 * math.exp(wfp2 * eta_ii))
    wfp_2024 = wfp_2002 * PPI_PUMP_2002_TO_2024

    # 3) Air-cooled condenser (p. 126; exponential AC1 & AC2, no size scaling per GETEM)
    ac0 = 11_568_490.0 * (t_gf**-2.35092) + 47.0
    ac1 = math.exp(5.65748e-6 * t_gf**3 - 0.001200635 * t_gf**2 + 0.005950211 * t_gf + 15.52712)
    ac2 = math.exp(-2.54939e-7 * t_gf**3 + 0.000277465 * t_gf**2 - 0.05107826 * t_gf + 3.584261)
    acc_2002 = (ac1 * (eta_ii**ac2) + ac0) * s
    acc_2024 = acc_2002 * PPI_HEX_2002_TO_2024

    # 4) Geothermal heat exchanger (p. 126; fixes transposed exponent -3.8105414)
    ghx1 = 2_163_827_753.0 * (t_gf**-3.8105414) + 5.95
    ghx2 = 4.24462e-6 * t_gf**3 - 0.002356472 * t_gf**2 + 0.4275955 * t_gf - 22.09917
    ghxsf = 2.0145e-6 * t_gf**2 - 0.000760473 * t_gf + 1.01216
    ghx_2002 = ((s / 10_000.0) ** ghxsf) * (10_000.0 * ghx1 * math.exp(ghx2 * eta_ii))
    ghx_2024 = ghx_2002 * PPI_HEX_2002_TO_2024

    # 5) GETEM binary installation multiplier with MCCA (pp. 129-130)
    eq_2002 = tg_2002 + wfp_2002 + acc_2002 + ghx_2002
    eq_2024 = tg_2024 + wfp_2024 + acc_2024 + ghx_2024
    mcca = eq_2024 / eq_2002

    total_materials_mult = 1.0 + (0.22 * PPI_STEEL_2002_TO_2024 + 0.48 * PPI_PROC_2002_TO_2024) / mcca
    labor_mult = 0.27 * (PPI_CONSTR_LABOR_2002_TO_2024 / mcca) * (1.0 + 0.45)
    other_constr_mult = 0.25 * (PPI_PROC_2002_TO_2024 / mcca)
    direct_constr_mult = labor_mult + (total_materials_mult + other_constr_mult) * (1.0 + 0.06 + 0.05)
    install_mult = direct_constr_mult * (1.0 + INDIRECT_COST_FACTOR)
    installed_plant = install_mult * eq_2024

    # 6) Initial working-fluid inventory cost (2 kg/kW_gross; Xie et al., 2025/2026)
    fluid_charge = gross * FLUID_CHARGE_PER_KW * float(FLUID_USD_PER_KG[str(meta["fluid"])])
    return float(installed_plant + fluid_charge)


# ---------------------------------------------------------------------------
# 4. Operations & Maintenance Staffing Labor (GETEM 2016 App. A10 pp. 100-101)
# ---------------------------------------------------------------------------


def labor_costs(power_mw: float) -> float:
    """Annual plant & wellfield staffing cost (2024 USD/yr) per GETEM App. A10 & Job Bank Canada.

    Sources:
      - Staffing equations (8,760 h/yr 24/7 operators; 2,000 h/yr maint/tech; 1.8x burden):
        Mines (2016, INL/EXT-16-38751, pp. 100-101)
      - Median Canadian hourly wages (CAD/hr): Job Bank Canada
        https://www.jobbank.gc.ca/marketreport/wages-occupation/26866/ca
      - 2024 CAD/USD annual average exchange rate (1.3698): Bank of Canada
        https://www.bankofcanada.ca/rates/exchange/annual-average-exchange-rates
    """
    if power_mw <= 0.0:
        raise ValueError("power_mw must be positive")
    p = float(power_mw)
    cad_to_usd = 1.0 / 1.3698
    operators_cad = 0.25 * (p**0.525) * 8760.0 * 45.0
    maint_cad = 0.15 * (p**0.65) * 2000.0 * (35.0 + 41.0 + 23.0)
    tech_cad = 0.075 * (p**0.65) * 2000.0 * (66.5 + 66.5 + 25.0)
    return float((operators_cad + maint_cad + tech_cad) * 1.8 * cad_to_usd)


# ---------------------------------------------------------------------------
# 5. Lifecycle GHG Emissions (Lacirignola et al., 2014 + Xie et al., 2025/2026)
# ---------------------------------------------------------------------------


def working_fluid_fugitive_g_per_kwh(
    fluid: str,
    p_gross_kw: float,
    lifetime_yr: float,
    annual_kwh: float,
) -> float:
    """Fugitive & end-of-life working-fluid CO2e intensity (g CO2e/kWh) per Xie et al. (2025/2026)."""
    gwp = float(FLUID_GWP_100[fluid])
    m_ch_kg = float(p_gross_kw) * FLUID_CHARGE_PER_KW
    wf_g = m_ch_kg * (FLUID_ANNUAL_LEAK_RATE * float(lifetime_yr) + FLUID_EOL_LOSS_FRAC) * gwp * 1000.0
    return float(wf_g / (float(lifetime_yr) * float(annual_kwh)))


def egs_intensity_g_per_kwh(
    depth_m: float,
    lifetime_yr: float,
    m_dot_kg_s: float,
    p_orc_kw: float,
    annual_kwh: float,
    *,
    n_wells: float = 2.0,
    n_stim_wells: float | None = None,
    fluid: str | None = None,
    p_gross_kw: float | None = None,
    lca_sf: float = LCA_SF,
) -> float:
    """Lacirignola et al. (2014) geothermal LCA + optional Xie et al. (2025/2026) fluid leakage (g CO2e/kWh)."""
    stim_count = float(n_wells) if n_stim_wells is None else float(n_stim_wells)
    num_g = (
        float(depth_m) * float(n_wells) * (LCA_A1 + LCA_A2 * LCA_DIESEL_MJ_PER_M)
        + float(lifetime_yr) * float(m_dot_kg_s) * LCA_A3
        + float(p_orc_kw) * float(lifetime_yr) * LCA_A4
        + stim_count * float(lca_sf) * LCA_A5
    )
    if fluid is not None:
        gwp = float(FLUID_GWP_100[fluid])
        m_ch_kg = float(p_gross_kw if p_gross_kw is not None else p_orc_kw) * FLUID_CHARGE_PER_KW
        num_g += m_ch_kg * (FLUID_ANNUAL_LEAK_RATE * float(lifetime_yr) + FLUID_EOL_LOSS_FRAC) * gwp * 1000.0
    return float(num_g / (float(lifetime_yr) * float(annual_kwh)))
