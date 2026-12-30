"""Constants, physical parameters, PPI escalation indices, and LCA factors for the geothermal ORC model.

Drilling costs and resource uncertainty:
  - The well drilling curve (`Geothermal_Well_Costs_2025.csv`, Akindipe & Witter, 2025, NREL/CP-5700-92793)
    represents a Lower-48 / Western Canadian Sedimentary Basin benchmark. Grasby et al. (2012, GSC OF 6914),
    Majorowicz & Grasby (2014), Miranda et al. (2021), Kolker et al. (2022), Lukawski et al. (2014/2016),
    Lowry et al. (2017), and EIA (2016) give no empirical Arctic/Northern Canada deep-geothermal drilling
    multiplier. The sensitivity cases vary geothermal capital cost instead.
  - The CS2 Mayo temperature-depth RMSE (~12 degC) comes from 25-50 degC digitized isotherm steps
    in GSC Open File 6167.
"""

from __future__ import annotations

import CoolProp.CoolProp as CP

# ---------------------------------------------------------------------------
# 1. Brine Hydraulics, Reference States & Pumping Constants
# Sources:
#   - GEOPHIRES v2.0 / GETEM framework (no well-test baseline):
#     Beckers & McCabe (2019): https://doi.org/10.1186/s40517-019-0119-6
#     Mines (2016) GETEM User Manual (INL/EXT-16-38751):
#     https://workingincaes.inl.gov/SiteAssets/CAES%20Files/FORGE/inl_ext-16-38751%20GETEM%20User%20Manual%20Final.pdf
#   - Hydrothermal assumption (most common commercial binary resource):
#     https://www.irena.org/-/media/Files/IRENA/Agency/Publication/2017/Aug/IRENA_Geothermal_Power_2017.pdf
#   - CoolProp fluid property API:
#     https://coolprop.org/coolprop/HighLevelAPI.html
#     https://coolprop.org/fluid_properties/PurePseudoPure.html
# ---------------------------------------------------------------------------

G: float = 9.80665
PA_PER_BAR: float = 1e5
P_ATM: float = 101_325.0
P_REF: float = 1.0e6  # 10 bar minimum reference pressure for subcooled brine lookups
T_COL_K: float = 273.16  # ~0 C conservative near-surface column (maximizes density)
RHO_WATER_0C_1ATM_KG_M3: float = float(CP.PropsSI("D", "T", T_COL_K, "P", P_ATM, "Water"))

# GETEM dead-state water properties for resource exergy & Second Law efficiency eta_II (10 C, 1 atm; GETEM pp. 91, 121)
T_DEAD_STATE_K: float = 283.15
H0_WATER_10C_1ATM: float = float(CP.PropsSI("H", "T", T_DEAD_STATE_K, "P", P_ATM, "Water"))
S0_WATER_10C_1ATM: float = float(CP.PropsSI("S", "T", T_DEAD_STATE_K, "P", P_ATM, "Water"))

# Production wellhead excess pressure above water saturation pressure (50 psi = 344.738 kPa)
# Prevents flashing in production wellhead & binary heat exchangers.
# Sources: Beckers & McCabe (2019, p. 10) https://doi.org/10.1186/s40517-019-0119-6;
#          Mines (2016, INL/EXT-16-38751, Table 9 p. 29 & p. 76)
PROD_WELLHEAD_EXCESS_PA: float = 344_738.0

# Binary heat exchanger brine-side pressure drop (40 psi = 275.790 kPa; GETEM Table 9 / p. 76)
HX_PRESSURE_DROP_PA: float = 40.0 * 6894.757293168

# Steel pipe velocity cap: 8 ft/s (~2.44 m/s), upper end of 4-8 ft/s HVAC/steel pipe guideline
# Source: ONICON Velocity-to-GPM Conversions:
#   https://pdf4pro.com/view/velocity-to-gpm-conversions-onicon-s-precise-amp-3376d9.html
V_CAP_M_S: float = 2.44

# NREL Earthshot baseline productivity / injectivity indices (kg/s per bar, Table A-1)
# Source: Augustine et al. (2023, NREL/TP-5700-84822) https://docs.nrel.gov/docs/fy23osti/84822.pdf
DEFAULT_PI_KG_S_PER_BAR: float = 38.1
DEFAULT_II_KG_S_PER_BAR: float = 70.0

# Commercial steel absolute roughness (0.045 mm, Table 2.2; doubled in friction_head for corrosion)
# Sources:
#   https://www.sciencedirect.com/science/article/pii/B9780323991186000150
#   https://www.engineeringtoolbox.com/surface-roughness-pipes-d_278.html
DEFAULT_ROUGHNESS_M: float = 4.5e-5

# Brine production/injection pump efficiency (67.5% = 75% pump * 90% driver; GETEM Table 9 p. 29, p. 78)
# Source: https://workingincaes.inl.gov/SiteAssets/CAES%20Files/FORGE/inl_ext-16-38751%20GETEM%20User%20Manual%20Final.pdf
BRINE_PUMP_ETA: float = 0.675

# Maximum single-well hydrothermal binary flow rate (kg/s)
# Post-2010 Nevada Division of Minerals empirical binary mode ~2,500 gpm at 175 C:
#   2500 gal/min * 3.785411784e-3 m^3/gal / 60 s/min * 892.28 kg/m^3 = 140.74 kg/s -> capped at 140 kg/s.
# Within modern Ormat OPP lineshaft (up to 5,300 gpm; Canning et al. 2025, GRC Trans. 49) & high-temp ESP
# (1,600-4,600 gpm; Mattie et al. 2019, GRC Trans. 43) hardware limits. For comparison: 110 kg/s
# (GETEM Table 10 / GeoVision 2019 / ATB 2024) and 125 kg/s (NREL Earthshot NREL/TP-5700-84822).
# Source: Mines (2016, INL/EXT-16-38751, Appendix B1 p. 156 & Fig. B-4)
MAX_SINGLE_WELL_FLOW_KG_S: float = 140.0

# Maximum lineshaft production pump setting depth (2,000 ft = 610 m; GETEM pp. 85, 145)
LINESHAFT_MAX_DEPTH_M: float = 610.0

# ---------------------------------------------------------------------------
# 1b. Verbatim GETEM 2016 Enhanced Geothermal Systems (EGS) Sensitivity Defaults
# Source: Mines (2016), GETEM User Manual (INL/EXT-16-38751), Tables 8-10 (pp. 26-30),
#   App. A5 (pp. 61-65), App. A10 (p. 103 / PDF p. 120):
#   - 2:1 prod:inj well flow ratio (0.5 -> 2 production wells + 1 stimulated injection well triplet)
#   - Production well flow cap = 40 kg/s (Table 10 p. 30)
#   - Well-to-plant gathering distance = 500 m (Table 9 p. 29)
#   - Drilling success rate (DSR) = 90%, stimulation success rate (SSR) = 75% (Table 8 pp. 26-27)
#   - Injection well stimulation = $2.5M (2012 USD) per stimulated well, escalated via Oil & Gas Support PPI
#   - Extended EGS well testing = $500K (2012 USD), escalated via Oil & Gas Support PPI
#   - Subsurface water loss = 5% of injected flow -> makeup water O&M $300/acre-ft (Table 10, p. 103: no PPI)
# ---------------------------------------------------------------------------

EGS_N_PROD_WELLS: int = 2
EGS_N_INJ_WELLS: int = 1
EGS_MAX_PROD_FLOW_KG_S: float = 40.0
EGS_AVG_DIST_M: float = 500.0
EGS_DRILL_SUCCESS_RATE: float = 0.90
EGS_STIM_SUCCESS_RATE: float = 0.75
EGS_SUBSURFACE_LOSS_FRAC: float = 0.05
EGS_STIM_COST_2012_USD: float = 2_500_000.0
EGS_WELL_TEST_2012_USD: float = 500_000.0
EGS_MAKEUP_WATER_USD_PER_ACRE_FT: float = 300.0
M3_PER_ACRE_FT: float = 1233.48183754752

# ---------------------------------------------------------------------------
# 2. Subcritical ORC Thermodynamic Margins, Efficiencies & Fluid Pool
# ---------------------------------------------------------------------------

# Pinch margins (MDPI Energies 2025): https://www.mdpi.com/1996-1073/18/11/2954
# Evaporator internal bubble-point pinch:
#   DiPippo (2016) Ch. 8 Sec. 8.2 & 8.5 (ISBN 978-0-08-100879-9);
#   Astolfi et al. (2014) https://doi.org/10.1016/j.energy.2013.11.056;
#   Walraven et al. (2013) https://doi.org/10.1016/j.enconman.2012.10.003
DEFAULT_DT_PINCH_EVAP: float = 12.5  # K evaporator pinch (enforced at bubble point & brine exit)

# Condenser approach (11-14 K range; taking 12.5 K midpoint):
#   https://www.sciencedirect.com/science/article/pii/S0360132304002562#bib9
DEFAULT_DT_PINCH_COND: float = 12.5  # K

# Turbine inlet superheat:
#   - Dry/isentropic fluids (minimal superheat, 5 K safety margin):
#     https://www.mdpi.com/2071-1050/9/11/1974
#   - Wet/near-wet fluids (R134a, R1234yf, Propane; 10 K, p. 5):
#     https://www.sciencedirect.com/science/article/pii/S2666202723001428?via%3Dihub
DEFAULT_DT_SUPERHEAT: float = 5.0  # K
WET_DT_SUPERHEAT: float = 10.0  # K

# Stay >= 5 K below Tcrit to avoid long near-critical superheating sections:
#   https://www.sciencedirect.com/science/article/pii/S0360544213008839?via%3Dihub
DEFAULT_DT_CRIT: float = 5.0  # K
DEFAULT_DT_WINDOW: float = 3.0  # K design setback below theoretical T3 ceiling

# Minimum turbine outlet vapor quality (x4 >= 0.91):
#   https://link.springer.com/article/10.1007/s40095-017-0234-8
DEFAULT_X4_MIN: float = 0.91

# Brine specific heat capacity (4.2 kJ/(kg-K), conservative from Fig. 4 across salinities/temps):
#   https://web.mit.edu/lienhard/www/papers/journal/Thermophysical_properties_of_seawater-DWT-16-354-2010.pdf
#   https://www.engineeringtoolbox.com/specific-heat-capacity-water-d_660.html
CP_BRINE_KJ_PER_KG_K: float = 4.2

# Pump & turbine isentropic efficiencies (Table 1):
#   https://www.sciencedirect.com/science/article/pii/S1359431116310237
ETA_PUMP: float = 0.70
ETA_TURBINE: float = 0.80

# Generator electrical efficiency (98.5%, 200 kW plant benchmark):
#   https://www.sciencedirect.com/science/article/pii/S0306261916313204
ETA_GEN: float = 0.985

MIN_PRESSURE_RATIO: float = 1.2

# Heat-exchanger 10% overdesign planning margin:
#   https://www.sciencedirect.com/science/article/pii/S2214157X17300667#t0005
# Air-cooled condenser (ACC) parasitic power & air rise:
#   - 0.15 kW per (kg/s) air: https://www.sciencedirect.com/science/article/pii/S0306261914001196
#   - Air delta-T = 11 K (midpoint of 5-17 K): https://www.mdpi.com/1996-1073/9/5/335
#   - Dry air cp = 1.005 kJ/(kg-K): https://www.engineeringtoolbox.com/air-properties-d_156.html
ACC_KW_PER_KG_AIR: float = 0.15
ACC_DT_AIR_K: float = 11.0
CP_AIR_KJ_PER_KG_K: float = 1.005

# Minimum condenser pressure >= 1 bar (atmospheric; avoids sub-atmospheric air ingress):
#   INL report: https://inldigitallibrary.inl.gov/sites/sti/sti/4783048.pdf
#   Review:     https://www.sciencedirect.com/science/article/pii/S1364032113000592
P1_MIN_BAR: float = 1.0
MAX_FRAC_OF_PCRIT: float = 0.98  # Stay subcritical below Pcrit

# Working-fluid pump minimum continuous stable flow (turndown = 0.14; Q_min=19.81 / Q_rated=150):
#   Nikkiso datasheet: https://www.pumpworld.com/assets/nikkisoansicannonsealcannedmotorpumpAA8datasheet.pdf
#   MCSF explainer:    https://empoweringpumps.com/theory-bites-minimum-continuous-stable-flow/
# Geothermal capacity factor (95%):
#   NREL: https://docs.nrel.gov/docs/fy19osti/71793.pdf
#   GETEM Appendix A1 pp. 39-42
OPERATIONAL_FRACTION: float = 0.95

# Candidate binary ORC working fluids (10 fluids).
# Benzene & Toluene excluded: Benzene is a Group 1 carcinogen with a +5.5 C
# freezing point (inoperable in Arctic air-cooled condensers) and no authoritative GWP100; Toluene
# lacks an IPCC AR6 direct GWP100 and yields <15% of leading-fluid output under bubble-point pinch.
COMMON_FLUIDS: tuple[str, ...] = (
    "R134a",
    "R245fa",
    "R1233zd(E)",
    "R1234ze(E)",
    "R1234yf",
    "Butane",
    "Isobutane",
    "Pentane",
    "Cyclopentane",
    "Propane",
)
WET_NEARWET_FLUIDS: frozenset[str] = frozenset({"R134a", "R1234yf", "Propane"})

# ---------------------------------------------------------------------------
# 3. Wellbore Ramey Heat-Transfer Constants (OpenGeoSys / Diersch 2011)
# Sources:
#   - OpenGeoSys borehole heat-transport benchmark:
#     https://www.opengeosys.org/docs/benchmarks/heat-transport-bhe/pipe_flow_ebhe
#   - Neat oil-well cement conductivity (1.3 W/m-K):
#     https://pangea.stanford.edu/ERE/db/GeoConf/papers/SGW/2024/Abid.pdf
#   - Carbon steel 4130 pipe conductivity (42 W/m-K):
#     https://thermtest.com/thermal-conductivity-testing-of-metals-at-temperatures-up-to-200-oc
#   - Sandstone bulk density (2.5 g/cm^3) & cp (0.79 kJ/kg-K = 790 J/kg-K, Table 12):
#     https://pubs.usgs.gov/of/1988/0441/report.pdf
#   - Casing (~9 mm) + cement sheath (~20 mm) ~ 30 mm:
#     https://www.slb.com/resource-library/book/well-cementing
#   - Well geometry (12-1/4 in hole cased with 9-5/8 in GETEM default wall):
#     https://wiki.aapg.org/Drilling_a_well
# ---------------------------------------------------------------------------

TIME_FLOW_S: float = 365.0 * 24.0 * 3600.0  # 1-year reference flow time (GETEM p. 86 / OGS)
K_GROUT: float = 1.3  # W/(m-K) neat oil-well cement (Abid 2024)
K_PIPE: float = 42.0  # W/(m-K) 4130 carbon steel
ROCK_DENSITY: float = 2500.0  # kg/m^3 sandstone mid-range (USGS OF 88-441)
ROCK_CP_J_KG_K: float = 790.0  # J/(kg-K) sandstone Table 12 (USGS OF 88-441)
EXTRA_SHEATH_M: float = 0.03  # ~9 mm casing + ~20 mm cement sheath (SLB)
WALL_THICKNESS_M: float = 0.010033  # m GETEM standard wall thickness
WELLBORE_SLICES: int = 100

# ---------------------------------------------------------------------------
# 4. Cost Escalation & Equipment Pricing Indices (GETEM 2016 / BLS PPI / CEPCI)
# Sources:
#   - GETEM User Manual (INL/EXT-16-38751, Mines 2016, pp. 125-130, 140-141):
#     https://workingincaes.inl.gov/SiteAssets/CAES%20Files/FORGE/inl_ext-16-38751%20GETEM%20User%20Manual%20Final.pdf
#   - Drilling well-cost data (Akindipe & Witter, 2025, NREL/CP-5700-92793; 2024 USD in `Geothermal_Well_Costs_2025.csv`):
#     Recent drilling cost stability context: https://docs.nrel.gov/docs/fy23osti/82771.pdf
#     Mobilization savings PPI series PCU213111213111P (2004 -> 2024)
#   - Turbine-generator PPI (2002 -> 2024): https://fred.stlouisfed.org/data/PCU333611333611
#   - Pump PPI WPU1141 (2001/2002 -> 2024): https://fred.stlouisfed.org/series/WPU1141
#   - Steel Iron & Steel PPI WPU101 (2002: 114.14 -> 2024: 314.06): https://fred.stlouisfed.org/series/WPU101
#   - Construction avg hourly earnings CES2000000008 (2002: $18.49 -> 2024: $35.58): https://fred.stlouisfed.org/series/CES2000000008
#   - Heat-exchanger & process-equipment CEPCI (2002: 395.6 -> June 2024: 798.8):
#     https://toweringskills.com/financial-analysis/cost-indices/
#   - Steel pipe PPI WPU101706 (2001/2012 -> 2024) & oil/gas support PPI
#   - No retroactive Wright's Law (Y_2001/Y_2002): GETEM escalates 2001/2002$
#     strictly with BLS PPIs without double-discounting historical capacity growth (pp. 3, 140).
# ---------------------------------------------------------------------------

PPI_DRILL_2004: float = 169.192  # PCU213111213111P
PPI_DRILL_2024: float = 400.541
DRILL_MOBILIZATION_USD: float = 500_000.0 * (PPI_DRILL_2024 / PPI_DRILL_2004)

STEEL_2001_TO_2024: float = 372.2015 / 104.025  # WPU101706 (2001 -> 2024)
STEEL_2012_TO_2024: float = 372.2015 / 279.400  # WPU101706 (2012 -> 2024)
OILGAS_SUPPORT_2012_TO_2024: float = 279.5778 / 196.7008

# Production pump column & downhole installation costs (GETEM Table 9 p. 29, pp. 78, 102)
# Applied ONLY to production wells over the hydraulic pump setting depth d_pump (not full well depth x 2).
PUMP_WORKOVER_RATE: float = 10_000.0 * OILGAS_SUPPORT_2012_TO_2024  # USD/day workover rig
PUMP_INSTALL_PER_FT: float = 5.0 * OILGAS_SUPPORT_2012_TO_2024  # USD/ft setting depth
CASING_COST_PER_FT: float = 44.75 * STEEL_2012_TO_2024  # USD/ft 9.625-in pump discharge column casing
INDIRECT_COST_FACTOR: float = 0.12  # GETEM Table 9 p. 29 / p. 130 (12% indirects)
AVG_DIST_M: float = 750.0  # GETEM Table 9 default hydrothermal well-to-plant distance (m)
AVG_DIAM_M: float = 0.339  # GETEM default well diameter (m)

PPI_TG_MULTIPLIER: float = 270.686 / 151.7000  # PCU333611333611 (2002 -> 2024)
PPI_PUMP_2001_TO_2024: float = 375.002 / 155.9  # WPU1141 (2001 -> 2024)
PPI_PUMP_2002_TO_2024: float = 375.002 / 160.2  # WPU1141 (2002 -> 2024)
PPI_HEX_2002_TO_2024: float = 798.8 / 395.6  # CEPCI (2002 -> June 2024)
PPI_STEEL_2002_TO_2024: float = 314.06 / 114.14  # WPU101 Iron & Steel (2002 -> 2024)
PPI_PROC_2002_TO_2024: float = PPI_HEX_2002_TO_2024  # Process equipment proxy (CEPCI 2002 -> June 2024)
PPI_CONSTR_LABOR_2002_TO_2024: float = 35.58 / 18.49  # CES2000000008 Construction hourly earnings (2002 -> 2024)
HP_PER_KW: float = 1.34102209

# Working-fluid market prices (2024 USD/kg) with original vendor/literature sources
FLUID_USD_PER_KG: dict[str, float] = {
    "R134a": 27.13,  # $369 / 30 lb (13.6 kg) cylinder: https://erefrigerants.com/collections/r-134a-refrigerant
    "R245fa": 12.4,  # https://www.sciencedirect.com/science/article/pii/S0960148124011583
    "R1233zd(E)": 42.25,  # 2019 EUR->USD & CPI->2024: https://www.sciencedirect.com/science/article/pii/S0306261919303861
    "R1234ze(E)": 115.7,  # $525 / 10 lb cylinder: https://www.uri.com/refrigerants-and-chemicals/refrigerants/gases/r1234/10r1234ze-zid10R1234ZE-product
    "R1234yf": 505.00 / (10.0 * 0.45359237),  # ~$111.3/kg ($505 / 10 lb): https://www.walmart.com/ip/CHILL-AIR-R-1234yf-10-LB-Refrigerant-4-54-kg/1944539528
    "Butane": 0.47,  # https://lpg-price.com/butane
    "Isobutane": 0.42,  # Conway $350/MT (2020) * CPI(2024/2020): https://www.intratec.us/solutions/primary-commodity-prices/commodity/isobutane-prices
    "Pentane": 3.50,  # $3.50/kg
    "Cyclopentane": 1.85,  # $1850/MT: https://www.imarcgroup.com/cyclopentane-pricing-report
    "Propane": 0.80 / (0.493 * 3.78541),  # ~$0.43/kg ($0.80/gal): https://tradingeconomics.com/commodity/propane
}

# ---------------------------------------------------------------------------
# 5. Lifecycle GHG Emissions & Working-Fluid Leakage Constants
# Sources:
#   - Parameterized geothermal plant LCA (Eq. 1):
#     Lacirignola et al. (2014): https://doi.org/10.1186/s40517-014-0008-y
#   - Drilling diesel energy intensity (7,492 MJ/m per well, Table 6):
#     Frick et al. (2010): https://www.sciencedirect.com/science/article/pii/S0360544210000708
#   - Working-fluid charge (2 kg/kW), annual leakage (5%/yr), and EoL loss (5%):
#     Xie, Liu, Wang & Lu (2025/2026), ASME J. Therm. Sci. Eng. Appl.: https://doi.org/10.1115/1.4069563
#   - Direct 100-yr Global Warming Potentials (GWP_100):
#     - IPCC AR6 WG1 Table 7.SM.7 (Smith et al., 2021): https://doi.org/10.1017/9781009157896.009
#     - Regulation (EU) 2024/573 Annex VI (direct GWP_100 = 0 / <<1 for unassessed short-lived alkanes:
#       Isobutane, Pentane, Cyclopentane)
# ---------------------------------------------------------------------------

LCA_A1: float = 567_014.8
LCA_A2: float = 86.49
LCA_A3: float = 411_384.0
LCA_A4: float = 43_139.0
LCA_A5: float = 65_017_978.7
LCA_DIESEL_MJ_PER_M: float = 7_492.0  # MJ/m per well (Frick et al., 2010 Table 6)
LCA_SF: float = 0.0  # Hydrothermal baseline (no EGS hydraulic stimulation)

FLUID_CHARGE_PER_KW: float = 2.0  # kg/kW (Xie et al., 2025/2026, doi:10.1115/1.4069563)
FLUID_ANNUAL_LEAK_RATE: float = 0.05  # 5%/yr of initial charge (Xie et al., 2025/2026)
FLUID_EOL_LOSS_FRAC: float = 0.05  # 5% unrecovered at decommissioning (95% recycled; Xie et al., 2025/2026)

FLUID_GWP_100: dict[str, float] = {
    "R134a": 1530.0,       # IPCC AR6 WG1 Table 7.SM.7
    "R245fa": 962.0,       # IPCC AR6 WG1 Table 7.SM.7
    "R1233zd(E)": 3.88,    # IPCC AR6 WG1 Table 7.SM.7
    "R1234ze(E)": 1.37,    # IPCC AR6 WG1 Table 7.SM.7
    "R1234yf": 0.501,      # IPCC AR6 WG1 Table 7.SM.7
    "Propane": 0.02,       # IPCC AR6 WG1 Table 7.SM.7 (direct)
    "Butane": 0.006,       # IPCC AR6 WG1 Table 7.SM.7 (direct)
    "Isobutane": 0.0,      # Regulation (EU) 2024/573 Annex VI (<<1, unassessed in AR6 7.SM.7)
    "Pentane": 0.0,        # Regulation (EU) 2024/573 Annex VI (<<1, unassessed in AR6 7.SM.7)
    "Cyclopentane": 0.0,   # Regulation (EU) 2024/573 Annex VI (<<1, unassessed in AR6 7.SM.7)
}
