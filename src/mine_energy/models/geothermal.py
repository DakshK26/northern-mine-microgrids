"""Binary geothermal ORC plant model: KRR temperature-depth, Ramey wellbore, CoolProp ORC,
and thread-safe parasitic brine pumping.

Constants & provenance live in `geothermal_constants.py`; GETEM/GEOPHIRES equipment CAPEX,
staffing O&M, and Lacirignola + Xie LCA live in `geothermal_costs.py` (all re-exported here).

Modeling conventions:
- `head_injection` balances the reservoir hydrostatic head and credits excess wellhead pressure.
- Ramey wellbore heat loss uses `ROCK_CP_J_KG_K = 790.0`, radius `pipe_d / 2.0`, and `EXTRA_SHEATH_M = 0.03`.
- `BrineProperties` is immutable, so designs can be evaluated in parallel threads.
- Wellhead and production brine properties use `max(P_REF, P_sat + 344.7 kPa)`, which prevents flashing.
- GETEM 2016 `INL/EXT-16-38751` binary ORC equipment curves, MCCA install multiplier, and
  resource-exergy Second Law efficiency `eta_II`.
- An internal evaporator bubble-point pinch is enforced (DiPippo 2016; Astolfi 2014; Walraven 2013).
- `well_capex` charges the downhole pump column and installation to production wells only, at the pump
  setting depth `d_pump`.
- Single-well flow is limited to 140 kg/s (Mines 2016 p. 156, post-2010 NV binary empirical mode).
- Benzene and Toluene are excluded. Working-fluid fugitive GWP100 follows Xie et al. (2025/2026).
"""

from __future__ import annotations

import csv
import math
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import CoolProp.CoolProp as CP
import cvxpy as cp
import numpy as np

from mine_energy.config import GeothermalSiteConfig
from mine_energy.economics import DAYS_ARRAY
from mine_energy.models.geothermal_constants import (
    ACC_DT_AIR_K,
    ACC_KW_PER_KG_AIR,
    AVG_DIAM_M,
    AVG_DIST_M,
    BRINE_PUMP_ETA,
    CASING_COST_PER_FT,
    COMMON_FLUIDS,
    CP_AIR_KJ_PER_KG_K,
    CP_BRINE_KJ_PER_KG_K,
    DEFAULT_DT_CRIT,
    DEFAULT_DT_PINCH_COND,
    DEFAULT_DT_PINCH_EVAP,
    DEFAULT_DT_SUPERHEAT,
    DEFAULT_DT_WINDOW,
    DEFAULT_II_KG_S_PER_BAR,
    DEFAULT_PI_KG_S_PER_BAR,
    DEFAULT_ROUGHNESS_M,
    DEFAULT_X4_MIN,
    DRILL_MOBILIZATION_USD,
    EGS_AVG_DIST_M,
    EGS_DRILL_SUCCESS_RATE,
    EGS_MAKEUP_WATER_USD_PER_ACRE_FT,
    EGS_MAX_PROD_FLOW_KG_S,
    EGS_N_INJ_WELLS,
    EGS_N_PROD_WELLS,
    EGS_STIM_COST_2012_USD,
    EGS_STIM_SUCCESS_RATE,
    EGS_SUBSURFACE_LOSS_FRAC,
    EGS_WELL_TEST_2012_USD,
    ETA_GEN,
    ETA_PUMP,
    ETA_TURBINE,
    EXTRA_SHEATH_M,
    FLUID_ANNUAL_LEAK_RATE,
    FLUID_CHARGE_PER_KW,
    FLUID_EOL_LOSS_FRAC,
    FLUID_GWP_100,
    FLUID_USD_PER_KG,
    G,
    H0_WATER_10C_1ATM,
    HP_PER_KW,
    HX_PRESSURE_DROP_PA,
    INDIRECT_COST_FACTOR,
    K_GROUT,
    K_PIPE,
    LCA_A1,
    LCA_A2,
    LCA_A3,
    LCA_A4,
    LCA_A5,
    LCA_DIESEL_MJ_PER_M,
    LCA_SF,
    LINESHAFT_MAX_DEPTH_M,
    M3_PER_ACRE_FT,
    MAX_FRAC_OF_PCRIT,
    MAX_SINGLE_WELL_FLOW_KG_S,
    MIN_PRESSURE_RATIO,
    OILGAS_SUPPORT_2012_TO_2024,
    OPERATIONAL_FRACTION,
    P1_MIN_BAR,
    PA_PER_BAR,
    PPI_CONSTR_LABOR_2002_TO_2024,
    PPI_DRILL_2004,
    PPI_DRILL_2024,
    PPI_HEX_2002_TO_2024,
    PPI_PROC_2002_TO_2024,
    PPI_PUMP_2001_TO_2024,
    PPI_PUMP_2002_TO_2024,
    PPI_STEEL_2002_TO_2024,
    PPI_TG_MULTIPLIER,
    PROD_WELLHEAD_EXCESS_PA,
    PUMP_INSTALL_PER_FT,
    PUMP_WORKOVER_RATE,
    P_ATM,
    P_REF,
    RHO_WATER_0C_1ATM_KG_M3,
    ROCK_CP_J_KG_K,
    ROCK_DENSITY,
    S0_WATER_10C_1ATM,
    STEEL_2001_TO_2024,
    STEEL_2012_TO_2024,
    TIME_FLOW_S,
    T_COL_K,
    T_DEAD_STATE_K,
    V_CAP_M_S,
    WALL_THICKNESS_M,
    WELLBORE_SLICES,
    WET_DT_SUPERHEAT,
    WET_NEARWET_FLUIDS,
)
from mine_energy.models.geothermal_costs import (
    egs_intensity_g_per_kwh,
    fit_drilling_cost_quadratic,
    labor_costs,
    orc_surface_capex,
    predict_well_drilling_musd,
    prod_and_inj_pump_equipment_cost,
    prod_pump_column_and_install_cost,
    surface_piping_cost,
    well_capex,
    working_fluid_fugitive_g_per_kwh,
)

__all__ = [
    "ACC_DT_AIR_K",
    "ACC_KW_PER_KG_AIR",
    "AVG_DIAM_M",
    "AVG_DIST_M",
    "BRINE_PUMP_ETA",
    "CASING_COST_PER_FT",
    "COMMON_FLUIDS",
    "CP_AIR_KJ_PER_KG_K",
    "CP_BRINE_KJ_PER_KG_K",
    "DEFAULT_DT_CRIT",
    "DEFAULT_DT_PINCH_COND",
    "DEFAULT_DT_PINCH_EVAP",
    "DEFAULT_DT_SUPERHEAT",
    "DEFAULT_DT_WINDOW",
    "DEFAULT_II_KG_S_PER_BAR",
    "DEFAULT_PI_KG_S_PER_BAR",
    "DEFAULT_ROUGHNESS_M",
    "DEFAULT_X4_MIN",
    "DRILL_MOBILIZATION_USD",
    "ETA_GEN",
    "ETA_PUMP",
    "ETA_TURBINE",
    "EXTRA_SHEATH_M",
    "FLUID_ANNUAL_LEAK_RATE",
    "FLUID_CHARGE_PER_KW",
    "FLUID_EOL_LOSS_FRAC",
    "FLUID_GWP_100",
    "FLUID_USD_PER_KG",
    "G",
    "H0_WATER_10C_1ATM",
    "HP_PER_KW",
    "HX_PRESSURE_DROP_PA",
    "INDIRECT_COST_FACTOR",
    "K_GROUT",
    "K_PIPE",
    "LCA_A1",
    "LCA_A2",
    "LCA_A3",
    "LCA_A4",
    "LCA_A5",
    "LCA_DIESEL_MJ_PER_M",
    "LCA_SF",
    "LINESHAFT_MAX_DEPTH_M",
    "MAX_FRAC_OF_PCRIT",
    "MAX_SINGLE_WELL_FLOW_KG_S",
    "MIN_PRESSURE_RATIO",
    "OILGAS_SUPPORT_2012_TO_2024",
    "OPERATIONAL_FRACTION",
    "P1_MIN_BAR",
    "PA_PER_BAR",
    "PPI_CONSTR_LABOR_2002_TO_2024",
    "PPI_DRILL_2004",
    "PPI_DRILL_2024",
    "PPI_HEX_2002_TO_2024",
    "PPI_PROC_2002_TO_2024",
    "PPI_PUMP_2001_TO_2024",
    "PPI_PUMP_2002_TO_2024",
    "PPI_STEEL_2002_TO_2024",
    "PPI_TG_MULTIPLIER",
    "PROD_WELLHEAD_EXCESS_PA",
    "PUMP_INSTALL_PER_FT",
    "PUMP_WORKOVER_RATE",
    "P_ATM",
    "P_REF",
    "RHO_WATER_0C_1ATM_KG_M3",
    "ROCK_CP_J_KG_K",
    "ROCK_DENSITY",
    "S0_WATER_10C_1ATM",
    "STEEL_2001_TO_2024",
    "STEEL_2012_TO_2024",
    "TIME_FLOW_S",
    "T_COL_K",
    "T_DEAD_STATE_K",
    "V_CAP_M_S",
    "WALL_THICKNESS_M",
    "WELLBORE_SLICES",
    "WET_DT_SUPERHEAT",
    "WET_NEARWET_FLUIDS",
    "BrineProperties",
    "GeothermalPlantModel",
    "MonotoneRBFKRR",
    "auto_pick_p3",
    "colebrook_white_f",
    "compute_brine_properties",
    "condenser_pressure_from_sink",
    "configure_cycle",
    "dt_superheat_for",
    "egs_intensity_g_per_kwh",
    "exit_is_dry_enough",
    "fit_drilling_cost_quadratic",
    "friction_head",
    "head_injection",
    "head_production",
    "krr_rmse_metrics",
    "labor_costs",
    "orc_surface_capex",
    "pipe_diameter",
    "predict_well_drilling_musd",
    "prod_and_inj_pump_equipment_cost",
    "prod_pump_column_and_install_cost",
    "pump_power_kw",
    "pump_work",
    "ramey_production_outlet_temp",
    "reinjection_setpoint",
    "static_lift_from_density",
    "surface_piping_cost",
    "temperature_bounds",
    "turbine_work",
    "well_capex",
    "working_fluid_fugitive_g_per_kwh",
]

# ---------------------------------------------------------------------------
# 1. Monotonicity-Constrained RBF Kernel Ridge Regression (Temperature-Depth)
# Source: Subsurface temperature-depth profiles digitized from GSC Open File 6167
#   (Grasby, Majorowicz & Ko, 2009): https://emrlibrary.gov.yk.ca/gsc/open_files/6167.pdf
# ---------------------------------------------------------------------------


class MonotoneRBFKRR:
    """RBF-kernel ridge regression with non-decreasing monotonicity enforced via QP (OSQP)."""

    def __init__(
        self,
        alpha: float = 1e-3,
        gamma: float = 1e-7,
        n_constraints: int = 400,
        interval: tuple[float, float] | None = None,
        soft_mu: float | None = None,
    ) -> None:
        self.alpha = float(alpha)
        self.gamma = float(gamma)
        self.n_constraints = int(n_constraints)
        self.interval = interval
        self.soft_mu = soft_mu

    def fit(self, X: np.ndarray, y: np.ndarray) -> "MonotoneRBFKRR":
        x_arr = np.asarray(X, dtype=float).reshape(-1)
        y_arr = np.asarray(y, dtype=float).reshape(-1)
        n = x_arr.size

        self.xmin_ = float(x_arr.min())
        self.xmax_ = float(x_arr.max())
        span = self.xmax_ - self.xmin_
        u = (x_arr - self.xmin_) / span

        g = self.gamma * (span**2)
        self.gamma_eff_ = g
        self.U_train_ = u

        d = u[:, None] - u[None, :]
        k_mat = np.exp(-g * (d**2))

        if self.interval is None:
            z = np.linspace(0.0, 1.0, self.n_constraints)
        else:
            a_u = (self.interval[0] - self.xmin_) / span
            b_u = (self.interval[1] - self.xmin_) / span
            z = np.linspace(a_u, b_u, self.n_constraints)

        dz = z[:, None] - u[None, :]
        deriv = -2.0 * g * dz * np.exp(-g * (dz**2))

        # Exact unconstrained KRR solves (K + alpha*I) c = y with cond(K + alpha*I) instead of cond(K)^2.
        # When already monotone (all CS1-CS3 sites across +/-25 C), return directly with machine precision.
        c_unc = np.linalg.solve(k_mat + self.alpha * np.eye(n), y_arr)
        if np.all(np.sum(deriv * c_unc[None, :], axis=1) >= -1e-12):
            self.coef_ = np.asarray(c_unc, dtype=float)
            return self

        # Fallback QP in eigen-scaled coordinates w = sqrt(lam) * (Q^T c) to avoid squaring cond(K)
        eigvals, eigvecs = np.linalg.eigh(k_mat)
        eigvals = np.maximum(eigvals, 1e-12)
        sqrt_lam = np.sqrt(eigvals)
        a_mat = eigvecs * sqrt_lam[None, :]  # K = A @ A.T, K @ c = A @ w
        c_from_w = eigvecs / sqrt_lam[None, :]  # c = (Q / sqrt(lam)) @ w

        w_var = cp.Variable(n)
        obj = cp.sum_squares(a_mat @ w_var - y_arr) + self.alpha * cp.sum_squares(w_var)
        d_w = deriv @ c_from_w

        if self.soft_mu is None:
            prob = cp.Problem(cp.Minimize(obj), [d_w @ w_var >= 0])
        else:
            prob = cp.Problem(cp.Minimize(obj + self.soft_mu * cp.sum_squares(cp.pos(-(d_w @ w_var)))))

        try:
            prob.solve(solver=cp.CLARABEL, tol_gap_abs=1e-9, tol_gap_rel=1e-9, tol_feas=1e-9)
        except Exception:
            prob.solve(solver=cp.OSQP, max_iter=50000, eps_abs=1e-8, eps_rel=1e-8)
        self.coef_ = np.asarray(c_from_w @ np.asarray(w_var.value, dtype=float), dtype=float)
        return self

    def predict(self, X: np.ndarray | list[float] | float) -> np.ndarray:
        x_arr = np.asarray(X, dtype=float).reshape(-1)
        span = self.xmax_ - self.xmin_
        u = (x_arr - self.xmin_) / span
        d = u[:, None] - self.U_train_[None, :]
        k_eval = np.exp(-self.gamma_eff_ * (d**2))
        return np.sum(k_eval * self.coef_[None, :], axis=1)


def krr_rmse_metrics(
    depths: np.ndarray,
    temps: np.ndarray,
    *,
    alpha: float,
    gamma: float,
    n_constraints: int = 400,
) -> dict[str, float]:
    """Return training RMSE, full LOOCV RMSE, and interior-point LOOCV RMSE."""
    x = np.asarray(depths, dtype=float)
    y = np.asarray(temps, dtype=float)
    full = MonotoneRBFKRR(alpha=alpha, gamma=gamma, n_constraints=n_constraints).fit(x, y)
    train_rmse = float(np.sqrt(np.mean((full.predict(x) - y) ** 2)))

    n = len(x)
    all_sq = []
    int_sq = []
    for i in range(n):
        mask = np.ones(n, dtype=bool)
        mask[i] = False
        m = MonotoneRBFKRR(alpha=alpha, gamma=gamma, n_constraints=n_constraints).fit(x[mask], y[mask])
        err2 = float((m.predict(x[[i]])[0] - y[i]) ** 2)
        all_sq.append(err2)
        if 0 < i < n - 1:
            int_sq.append(err2)

    return {
        "train_rmse": train_rmse,
        "loocv_rmse": float(np.sqrt(np.mean(all_sq))),
        "interior_loocv_rmse": float(np.sqrt(np.mean(int_sq))),
    }


# ---------------------------------------------------------------------------
# 2. Thread-Safe Brine Hydraulics & Parasitic Pumping
# ---------------------------------------------------------------------------

_THREAD_LOCAL = threading.local()


def _get_fluid_state(fluid: str) -> CP.AbstractState:
    """Return a thread/worker-local CoolProp HEOS AbstractState for `fluid`."""
    cache: dict[str, CP.AbstractState] | None = getattr(_THREAD_LOCAL, "states", None)
    if cache is None:
        cache = {}
        _THREAD_LOCAL.states = cache
    state = cache.get(fluid)
    if state is None:
        state = CP.AbstractState("HEOS", fluid)
        cache[fluid] = state
    return state


@dataclass(frozen=True)
class BrineProperties:
    """Immutable single-phase liquid brine properties at pressurized wellhead & reinjection."""

    rho_prod_kg_m3: float
    mu_prod_pa_s: float
    rho_inj_kg_m3: float
    mu_inj_pa_s: float
    p_sat_prod_pa: float
    p_prod_pa: float
    sg_reservoir: float = 1.0
    t_source_k: float | None = None
    t_reinj_k: float | None = None


def compute_brine_properties(
    t_source_k: float,
    t_reinj_k: float,
    sg_reservoir: float,
    p_pa: float = P_REF,
) -> BrineProperties:
    """Thread-safe computation of single-phase production & injection brine properties.

    Maintains production wellhead pressure at `max(p_pa, P_sat(T_source) + 344.738 kPa)` (50 psi)
    per Beckers & McCabe (2019, p. 10) and GETEM Table 9 / p. 76 so >= 180 C wells remain liquid.
    """
    st_w = _get_fluid_state("Water")
    st_w.update(CP.QT_INPUTS, 0.0, float(t_source_k))
    p_sat_prod = float(st_w.p())
    p_prod = max(float(p_pa), p_sat_prod + PROD_WELLHEAD_EXCESS_PA)

    st_w.update(CP.PT_INPUTS, p_prod, float(t_source_k))
    rho_w_prod = float(st_w.rhomass())
    mu_w_prod = float(st_w.viscosity())

    st_w.update(CP.QT_INPUTS, 0.0, float(t_reinj_k))
    p_sat_inj = float(st_w.p())
    p_inj = max(float(p_pa), p_prod - HX_PRESSURE_DROP_PA, p_sat_inj + PROD_WELLHEAD_EXCESS_PA)
    st_w.update(CP.PT_INPUTS, p_inj, float(t_reinj_k))
    rho_w_inj = float(st_w.rhomass())
    mu_w_inj = float(st_w.viscosity())

    sg_res = float(sg_reservoir)
    return BrineProperties(
        rho_prod_kg_m3=sg_res * rho_w_prod,
        mu_prod_pa_s=mu_w_prod,
        rho_inj_kg_m3=sg_res * rho_w_inj,
        mu_inj_pa_s=mu_w_inj,
        p_sat_prod_pa=p_sat_prod,
        p_prod_pa=p_prod,
        sg_reservoir=sg_res,
        t_source_k=float(t_source_k),
        t_reinj_k=float(t_reinj_k),
    )


def colebrook_white_f(re: float, rel_eps: float) -> float:
    """Darcy friction factor via Haaland initial guess + Colebrook-White iteration.

    Sources:
      - GEOPHIRES v2 Eqs. 17-18: https://doi.org/10.1186/s40517-019-0119-6
      - Darcy-Weisbach & Haaland: https://www.engineeringtoolbox.com/darcy-weisbach-d_646.html,
        https://www.engineeringtoolbox.com/haaland-equation-d_1395.html
    """
    if re <= 0.0:
        return 0.0
    if re < 2300.0:
        return 64.0 / max(re, 1e-12)
    f = (-1.8 * math.log10((rel_eps / 3.7) ** 1.11 + 6.9 / re)) ** -2
    for _ in range(30):
        inv = 1.0 / math.sqrt(max(f, 1e-18))
        rhs = -2.0 * math.log10(rel_eps / 3.7 + 2.51 / (re * inv))
        f_new = 1.0 / max(rhs * rhs, 1e-18)
        if abs(f_new - f) <= 1e-6 * f:
            f = f_new
            break
        f = f_new
    return max(f, 1e-6)


def friction_head(m_dot: float, rho: float, mu: float, length_m: float, diameter_m: float) -> float:
    roughness = DEFAULT_ROUGHNESS_M * 2.0
    area = math.pi * (diameter_m**2) / 4.0
    v = m_dot / max(rho * area, 1e-12)
    re = rho * v * diameter_m / max(mu, 1e-12)
    f = colebrook_white_f(re, roughness / max(diameter_m, 1e-12))
    return float(f * (length_m / max(diameter_m, 1e-12)) * (v * v) / (2.0 * G))


def static_lift_from_density(
    depth_m: float,
    temp_at_depth_fn: Callable[[float], float],
    *,
    sg_column: float,
    sg_reservoir: float,
) -> tuple[float, dict[str, float]]:
    """Dynamic hydrostatic static lift H_static = d * (1 - rho_res_col / rho_col).

    Integrates cold-column density at (0 C, P(z)) and reservoir density at (T(z), P(z))
    across N = 20 midpoint depth slices from 0..depth_m so water compressibility is applied
    consistently across both columns.

    Hydrostatic head & buoyancy references:
      - https://books.gw-project.org/hydrogeologic-properties-of-earth-materials-and-principles-of-groundwater-flow/chapter/hydraulic-head/
      - https://pubs.usgs.gov/circ/circ1217/html/boxa.html
      - https://openstax.org/books/university-physics-volume-1/pages/14-1-fluids-density-and-pressure
      - https://doi.org/10.1186/s40517-019-0119-6
    """
    n_slices = 20
    d_m = max(float(depth_m), 0.0)
    st_w = _get_fluid_state("Water")
    t_res_bottom_k = max(T_COL_K, float(temp_at_depth_fn(d_m)) + 273.15)
    if d_m <= 0.0:
        rho_col_0 = float(sg_column) * RHO_WATER_0C_1ATM_KG_M3
        st_w.update(CP.PT_INPUTS, P_ATM, t_res_bottom_k)
        rho_res_0 = float(sg_reservoir) * float(st_w.rhomass())
        return 0.0, {
            "rho_col_kg_m3": rho_col_0,
            "rho_res_kg_m3": rho_res_0,
            "rho_res_col_kg_m3": rho_res_0,
            "T_res_C": float(temp_at_depth_fn(0.0)),
        }

    dz = d_m / n_slices
    rho_col_sum = 0.0
    rho_res_sum = 0.0
    p_curr = P_ATM
    rho_prev = float(sg_column) * RHO_WATER_0C_1ATM_KG_M3

    for i in range(n_slices):
        z_mid = (i + 0.5) * dz
        p_mid = p_curr + 0.5 * rho_prev * G * dz
        st_w.update(CP.PT_INPUTS, p_mid, T_COL_K)
        rho_col_i = float(sg_column) * float(st_w.rhomass())
        p_mid = p_curr + 0.5 * rho_col_i * G * dz
        st_w.update(CP.PT_INPUTS, p_mid, T_COL_K)
        rho_col_i = float(sg_column) * float(st_w.rhomass())
        p_curr += rho_col_i * G * dz
        rho_prev = rho_col_i
        rho_col_sum += rho_col_i

        t_z_k = max(T_COL_K, float(temp_at_depth_fn(z_mid)) + 273.15)
        st_w.update(CP.PT_INPUTS, p_mid, t_z_k)
        rho_res_i = float(sg_reservoir) * float(st_w.rhomass())
        rho_res_sum += rho_res_i

    rho_col_avg = rho_col_sum / n_slices
    rho_res_col_avg = rho_res_sum / n_slices
    st_w.update(CP.PT_INPUTS, p_curr, t_res_bottom_k)
    rho_res_bottom = float(sg_reservoir) * float(st_w.rhomass())

    h_static = max(0.0, d_m * (1.0 - rho_res_col_avg / max(rho_col_avg, 1e-12)))
    return float(h_static), {
        "rho_col_kg_m3": float(rho_col_avg),
        "rho_res_kg_m3": float(rho_res_bottom),
        "rho_res_col_kg_m3": float(rho_res_col_avg),
        "T_res_C": float(temp_at_depth_fn(d_m)),
    }


def pipe_diameter(m_dot_kg_s: float, brine_rho_planning_kg_m3: float) -> float:
    """Size steel pipe inner diameter (m) at velocity cap V_CAP_M_S, floored to 1 mm."""
    q_m3_s = float(m_dot_kg_s) / max(float(brine_rho_planning_kg_m3), 1e-12)
    d_m = math.sqrt(4.0 * q_m3_s / (math.pi * V_CAP_M_S))
    return math.floor(d_m * 1000.0) / 1000.0


def head_production(
    m_dot: float,
    depth_m: float,
    diameter_m: float,
    h_static_m: float,
    fluids: BrineProperties,
) -> tuple[float, dict[str, float]]:
    """Production well pumping head & cavitation-prevention pump setting depth (GETEM p. 76)."""
    h_fric = friction_head(m_dot, fluids.rho_prod_kg_m3, fluids.mu_prod_pa_s, depth_m, diameter_m)
    dp_res = (m_dot / DEFAULT_PI_KG_S_PER_BAR) * PA_PER_BAR
    h_res = dp_res / (fluids.rho_prod_kg_m3 * G)
    h_stat = max(h_static_m, 0.0)
    h_flash_margin_m = max(0.0, (fluids.p_prod_pa - P_ATM) / (fluids.rho_prod_kg_m3 * G))
    h_total = h_fric + h_stat + h_res + h_flash_margin_m

    # Cavitation-prevention setting depth including friction loss below the pump (GETEM p. 76)
    pump_setting_depth_m = (h_stat + h_res + h_flash_margin_m + h_fric) / (1.0 + h_fric / max(depth_m, 1.0))
    pump_setting_depth_m = max(0.0, min(float(depth_m), pump_setting_depth_m))
    return float(h_total), {
        "H_fric_m": float(h_fric),
        "H_res_m": float(h_res),
        "H_static_m": float(h_stat),
        "H_flash_margin_m": float(h_flash_margin_m),
        "pump_setting_depth_m": float(pump_setting_depth_m),
    }


def _integrate_column_density(t_k: float, sg: float, depth_m: float, n_slices: int = 20) -> float:
    """Integrate pressurized liquid brine density at fixed temperature `t_k` over 0..depth_m."""
    st_w = _get_fluid_state("Water")
    t_lookup = max(T_COL_K, float(t_k))
    st_w.update(CP.QT_INPUTS, 0.0, t_lookup)
    p_surf = max(P_ATM, float(st_w.p()) + PROD_WELLHEAD_EXCESS_PA)
    d_m = max(float(depth_m), 0.0)
    if d_m <= 0.0:
        st_w.update(CP.PT_INPUTS, p_surf, t_lookup)
        return float(sg) * float(st_w.rhomass())

    dz = d_m / n_slices
    p_curr = p_surf
    st_w.update(CP.PT_INPUTS, p_surf, t_lookup)
    rho_prev = float(sg) * float(st_w.rhomass())
    rho_sum = 0.0
    for _ in range(n_slices):
        p_mid = p_curr + 0.5 * rho_prev * G * dz
        st_w.update(CP.PT_INPUTS, p_mid, t_lookup)
        rho_i = float(sg) * float(st_w.rhomass())
        p_mid = p_curr + 0.5 * rho_i * G * dz
        st_w.update(CP.PT_INPUTS, p_mid, t_lookup)
        rho_i = float(sg) * float(st_w.rhomass())
        p_curr += rho_i * G * dz
        rho_prev = rho_i
        rho_sum += rho_i
    return rho_sum / n_slices


def head_injection(
    m_dot: float,
    depth_m: float,
    diameter_m: float,
    fluids: BrineProperties,
    *,
    rho_res_kg_m3: float | None = None,
    fixed_static_lift_m: float | None = None,
) -> tuple[float, dict[str, float]]:
    """Injection surface head balancing friction + II impedance against buoyancy & wellhead credit."""
    h_fric = friction_head(m_dot, fluids.rho_inj_kg_m3, fluids.mu_inj_pa_s, depth_m, diameter_m)
    dp_fric = h_fric * fluids.rho_inj_kg_m3 * G
    dp_res = (m_dot / DEFAULT_II_KG_S_PER_BAR) * PA_PER_BAR
    dp_wh_credit = max(0.0, fluids.p_prod_pa - HX_PRESSURE_DROP_PA - P_ATM)

    if fixed_static_lift_m is not None:
        dp_assist = fluids.rho_inj_kg_m3 * G * max(float(fixed_static_lift_m), 0.0)
    else:
        if fluids.t_reinj_k is not None and depth_m > 0.0:
            rho_inj_col = _integrate_column_density(fluids.t_reinj_k, fluids.sg_reservoir, depth_m)
        else:
            rho_inj_col = fluids.rho_inj_kg_m3

        if rho_res_kg_m3 is not None:
            rho_res_col = float(rho_res_kg_m3)
        elif fluids.t_source_k is not None and depth_m > 0.0:
            rho_res_col = _integrate_column_density(fluids.t_source_k, fluids.sg_reservoir, depth_m)
        else:
            rho_res_col = fluids.rho_prod_kg_m3
        dp_assist = (rho_inj_col - rho_res_col) * G * depth_m

    dp_surf = max(0.0, dp_fric + dp_res - dp_assist - dp_wh_credit)
    h_tot = dp_surf / (fluids.rho_inj_kg_m3 * G)
    return float(h_tot), {
        "H_fric_m": float(h_fric),
        "H_res_m": float(dp_res / (fluids.rho_inj_kg_m3 * G)),
        "H_assist_m": float(dp_assist / (fluids.rho_inj_kg_m3 * G)),
        "H_wh_credit_m": float(dp_wh_credit / (fluids.rho_inj_kg_m3 * G)),
        "dP_surf_Pa": float(dp_surf),
    }


def pump_power_kw(m_dot: float, head_m: float) -> float:
    p_h = float(m_dot) * G * max(float(head_m), 0.0)
    return float(p_h / (BRINE_PUMP_ETA * 1000.0))


# ---------------------------------------------------------------------------
# 3. Subcritical ORC Thermodynamics (CoolProp)
# Sources:
#   - CoolProp high-level API: https://coolprop.org/coolprop/HighLevelAPI.html
#   - Bubble-point pinch energy balance:
#     DiPippo (2016) Ch. 8 Sec. 8.2 & 8.5 (ISBN 978-0-08-100879-9);
#     Astolfi et al. (2014) https://doi.org/10.1016/j.energy.2013.11.056;
#     Walraven et al. (2013) https://doi.org/10.1016/j.enconman.2012.10.003
#   - GETEM resource exergy & Second Law efficiency eta_II:
#     Mines (2016, INL/EXT-16-38751, pp. 90-91, 121)
# ---------------------------------------------------------------------------


def dt_superheat_for(fluid: str) -> float:
    return WET_DT_SUPERHEAT if fluid in WET_NEARWET_FLUIDS else DEFAULT_DT_SUPERHEAT


def condenser_pressure_from_sink(fluid: str, t_sink_k: float) -> tuple[float, float]:
    st = _get_fluid_state(fluid)
    t_cond = t_sink_k + DEFAULT_DT_PINCH_COND
    st.update(CP.QT_INPUTS, 0.0, float(t_cond))
    p1 = float(st.p())
    if p1 < P1_MIN_BAR * 1e5:
        p1 = P1_MIN_BAR * 1e5
        st.update(CP.PQ_INPUTS, p1, 0.0)
        t_cond = float(st.T())
    return p1, t_cond


def auto_pick_p3(fluid: str, t_source_k: float) -> tuple[float, float, float]:
    st = _get_fluid_state(fluid)
    tcrit = float(st.T_critical())
    pcrit = float(st.p_critical())
    t3_max = min(t_source_k - DEFAULT_DT_PINCH_EVAP, tcrit - DEFAULT_DT_CRIT)
    t3_design = t3_max - DEFAULT_DT_WINDOW
    if t3_design <= 0.0:
        raise ValueError("T3_design non-physical")
    tsat_target = t3_design - dt_superheat_for(fluid)
    st.update(CP.QT_INPUTS, 1.0, float(tsat_target))
    p3 = float(st.p())
    return min(p3, MAX_FRAC_OF_PCRIT * pcrit), t3_max, t3_design


def temperature_bounds(fluid: str, p3: float, t_source_k: float) -> tuple[float, float]:
    st = _get_fluid_state(fluid)
    tcrit = float(st.T_critical())
    st.update(CP.PQ_INPUTS, float(p3), 1.0)
    tsat_p3 = float(st.T())
    t_min = tsat_p3 + dt_superheat_for(fluid)
    t_max = min(tcrit - DEFAULT_DT_CRIT, t_source_k - DEFAULT_DT_PINCH_EVAP)
    if not (math.isfinite(t_min) and math.isfinite(t_max)):
        raise ValueError("Non-finite temperature bounds")
    return t_min, t_max


def exit_is_dry_enough(fluid: str, h3: float, h4s: float, p4: float) -> bool:
    h4_act = h3 - ETA_TURBINE * (h3 - h4s)
    try:
        st = _get_fluid_state(fluid)
        st.update(CP.PQ_INPUTS, float(p4), 0.0)
        hf = float(st.hmass())
        st.update(CP.PQ_INPUTS, float(p4), 1.0)
        hg = float(st.hmass())
    except (ValueError, RuntimeError):
        return False
    return (
        math.isfinite(h4_act)
        and math.isfinite(hf)
        and math.isfinite(hg)
        and (h4_act >= hf + DEFAULT_X4_MIN * (hg - hf))
    )


def turbine_work(fluid: str, t3: float, p3: float, p4: float) -> tuple[float, float, float, float]:
    st = _get_fluid_state(fluid)
    st.update(CP.PT_INPUTS, float(p3), float(t3))
    h3 = float(st.hmass())
    s3 = float(st.smass())
    st.update(CP.PSmass_INPUTS, float(p4), s3)
    h4s = float(st.hmass())
    return ETA_TURBINE * (h3 - h4s), h3, h4s, s3


def pump_work(fluid: str, p1: float, p2: float) -> tuple[float, float, float]:
    st = _get_fluid_state(fluid)
    st.update(CP.PQ_INPUTS, float(p1), 0.0)
    h1 = float(st.hmass())
    s1 = float(st.smass())
    st.update(CP.PSmass_INPUTS, float(p2), s1)
    h2s = float(st.hmass())
    return (h2s - h1) / ETA_PUMP, h1, h2s


def _find_dry_t3(fluid: str, p3: float, p4: float, t_min: float, t_max: float) -> float | None:
    """Return minimal superheat T3 in [t_min, t_max] (1 K steps, checking t_max) satisfying dryness."""
    if t_min > t_max:
        return None
    t_try = min(t_min, t_max)
    while t_try <= t_max:
        _, h3, h4s, _ = turbine_work(fluid, t_try, p3, p4)
        if exit_is_dry_enough(fluid, h3, h4s, p4):
            return float(t_try)
        t_try += 1.0
    if t_try - 1.0 < t_max:
        _, h3, h4s, _ = turbine_work(fluid, t_max, p3, p4)
        if exit_is_dry_enough(fluid, h3, h4s, p4):
            return float(t_max)
    return None


def configure_cycle(
    fluid: str,
    t_source_k: float,
    t_sink_k: float,
    p3_frac: float | None = None,
) -> dict[str, float | str]:
    p1, t_cond = condenser_pressure_from_sink(fluid, t_sink_k)
    st = _get_fluid_state(fluid)
    tcrit = float(st.T_critical())
    pcrit = float(st.p_critical())
    dt_sh = dt_superheat_for(fluid)
    t_max = min(tcrit - DEFAULT_DT_CRIT, t_source_k - DEFAULT_DT_PINCH_EVAP)

    t_sat_cap = t_max - dt_sh - 0.5
    if t_sat_cap <= t_cond:
        raise ValueError("No feasible subcritical saturation cap")
    st.update(CP.QT_INPUTS, 1.0, float(t_sat_cap))
    p3_max = min(float(st.p()), MAX_FRAC_OF_PCRIT * pcrit)
    p3_min = MIN_PRESSURE_RATIO * p1
    if p3_max <= p3_min:
        raise ValueError("No feasible P3 range")

    p4 = p1
    if p3_frac is not None:
        frac = float(np.clip(p3_frac, 0.0, 1.0))
        p3 = p3_min + frac * (p3_max - p3_min)
        t_min, t_max_chk = temperature_bounds(fluid, p3, t_source_k)
        if t_min > t_max_chk:
            raise ValueError("No feasible T3 range")
        t3 = _find_dry_t3(fluid, p3, p4, t_min, t_max_chk)
        if t3 is None:
            raise ValueError("Cannot satisfy outlet dryness")
        t3_max = t_max_chk
        t3_design = t_max_chk - DEFAULT_DT_WINDOW
    else:
        p3_auto, t3_max, t3_design = auto_pick_p3(fluid, t_source_k)
        p3 = float(np.clip(p3_auto, p3_min, p3_max))
        t3 = None
        t_min = float("nan")
        t_max_chk = t_max
        for step in range(11):
            t_min, t_max_chk = temperature_bounds(fluid, p3, t_source_k)
            t3 = _find_dry_t3(fluid, p3, p4, t_min, t_max_chk)
            if t3 is not None:
                break
            if step < 10:
                next_p3 = max(p3_min, 0.97 * p3)
                if next_p3 >= p3:
                    break
                p3 = next_p3
        if t3 is None:
            raise ValueError("Cannot satisfy outlet dryness")

    return {
        "fluid": fluid,
        "P1": p1,
        "P3": p3,
        "P4": p1,
        "T3": float(t3),
        "T_min": t_min,
        "T_max": t_max_chk,
        "T_cond": t_cond,
        "T3_max_theoretical": t3_max,
        "T3_design": t3_design,
    }


def reinjection_setpoint(
    t_source_k: float,
    f: float = 1.0,
    a_w: float = 1.0,
    margin_k: float = 10.0,
    floor_c: float = 70.0,
    ceil_c: float = 110.0,
) -> float:
    """Silica-scaling reinjection temperature floor (K), clamped to [70 C, 110 C].

    Sources:
      - Amorphous silica solubility (Fournier 1977):
        https://pubs.geoscienceworld.org/msa/ammin/article-abstract/62/9-10/1052/104609/The-solubility-of-amorphous-silica-in-water-at
      - Stanford ERE silica compilation:
        https://pangea.stanford.edu/ERE/pdf/IGAstandard/ISS/2003Turkey/n_lgun_g.pdf
      - Salinity effect (Marshall & Warakomski 1980; Fournier 1983 USGS):
        https://www.sciencedirect.com/science/article/pii/0016703780902811
        https://pubs.usgs.gov/publication/70011327
      - Practical ORC reinjection floors (65-75 C) & ceilings (~104 C Kizildere II + 6 K):
        https://www.mdpi.com/1996-1073/11/11/2878
        https://www.sciencedirect.com/science/article/abs/pii/S097308261100041X
        https://www.e3s-conferences.org/articles/e3sconf/pdf/2021/14/e3sconf_100res2021_01014.pdf
    """
    c_res = 10.0 ** (4.69 - 1032.0 / max(t_source_k, 1e-9))
    r_val = math.log10(max(f * c_res / max(a_w, 1e-12), 1e-12))
    denom = 4.52 - r_val
    t_min_k = 731.0 / denom if denom > 1e-9 else max(273.15, t_source_k - 5.0)
    t_set_k = max(t_min_k + margin_k, floor_c + 273.15)
    return float(min(t_set_k, ceil_c + 273.15, t_source_k - 1e-3))


# ---------------------------------------------------------------------------
# 4. Ramey (1962) / OGS Wellbore Heat Transfer
# ---------------------------------------------------------------------------


def ramey_production_outlet_temp(
    depth_m: float,
    m_dot_kg_s: float,
    r_pi_m: float,
    temp_at_depth_fn: Callable[[float], float],
    *,
    k_res_w_mk: float,
    rho_f_kg_m3: float,
    t_pi_m: float = WALL_THICKNESS_M,
    k_grout_w_mk: float = K_GROUT,
    k_pipe_w_mk: float = K_PIPE,
    rho_res_kg_m3: float = ROCK_DENSITY,
    cp_res_j_kgk: float = ROCK_CP_J_KG_K,
    cp_f_j_kgk: float = 4200.0,
    extra_sheath_m: float = EXTRA_SHEATH_M,
    t_flow_s: float = TIME_FLOW_S,
    n_slices: int = WELLBORE_SLICES,
    temp_at_depth_array_fn: Callable[[np.ndarray], np.ndarray] | None = None,
) -> float:
    """Production wellhead outlet temperature (degC) via Ramey (1962) axial marching.

    Uses ROCK_CP in J/(kg*K) (790.0), inner pipe radius `r_pi_m` (not diameter),
    and borehole radius `r_b_m = r_pi_m + t_pi_m + extra_sheath_m` (non-zero grout resistance).
    """
    t_inlet_c = float(temp_at_depth_fn(depth_m))
    t_bulk_k = t_inlet_c + 273.15
    p_bulk_pa = 1.0e5 + rho_f_kg_m3 * 9.81 * (0.5 * depth_m)
    st_w = _get_fluid_state("Water")
    st_w.update(CP.PT_INPUTS, float(p_bulk_pa), float(t_bulk_k))
    mu_f = float(st_w.viscosity())
    k_f = float(st_w.conductivity())

    r_po = r_pi_m + t_pi_m
    r_b_m = r_po + extra_sheath_m  # includes casing/cement sheath

    d_i = 2.0 * r_pi_m
    area = math.pi * (r_pi_m**2)
    q_m3_s = m_dot_kg_s / max(rho_f_kg_m3, 1e-12)
    v = q_m3_s / max(area, 1e-12)
    re = rho_f_kg_m3 * v * d_i / max(mu_f, 1e-12)
    pr = mu_f * cp_f_j_kgk / max(k_f, 1e-12)

    nu_lam = 4.364
    xi = (1.8 * math.log10(max(re, 1.000001)) - 1.5) ** (-2)
    ent = 1.0 + (d_i / max(depth_m, 1e-6)) ** (2.0 / 3.0)
    nu_turb = ((xi / 8.0) * re * pr) / (1.0 + 12.7 * math.sqrt(xi / 8.0) * (pr ** (2.0 / 3.0) - 1.0)) * ent
    gamma = min(1.0, max(0.0, (re - 2300.0) / (10_000.0 - 2300.0)))
    nu_mid = ((0.0308 / 8.0) * 1.0e4 * pr) / (1.0 + 12.7 * math.sqrt(0.0308 / 8.0) * (pr ** (2.0 / 3.0) - 1.0)) * ent
    if re < 2300.0:
        nu = nu_lam
    elif re >= 10_000.0:
        nu = nu_turb
    else:
        nu = (1.0 - gamma) * nu_lam + gamma * nu_mid

    h_film = k_f * nu / max(d_i, 1e-12)
    solid_term = (
        math.log(max(r_po / max(r_pi_m, 1e-12), 1.000001)) / max(k_pipe_w_mk, 1e-12)
        + math.log(max(r_b_m / max(r_po, 1e-12), 1.000001)) / max(k_grout_w_mk, 1e-12)
    )
    denom = (r_po / (max(r_pi_m, 1e-12) * max(h_film, 1e-12))) + r_po * solid_term
    u_val = 1.0 / max(denom, 1e-12)

    t_d = k_res_w_mk * t_flow_s / (max(rho_res_kg_m3 * cp_res_j_kgk, 1e-12) * max(r_b_m**2, 1e-12))
    if t_d > 1.5:
        f_t = (0.4063 + 0.5 * math.log(t_d)) * (1.0 + 0.6 / t_d)
    else:
        rt_d = math.sqrt(max(t_d, 0.0))
        f_t = 1.1281 * rt_d * (1.0 - 0.3 * rt_d)

    x_m = ((m_dot_kg_s * cp_f_j_kgk) * (k_res_w_mk + r_po * u_val * f_t)) / max(
        2.0 * math.pi * r_po * u_val * k_res_w_mk, 1e-12
    )

    n_seg = max(1, int(n_slices))
    dz = depth_m / n_seg
    decay = math.exp(-dz / max(x_m, 1e-12))
    z_mids = np.clip(depth_m - (np.arange(n_seg, dtype=float) + 0.5) * dz, 0.0, depth_m)
    if temp_at_depth_array_fn is not None:
        t_inf_arr = np.asarray(temp_at_depth_array_fn(z_mids), dtype=float)
    else:
        t_inf_arr = np.array([float(temp_at_depth_fn(float(z))) for z in z_mids], dtype=float)

    temp = t_inlet_c
    for t_inf in t_inf_arr:
        temp = float(t_inf) + (temp - float(t_inf)) * decay
    return float(temp)


# ---------------------------------------------------------------------------
# 5. Stateful, Thread-Safe Site Geothermal Plant Evaluator
# ---------------------------------------------------------------------------


class GeothermalPlantModel:
    """Thread-safe binary geothermal ORC plant model bound to one site configuration."""

    def __init__(
        self,
        geo_cfg: GeothermalSiteConfig,
        monthly_mean_temps_c: list[float] | np.ndarray,
        drilling_coeffs: tuple[float, float, float] | None = None,
        *,
        temp_shift_c: float = 0.0,
        egs_mode: bool = False,
    ) -> None:
        self.cfg = geo_cfg
        self.monthly_mean_temps_c = np.asarray(monthly_mean_temps_c, dtype=float)
        if self.monthly_mean_temps_c.shape != (12,):
            raise ValueError(f"Expected 12 monthly mean temperatures, got {self.monthly_mean_temps_c.shape}")

        self.temp_shift_c = float(temp_shift_c)
        self.egs_mode = bool(egs_mode)
        if self.egs_mode:
            # Verbatim GETEM 2016 Tables 8-10 EGS triplet (2 prod : 1 stimulated inj, 500 m, 5% makeup, 40 kg/s)
            self.n_prod_wells: int = EGS_N_PROD_WELLS
            self.n_inj_wells: int = EGS_N_INJ_WELLS
            self.n_wells: int = self.n_prod_wells + self.n_inj_wells
            self.well_distance_m: float = EGS_AVG_DIST_M
            self.subsurface_loss_frac: float = EGS_SUBSURFACE_LOSS_FRAC
            self.max_prod_well_flow_kg_s: float = EGS_MAX_PROD_FLOW_KG_S
            self.stim_cost_per_stim_well_usd: float = EGS_STIM_COST_2012_USD * OILGAS_SUPPORT_2012_TO_2024
            self.well_test_cost_usd: float = EGS_WELL_TEST_2012_USD * OILGAS_SUPPORT_2012_TO_2024
            self.makeup_water_usd_per_acre_ft: float = EGS_MAKEUP_WATER_USD_PER_ACRE_FT
        else:
            self.n_wells = int(geo_cfg.n_wells)
            self.n_prod_wells = max(1, self.n_wells // 2)
            self.n_inj_wells = max(1, self.n_wells - self.n_prod_wells)
            self.well_distance_m = AVG_DIST_M
            self.subsurface_loss_frac = 0.0
            self.max_prod_well_flow_kg_s = MAX_SINGLE_WELL_FLOW_KG_S
            self.stim_cost_per_stim_well_usd = 0.0
            self.well_test_cost_usd = 0.0
            self.makeup_water_usd_per_acre_ft = 0.0

        self.krr = MonotoneRBFKRR(
            alpha=geo_cfg.krr_alpha,
            gamma=geo_cfg.krr_gamma,
            n_constraints=geo_cfg.krr_n_constraints,
        ).fit(np.asarray(geo_cfg.depths_m), np.asarray(geo_cfg.temperatures_c, dtype=float) + self.temp_shift_c)

        self.drilling_coeffs = fit_drilling_cost_quadratic() if drilling_coeffs is None else drilling_coeffs
        self._min_krr_depth = float(min(geo_cfg.depths_m))
        self._t_krr_min = float(self.krr.predict([self._min_krr_depth])[0])

    @classmethod
    def from_site(
        cls,
        site_cfg: GeothermalSiteConfig,
        temp_csv_path: Path,
        *,
        temp_shift_c: float = 0.0,
        egs_mode: bool = False,
    ) -> "GeothermalPlantModel":
        with temp_csv_path.open(newline="", encoding="utf-8") as fp:
            reader = csv.reader(fp)
            next(reader)  # header
            rows = sorted(((int(r[0].strip()), float(r[1].strip())) for r in reader), key=lambda x: x[0])
            temps = [t for _, t in rows]
        return cls(site_cfg, temps, temp_shift_c=temp_shift_c, egs_mode=egs_mode)

    def temp_at_depth(self, depth_m: float) -> float:
        if depth_m >= self._min_krr_depth:
            return float(self.krr.predict([depth_m])[0])
        t_surf = float(self.cfg.surface_temp_c)
        return float(t_surf + (float(depth_m) / max(self._min_krr_depth, 1e-12)) * (self._t_krr_min - t_surf))

    def temp_at_depth_array(self, depths_m: np.ndarray) -> np.ndarray:
        """Vectorized rock temperature evaluation across wellbore axial segments."""
        z = np.asarray(depths_m, dtype=float).reshape(-1)
        t_surf = float(self.cfg.surface_temp_c)
        out = t_surf + (z / max(self._min_krr_depth, 1e-12)) * (self._t_krr_min - t_surf)
        mask = z >= self._min_krr_depth
        if np.any(mask):
            out[mask] = self.krr.predict(z[mask])
        return out

    def estimate_net_power_point(
        self,
        fluid: str,
        t_source_k: float,
        depth_m: float,
        m_dot_brine: float,
        t_sink_k: float,
        t_reinj_min_k: float,
        h_static_m: float,
        rho_res_kg_m3: float | None = None,
        *,
        p3_frac: float | None = None,
    ) -> tuple[float, dict, dict]:
        try:
            cfg = configure_cycle(fluid=fluid, t_source_k=t_source_k, t_sink_k=t_sink_k, p3_frac=p3_frac)
        except ValueError as exc:
            return (
                float("nan"),
                {
                    "error": str(exc),
                    "P_gross_kW": float("nan"),
                    "P_orc_net_kW": float("nan"),
                    "ACC_fans_kW": 0.0,
                    "Prod_pump_kW": 0.0,
                    "Inj_pump_kW": 0.0,
                },
                {"error": str(exc), "is_feasible": False},
            )

        t3 = float(cfg["T3"])
        p1, p3, p4 = float(cfg["P1"]), float(cfg["P3"]), float(cfg["P4"])

        # 1) Working-fluid pump, turbine & internal bubble-point pinch check
        st = _get_fluid_state(fluid)
        wpump_jkg, h1, h2s = pump_work(fluid, p1, p3)
        h2_act = h1 + (h2s - h1) / ETA_PUMP
        st.update(CP.HmassP_INPUTS, float(h2_act), float(p3))
        t2_wf = float(st.T())
        st.update(CP.PQ_INPUTS, float(p3), 0.0)
        t_sat_p3 = float(st.T())
        h_f_p3 = float(st.hmass())

        t_geo_bp_min = t_sat_p3 + DEFAULT_DT_PINCH_EVAP
        if t_source_k <= t_geo_bp_min:
            return (
                float("nan"),
                {
                    "error": "Bubble-point pinch infeasible",
                    "P_gross_kW": float("nan"),
                    "P_orc_net_kW": float("nan"),
                    "ACC_fans_kW": 0.0,
                    "Prod_pump_kW": 0.0,
                    "Inj_pump_kW": 0.0,
                },
                {"error": "Bubble-point pinch infeasible", "is_feasible": False},
            )

        wturb_jkg, h3, _, _ = turbine_work(fluid, t3, p3, p4)
        q_in_kjkg = (h3 - h2_act) / 1000.0
        q_evap_sh_kjkg = (h3 - h_f_p3) / 1000.0
        t_hot_out_min = max(t_reinj_min_k, t2_wf + DEFAULT_DT_PINCH_EVAP)
        m_brine_total = float(self.n_prod_wells) * float(m_dot_brine)
        q_hot_kw = m_brine_total * CP_BRINE_KJ_PER_KG_K * max(0.0, t_source_k - t_hot_out_min)

        if q_in_kjkg <= 0.0 or q_evap_sh_kjkg <= 0.0 or q_hot_kw <= 0.0:
            raise RuntimeError("No feasible working-fluid mass flow")

        # Tighten working-fluid flow by both bubble-point pinch & preheater outlet pinch
        m_wf_bp = m_brine_total * CP_BRINE_KJ_PER_KG_K * (t_source_k - t_geo_bp_min) / q_evap_sh_kjkg
        m_wf_out = q_hot_kw / q_in_kjkg
        m_dot_wf = min(m_wf_bp, m_wf_out)
        if m_dot_wf <= 0.0:
            raise RuntimeError("No feasible working-fluid mass flow")

        t_brine_out_k = t_source_k - (m_dot_wf * q_in_kjkg) / (m_brine_total * CP_BRINE_KJ_PER_KG_K)
        t_geo_bp_k = t_source_k - (m_dot_wf * q_evap_sh_kjkg) / (m_brine_total * CP_BRINE_KJ_PER_KG_K)

        # 2) Pressurized single-phase brine hydraulics (supports 1:1 doublet & 2:1 EGS triplet)
        fluids = compute_brine_properties(t_source_k, t_brine_out_k, sg_reservoir=self.cfg.sg_reservoir)
        well_id_prod_m = pipe_diameter(m_dot_brine, self.cfg.brine_rho_planning_kg_m3)
        m_inj_total = m_brine_total / (1.0 - self.subsurface_loss_frac) if self.subsurface_loss_frac > 0.0 else m_brine_total
        m_inj_per_well = m_inj_total / float(self.n_inj_wells)
        well_id_inj_m = pipe_diameter(m_inj_per_well, self.cfg.brine_rho_planning_kg_m3)

        h_prod_m, prod_dbg = head_production(m_dot_brine, depth_m, well_id_prod_m, h_static_m, fluids)
        h_inj_m, inj_dbg = head_injection(
            m_inj_per_well,
            depth_m,
            well_id_inj_m,
            fluids,
            rho_res_kg_m3=rho_res_kg_m3,
            fixed_static_lift_m=self.cfg.static_lift_m,
        )

        # 3) Gross, ORC net (exclusive of well pumps), and Power Sales (net after well pumps)
        w_net_jkg = wturb_jkg - wpump_jkg
        eta_cycle = w_net_jkg / (h3 - h2_act)
        p_gen_gross_kw = ETA_GEN * (wturb_jkg / 1000.0) * m_dot_wf

        q_rej_kw = m_dot_wf * max(0.0, q_in_kjkg - w_net_jkg / 1000.0)
        p_acc_kw = ACC_KW_PER_KG_AIR * (q_rej_kw / (CP_AIR_KJ_PER_KG_K * ACC_DT_AIR_K))
        p_orc_net_kw = p_gen_gross_kw - (wpump_jkg / 1000.0) * m_dot_wf - p_acc_kw
        p_prod_kw = float(self.n_prod_wells) * pump_power_kw(m_dot_brine, h_prod_m)
        p_inj_kw = float(self.n_inj_wells) * pump_power_kw(m_inj_per_well, h_inj_m)
        p_net_kw = p_orc_net_kw - (p_prod_kw + p_inj_kw)

        # 4) GETEM resource-exergy Second Law efficiency (dead state 10 C, 1 atm; GETEM pp. 91, 121)
        st_w = _get_fluid_state("Water")
        st_w.update(CP.PT_INPUTS, float(fluids.p_prod_pa), float(t_source_k))
        h_brine_in = float(st_w.hmass())
        s_brine_in = float(st_w.smass())
        ae_kj_kg = ((h_brine_in - H0_WATER_10C_1ATM) - T_DEAD_STATE_K * (s_brine_in - S0_WATER_10C_1ATM)) / 1000.0
        eta_ii_getem = (p_orc_net_kw / m_brine_total) / ae_kj_kg if (ae_kj_kg > 0.0 and p_orc_net_kw > 0.0) else float("nan")

        t_hot_eff = 0.5 * (t_source_k + t_brine_out_k)
        t_cond = float(cfg["T_cond"])
        eta_carnot = 1.0 - (t_cond / t_hot_eff) if t_hot_eff > t_cond else float("nan")
        eta_cycle_carnot = (
            max(0.0, min(eta_cycle / max(eta_carnot, 1e-9), 1.0)) if (math.isfinite(eta_carnot) and eta_cycle > 0.0) else float("nan")
        )

        breakdown = {
            "P_gross_kW": float(p_gen_gross_kw),
            "P_orc_net_kW": float(p_orc_net_kw),
            "eta_cycle": float(eta_cycle),
            "q_in_kJkg": float(q_in_kjkg),
            "Q_reject_kW_th": float(q_rej_kw),
            "ACC_fans_kW": float(p_acc_kw),
            "Prod_pump_kW": float(p_prod_kw),
            "Inj_pump_kW": float(p_inj_kw),
        }
        meta = {
            "fluid": fluid,
            "T_brine_in_K": float(t_source_k),
            "T_brine_out_K": float(t_brine_out_k),
            "T_geo_bp_K": float(t_geo_bp_k),
            "dT_pinch_bp_K": float(t_geo_bp_k - t_sat_p3),
            "T_cond_K": float(t_cond),
            "T3_K": float(t3),
            "P1_bar": float(p1 / 1e5),
            "P3_bar": float(p3 / 1e5),
            "WF_mdot_oper_kg_s": float(m_dot_wf),
            "pump_setting_depth_m": float(prod_dbg["pump_setting_depth_m"]),
            "eta_second_law": float(eta_ii_getem),
            "eta_cycle_carnot": float(eta_cycle_carnot),
            "eta_carnot": float(eta_carnot),
            "H_prod_components_m": prod_dbg,
            "H_inj_components_m": inj_dbg,
            "is_feasible": True,
        }
        return float(p_net_kw), breakdown, meta

    def annual_power_by_month(
        self,
        fluid: str,
        depth_m: float,
        m_brine: float,
        *,
        p3_frac: float | None = None,
    ) -> tuple[float, list[dict], dict]:
        pipe_d = pipe_diameter(m_brine, self.cfg.brine_rho_planning_kg_m3)
        # Ramey takes the inner radius (pipe_d / 2.0), not the diameter
        t_source_c = ramey_production_outlet_temp(
            depth_m=depth_m,
            m_dot_kg_s=m_brine,
            r_pi_m=pipe_d / 2.0,
            temp_at_depth_fn=self.temp_at_depth,
            k_res_w_mk=self.cfg.rock_conductivity_w_mk,
            rho_f_kg_m3=self.cfg.fluid_density_kg_m3,
            temp_at_depth_array_fn=self.temp_at_depth_array,
        )
        t_source_k = t_source_c + 273.15
        t_reinj_k = reinjection_setpoint(t_source_k, f=1.0, a_w=self.cfg.silica_water_activity)

        if self.cfg.static_lift_m is not None:
            h_static = float(self.cfg.static_lift_m)
            rho_res = None
        else:
            h_static, s_meta = static_lift_from_density(
                depth_m,
                self.temp_at_depth,
                sg_column=self.cfg.sg_column,
                sg_reservoir=self.cfg.sg_reservoir,
            )
            rho_res = s_meta["rho_res_col_kg_m3"]

        month_cache: dict[float, tuple[float, dict | None, dict | None]] = {}
        monthly_profile: list[dict] = []
        for idx in range(12):
            mean_t_c = float(self.monthly_mean_temps_c[idx])
            t_sink_k = mean_t_c + 273.15
            hours = int(DAYS_ARRAY[idx] * 24)
            key = round(mean_t_c, 6)
            if key not in month_cache:
                try:
                    net_kw, brk, meta = self.estimate_net_power_point(
                        fluid=fluid,
                        t_source_k=t_source_k,
                        depth_m=depth_m,
                        m_dot_brine=m_brine,
                        t_sink_k=t_sink_k,
                        t_reinj_min_k=t_reinj_k,
                        h_static_m=h_static,
                        rho_res_kg_m3=rho_res,
                        p3_frac=p3_frac,
                    )
                    if not math.isfinite(net_kw):
                        net_kw = -100_000.0
                        brk = None
                        meta = None
                except Exception:
                    net_kw = -100_000.0
                    brk = None
                    meta = None
                month_cache[key] = (float(net_kw), brk, meta)

            net_kw, brk, meta = month_cache[key]
            monthly_profile.append(
                {
                    "month": idx + 1,
                    "mean_temp_c": mean_t_c,
                    "T_sink_K": t_sink_k,
                    "T_source_C": t_source_c,
                    "T_source_K": t_source_k,
                    "net_kW": float(net_kw),
                    "brk": brk,
                    "meta": meta,
                    "hours": hours,
                    "monthly_kwh": float(net_kw * hours * OPERATIONAL_FRACTION),
                }
            )

        annual_kwh = float(sum(m["monthly_kwh"] for m in monthly_profile))
        peak_month = max(monthly_profile, key=lambda x: x["net_kW"])

        if peak_month["meta"] is not None:
            try:
                _, _, ref_meta = self.estimate_net_power_point(
                    fluid=fluid,
                    t_source_k=t_source_k,
                    depth_m=depth_m,
                    m_dot_brine=m_brine,
                    t_sink_k=T_DEAD_STATE_K,
                    t_reinj_min_k=t_reinj_k,
                    h_static_m=h_static,
                    rho_res_kg_m3=rho_res,
                    p3_frac=p3_frac,
                )
                eta_10c = ref_meta.get("eta_second_law")
                if eta_10c is not None and math.isfinite(float(eta_10c)) and (0.0 < float(eta_10c) < 1.0):
                    peak_meta = dict(peak_month["meta"])
                    peak_meta["eta_second_law_ref_10c"] = float(eta_10c)
                    peak_month["meta"] = peak_meta
            except Exception:
                pass

        return annual_kwh, monthly_profile, peak_month

    def drilled_well_count(self, *, failed_well_mult: float = 1.0) -> float:
        """Total wells drilled including failed wells.

        In verbatim GETEM 2016 App. A5 p. 62 ("Injection Well Only Stimulated"):
          n_drilled = n_prod / DSR + n_inj / (DSR * SSR) = 2/0.90 + 1/(0.90*0.75) = 3.7037.
        In hydrothermal mode, returns `n_wells * failed_well_mult`.
        """
        if self.egs_mode:
            base_drilled = (
                float(self.n_prod_wells) / EGS_DRILL_SUCCESS_RATE
                + float(self.n_inj_wells) / (EGS_DRILL_SUCCESS_RATE * EGS_STIM_SUCCESS_RATE)
            )
            return float(base_drilled * float(failed_well_mult))
        return float(self.n_wells * float(failed_well_mult))

    def failed_well_capex(self, depth_m: float, *, failed_well_mult: float = 1.0) -> float:
        """Unscaled CAPEX of failed/abandoned wells and failed stimulations excluded from O&M (GETEM App. A10 p. 102)."""
        single_well_usd = predict_well_drilling_musd(depth_m, self.drilling_coeffs) * 1e6
        n_drilled = self.drilled_well_count(failed_well_mult=failed_well_mult)
        drilling_total = single_well_usd * n_drilled - max(0.0, n_drilled - 1.0) * DRILL_MOBILIZATION_USD
        drilling_operating = single_well_usd * float(self.n_wells) - max(0, self.n_wells - 1) * DRILL_MOBILIZATION_USD
        failed_drilling = max(0.0, drilling_total - drilling_operating)
        failed_stim = 0.0
        if self.egs_mode:
            n_inj_stim = float(self.n_inj_wells) / EGS_STIM_SUCCESS_RATE
            failed_stim = max(0.0, n_inj_stim - float(self.n_inj_wells)) * self.stim_cost_per_stim_well_usd
        return float(failed_drilling + failed_stim)

    def capex(
        self,
        depth_m: float,
        m_brine: float,
        power_kw: float,
        meta: dict | None,
        breakdown: dict | None,
        *,
        failed_well_mult: float = 1.0,
    ) -> tuple[float, float, float]:
        """Return (total_capex, geo_wellfield_capex, orc_surface_capex) for hydrothermal doublet or GETEM EGS triplet."""
        single_well_usd = predict_well_drilling_musd(depth_m, self.drilling_coeffs) * 1e6
        n_drilled = self.drilled_well_count(failed_well_mult=failed_well_mult)
        drilling = single_well_usd * n_drilled - max(0.0, n_drilled - 1.0) * DRILL_MOBILIZATION_USD
        # Verbatim GETEM Table 8 & App. A5 EGS stimulation (injection wells / 75% SSR) + extended well test ($500K)
        egs_stim_and_test = 0.0
        if self.egs_mode:
            n_inj_stimulated = float(self.n_inj_wells) / EGS_STIM_SUCCESS_RATE
            egs_stim_and_test = n_inj_stimulated * self.stim_cost_per_stim_well_usd + self.well_test_cost_usd

        pipe_d = pipe_diameter(m_brine, self.cfg.brine_rho_planning_kg_m3)
        d_pump_m = float(meta["pump_setting_depth_m"]) if (meta is not None and "pump_setting_depth_m" in meta) else 0.0
        well = well_capex(
            d_pump_m,
            diameter_m=pipe_d,
            distance_m=self.well_distance_m,
            n_wells=self.n_wells,
            n_prod_wells=self.n_prod_wells,
            breakdown=breakdown,
        )
        geo_capex = drilling + egs_stim_and_test + well

        p_orc_kw = float(breakdown["P_orc_net_kW"]) if (breakdown is not None and "P_orc_net_kW" in breakdown) else float(power_kw)
        if p_orc_kw <= 0.0 or meta is None or breakdown is None:
            orc_capex = 100_000_000.0
        else:
            try:
                orc_capex = orc_surface_capex(p_orc_kw, meta, breakdown)
            except ValueError:
                orc_capex = 100_000_000.0
        return float(geo_capex + orc_capex), float(geo_capex), float(orc_capex)

    def yearly_om(
        self,
        power_kw: float,
        orc_capex: float,
        geo_capex: float,
        *,
        m_brine_prod_per_well: float = 0.0,
        depth_m: float | None = None,
        failed_well_mult: float = 1.0,
        capex_mult: float = 1.0,
    ) -> tuple[float, float, float, float]:
        """Annual geothermal O&M (2024 USD/yr) per GEOPHIRES v2 Eq. 22, GETEM App. A10, and EGS makeup water.

        Per GETEM App. A10 p. 102, failed/abandoned well costs are excluded from the 1.0%/yr
        wellfield O&M base whenever `depth_m` is supplied.
        Source: https://doi.org/10.1186/s40517-019-0119-6; GETEM Table 10 & pp. 102-103 ($300/acre-ft, no PPI).
        """
        try:
            labor = labor_costs(power_mw=power_kw / 1000.0)
        except Exception:
            labor = 100_000_000.0
        makeup_water_om = 0.0
        if self.subsurface_loss_frac > 0.0 and m_brine_prod_per_well > 0.0:
            m_total = float(self.n_prod_wells) * float(m_brine_prod_per_well)
            m_inj_total = m_total / (1.0 - self.subsurface_loss_frac)
            m_loss_kg_s = m_inj_total - m_total
            vol_m3_yr = (m_loss_kg_s / 1000.0) * (8760.0 * 3600.0 * OPERATIONAL_FRACTION)
            acre_ft_yr = vol_m3_yr / M3_PER_ACRE_FT
            makeup_water_om = acre_ft_yr * self.makeup_water_usd_per_acre_ft
        om_geo_base = float(geo_capex)
        if depth_m is not None and (self.egs_mode or float(failed_well_mult) != 1.0):
            om_geo_base = max(
                0.0,
                om_geo_base - self.failed_well_capex(depth_m, failed_well_mult=failed_well_mult) * float(capex_mult),
            )
        well_om = 0.01 * om_geo_base + 0.25 * labor + makeup_water_om
        plant_om = 0.015 * orc_capex + 0.75 * labor
        return float(well_om + plant_om), float(well_om), float(plant_om), float(labor)


def active_fluids() -> tuple[str, ...]:
    """Read the common production fluid policy, defaulting to the full comparison set."""
    import json
    import os
    from pathlib import Path

    path = os.environ.get("MINE_FLUID_POLICY")
    if path is None:
        return tuple(COMMON_FLUIDS)
    restricted = json.loads(Path(path).read_text())["exclude_high_gwp"]
    if not isinstance(restricted, bool):
        raise ValueError("exclude_high_gwp must be a JSON boolean")
    return tuple(f for f in COMMON_FLUIDS if not restricted or f not in ("R245fa", "R134a"))
