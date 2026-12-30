"""Stage 1A & 1B: Wind resource Weibull fitting and turbine Differential Evolution optimizer.

Pipeline outputs written to `site.stage1_dir`:
  - `weibull_parameters_summary.csv` (monthly k, c, calm fraction, station air density, KS/RMSE)
  - `optimized_turbine.json` (optimal radius R, rated power P_r, hub height H, AEP, CAPEX, O&M, LCA)

Primary Sources:
  - Hybrid calm-fraction Weibull (`F(v) = f0 + (1 - f0) * F_weib(v)`):
    Takle & Brown (1978), J. Appl. Meteorol. 17(4), 556-559
    https://doi.org/10.1175/1520-0450(1978)017<0556:NOTUOW>2.0.CO;2
  - Empirical Weibull fitting & RMSE context:
    https://www.nature.com/articles/s41598-025-90583-2#Sec2
    https://www.sciencedirect.com/science/article/pii/S2352484721010969
  - Vertical wind-profile shear extrapolation (10 m AGL -> hub height):
    Justus & Mikhail (1976), Geophys. Res. Lett. 3(5), 261-264
    https://doi.org/10.1029/GL003i005p00261
  - Air density normalization (`rho = P / (R_dry * T_K)`): IEC 61400-12-1
  - Onshore turbine RNA, foundation, installation & O&M (2002 -> 2024 USD + Wright's Law):
    Fingersh, Hand & Laxson (2006), NREL/TP-500-40566, https://doi.org/10.2172/897434
  - Linear multi-MW BOS scaling (2023 -> 2024 USD, replacing 2002 cubics above 5 MW):
    Stehly, Duffy & Mulas Hernando (2024), NREL/PR-5000-91775, https://doi.org/10.2172/2479271
    Supported by LandBOSSE: Eberle et al. (2019), NREL/TP-6A20-72201, https://doi.org/10.2172/1569457;
    Key, Roberts & Eberle (2022), Wind Eng. 46(3), https://doi.org/10.1177/0309524X211060234
  - Non-linear tall-tower scaling (`19.828 * H^2.0282` at $2.9/kg 2015 -> 2024 USD):
    Moné et al. (2017), NREL/TP-6A20-66861, https://doi.org/10.2172/1351062 (WISDEM 2015)
    Lantz et al. (2019), NREL/TP-5000-73629, https://doi.org/10.2172/1515397
  - Commercial cold-climate / tall-tower bounds (`P_r <= 7 MW`, `H_hub <= 175 m`):
    Enercon E-175 EP5 (6-7 MW, 112-175 m hub); Vestas V162-6.2/7.2 MW (119-169 m, -30 C CCS);
    Nordex N163/5.X-6.X & N175/6.X (164-179 m; 168 m hybrid towers at Karahka, Finland)
  - Wind lifecycle GHG intensity (50 m reference speed):
    Padey et al. (2012), J. Ind. Ecol. 16(s1), S28-S38
    https://onlinelibrary.wiley.com/doi/epdf/10.1111/j.1530-9290.2012.00466.x
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from multiprocessing.pool import ThreadPool
from pathlib import Path
from typing import Any

import numba
import numpy as np
import pandas as pd
from numpy.polynomial.chebyshev import chebval
from numpy.polynomial.legendre import leggauss
from pymoo.algorithms.soo.nonconvex.de import DE
from pymoo.core.problem import Problem
from pymoo.operators.sampling.lhs import LHS
from pymoo.optimize import minimize
from pymoo.termination.default import DefaultSingleObjectiveTermination
from pymoo.termination.robust import RobustTermination
from pymoo.termination.xtol import DesignSpaceTermination
from scipy.stats import kstest

from mine_energy.config import SiteConfig
from mine_energy.economics import (
    DAYS_ARRAY,
    DAYS_IN_MONTH,
    DEFAULT_DISCOUNT_RATE,
    DEFAULT_LIFETIME_YEARS,
    MONTH_ABBR,
    MONTHS_ORDERED,
    calculate_lcoe,
    crf,
)
from mine_energy.models import wind as wind_mod
from mine_energy.optimization.stage1_wind_kernel import (
    eval_turbine_batch_numba,
    eval_turbine_empirical_batch_numba,
)

# ===========================================================================
# Stage 1A: Monthly Hybrid Calm-Fraction Weibull Fitting (DE over CDF RMSE)
# ===========================================================================


class _WeibullFitProblem(Problem):
    """Vectorized 2-variable DE problem fitting Weibull (k, c) to empirical CDF."""

    def __init__(self, sorted_speeds: np.ndarray, ecdf: np.ndarray, **kwargs: Any) -> None:
        kwargs.pop("elementwise_runner", None)
        super().__init__(
            n_var=2,
            n_obj=1,
            xl=np.array([0.5, 0.5]),
            xu=np.array([10.0, 30.0]),
            **kwargs,
        )
        self.sorted_speeds = np.ascontiguousarray(sorted_speeds, dtype=np.float64)
        self.ecdf = np.ascontiguousarray(ecdf, dtype=np.float64)

    def _evaluate(self, X: np.ndarray, out: dict, *args: Any, **kwargs: Any) -> None:
        X_arr = np.atleast_2d(X)
        k = X_arr[:, 0:1]
        c = X_arr[:, 1:2]
        cdf = 1.0 - np.exp(-((self.sorted_speeds[None, :] / c) ** k))
        rmse = np.sqrt(np.mean((self.ecdf[None, :] - cdf) ** 2, axis=1))
        out["F"] = rmse[:, None]


def _lookup_month_value(mapping: Mapping[Any, Any], month_num: int, month_name: str) -> Any:
    """Look up a monthly override value keyed by 1..12, full month name, or 3-letter abbr."""
    abbr = MONTH_ABBR[month_num]
    for key in (
        month_num,
        month_name,
        abbr,
        month_name.lower(),
        abbr.upper(),
        str(month_num),
    ):
        if key in mapping:
            return mapping[key]
    raise KeyError(f"Missing month {month_name!r} (index {month_num}) in override mapping")


def _normalize_weibull_override(
    raw: Mapping[Any, tuple[float, float]],
) -> dict[str, tuple[float, float]]:
    """Normalize a monthly Weibull override dict to canonical full month names."""
    out: dict[str, tuple[float, float]] = {}
    for month_num, month_name in enumerate(MONTHS_ORDERED, start=1):
        k_val, c_val = _lookup_month_value(raw, month_num, month_name)
        out[month_name] = (float(k_val), float(c_val))
    return out


def fit_site_weibull(
    site: SiteConfig,
    *,
    threads: int = 8,
    seed: int = 1,
    verbose: bool = False,
    wind_speeds_override: Mapping[int | str, np.ndarray] | None = None,
    out_dir: Path | None = None,
) -> pd.DataFrame:
    """Fit monthly hybrid calm-fraction Weibull (k, c) from ECCC CSVs and save summary CSV."""
    target_dir = site.stage1_dir if out_dir is None else Path(out_dir)
    target_dir.mkdir(parents=True, exist_ok=True)

    def _fit_month(item: tuple[int, str]) -> dict[str, Any]:
        month_num, month_name = item
        csv_path = site.wind_months_dir / f"{MONTH_ABBR[month_num]}.csv"

        # 1. Load hourly ECCC wind speeds (or a bootstrap override) & station air density (IEC 61400-12-1)
        if wind_speeds_override is not None:
            raw_speeds = np.asarray(_lookup_month_value(wind_speeds_override, month_num, month_name), dtype=float)
            speeds = raw_speeds[np.isfinite(raw_speeds) & (raw_speeds >= 0.0)]
        else:
            speeds = wind_mod.load_speeds_from_eccc_csv(csv_path)
        if speeds.size == 0:
            raise ValueError(f"No valid wind speed samples for {site.site_id} {month_name}")
        calm_frac = float(np.mean(speeds == 0.0))
        rho_stn = (
            wind_mod.load_monthly_air_density_from_eccc_csv(csv_path)
            if csv_path.is_file()
            else wind_mod.RHO_AIR_0
        )

        # 2. Separate calm point mass (v = 0) and fit continuous (k, c) on v > 0 (Takle & Brown 1978)
        fit_speeds = speeds[speeds > 0.0] if np.any(speeds > 0.0) else speeds
        sorted_speeds = np.sort(fit_speeds)
        ecdf = (np.arange(1, sorted_speeds.size + 1, dtype=float) - 0.5) / float(sorted_speeds.size)

        # 3. Optimize (k, c) via Differential Evolution on empirical CDF RMSE
        problem = _WeibullFitProblem(sorted_speeds, ecdf)
        algo = DE(pop_size=50, variant="DE/rand/1/bin", CR=0.9, F=0.8)
        term = RobustTermination(DesignSpaceTermination(tol=1e-3), period=200)
        res = minimize(problem, algo, term, seed=seed, save_history=False, verbose=verbose)

        best_k, best_c = float(res.X[0]), float(res.X[1])
        best_rmse = float(res.F[0])
        ks_stat, ks_p = kstest(fit_speeds, lambda v: 1.0 - np.exp(-((v / best_c) ** best_k)))
        q_weib = best_c * ((-np.log(1.0 - ecdf)) ** (1.0 / best_k))
        # Exact 1D Wasserstein-1 distance on equal-N sorted samples & quantiles (avoids SciPy vecdot FP warning)
        w1 = float(np.mean(np.abs(sorted_speeds - q_weib)))

        return {
            "Month": month_name,
            "k": best_k,
            "c": best_c,
            "Calm Fraction": calm_frac,
            "Mean Air Density (kg/m3)": rho_stn,
            "RMSE": best_rmse,
            "Wasserstein-1 (m/s)": w1,
            "Mean (m/s)": float(np.mean(speeds)),
            "Std Dev (m/s)": float(np.std(speeds)),
            "Observed Max Speed (m/s)": float(np.max(speeds)),
            "Weibull Vmax Quantile (m/s)": wind_mod.weibull_vmax_quantile(
                best_k,
                best_c,
                hours_per_month=DAYS_IN_MONTH[month_name] * 24.0,
                calm_frac=calm_frac,
            ),
            "KS D-statistic": float(ks_stat),
            "KS p-value": float(ks_p),
        }

    # Fit all 12 months concurrently across threads (NumPy releases GIL)
    month_items = list(enumerate(MONTHS_ORDERED, start=1))
    n_workers = max(1, min(int(threads), 12))
    if n_workers > 1:
        with ThreadPool(n_workers) as pool:
            rows = pool.map(_fit_month, month_items)
    else:
        rows = [_fit_month(item) for item in month_items]

    df = pd.DataFrame(rows)
    df.to_csv(target_dir / "weibull_parameters_summary.csv", index=False)
    return df


# ===========================================================================
# Stage 1B: Onshore Wind Turbine DE Optimizer (Minimizes Standalone LCOE)
# ===========================================================================


# Stage 2 choices: each rated-power class keeps the lowest-LCOE turbine and two higher
# capacity-factor turbines. The 2.5 and 4.75 MW class limits split the 0.75-7 MW search range.
# System studies value low specific power and tall towers beyond standalone LCOE:
#   Hirth & Mueller (2016), Energy Economics; Johansson et al. (2017), Energy;
#   Hodel et al. (2024), Wind Energy, https://doi.org/10.1002/we.2900
RATED_POWER_CLASSES_KW = {"small": (750.0, 2500.0), "medium": (2500.0, 4750.0), "large": (4750.0, 7000.0)}
# Fraction of the attainable capacity-factor gain above the lowest-LCOE turbine of the class.
# The last 2% is excluded because the exact maximum leaves the rating and cost undetermined.
CAPACITY_FACTOR_LEVELS = (0.0, 0.5, 0.98)


def _same_turbine(a, b):
    """Neighbouring classes can return one machine twice, on either side of their shared limit."""
    return (abs(a["Best Rated Power (kW)"] / b["Best Rated Power (kW)"] - 1) < 0.05
            and abs(a["Capacity Factor"] / b["Capacity Factor"] - 1) < 0.02)


class _TurbineOptProblem(Problem):
    """3-variable [R (m), P_r (kW), H_hub (m)], 1-objective (LCOE), 3-constraint turbine problem.

    Constraints:
      - g1 <= 0: Aerodynamic mechanical power at V_rated must meet or exceed generator rating P_r.
      - g2 <= 0: Blade-tip ground clearance (R + min_clearance_m <= H_hub).
      - g3 <= 0: Rotor specific-power floor (P_r / (pi*R^2) >= MIN_SPECIFIC_POWER_W_M2).
      - g4 <= 0: Capacity-factor floor, only with `min_capacity_factor`.
    """

    def __init__(
        self,
        monthly_weibull: dict[str, tuple[float, float]],
        *,
        h0_m: float,
        min_clearance_m: float,
        coeffs: tuple[np.ndarray, np.ndarray],
        discount_rate: float,
        lifetime: int,
        monthly_calm_frac: dict[str, float] | None = None,
        monthly_rho_stn: dict[str, float] | None = None,
        loss_fraction: float = 0.0,
        capex_mult: float = 1.0,
        use_empirical_hellmann: bool = False,
        empirical_weather: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None,
        rated_power_class_kw: tuple[float, float] = (750.0, 7000.0),
        min_capacity_factor: float | None = None,
        maximize_capacity_factor: bool = False,
        **kwargs: Any,
    ) -> None:
        kwargs.pop("elementwise_runner", None)
        super().__init__(
            n_var=3,
            n_obj=1,
            n_ieq_constr=3 + int(min_capacity_factor is not None),
            # Bounds aligned with modern multi-MW cold-climate onshore platforms:
            # P_r <= 7 MW & H_hub <= 175 m (Enercon E-175 EP5, Vestas V162-7.2, Nordex N163/N175)
            # The WindPACT 750 kW reference sets the design floor. Cp curves start at 2.3 MW.
            # https://www.nrel.gov/docs/fy18osti/67667.pdf (Table 2)
            xl=np.array([1.0, rated_power_class_kw[0], 20.0]),
            xu=np.array([100.0, rated_power_class_kw[1], 175.0]),
            **kwargs,
        )
        self.monthly_weibull = monthly_weibull
        self.h0_m = float(h0_m)
        self.min_clearance_m = float(min_clearance_m)
        self.coeffs = coeffs
        self.discount_rate = float(discount_rate)
        self.lifetime = int(lifetime)
        self.monthly_calm_frac = monthly_calm_frac
        self.monthly_rho_stn = monthly_rho_stn
        self.loss_fraction = float(loss_fraction)
        self.capex_mult = float(capex_mult)
        self.use_empirical_hellmann = bool(use_empirical_hellmann)
        self.min_capacity_factor = min_capacity_factor
        self.maximize_capacity_factor = maximize_capacity_factor
        self._empirical_weather = empirical_weather
        if empirical_weather is not None:
            _, t_c_hr, p_kpa_hr = empirical_weather
            rho_hr = (p_kpa_hr * 1000.0) / (wind_mod.R_DRY_AIR * (t_c_hr + 273.15))
            self.rho_stn_mean = float(np.mean(rho_hr))
        elif monthly_rho_stn:
            self.rho_stn_mean = float(np.mean(list(monthly_rho_stn.values())))
        else:
            self.rho_stn_mean = wind_mod.RHO_AIR_0

        # Precompute contiguous monthly arrays and 128-pt Gauss-Legendre Chebyshev nodes for Numba kernel
        self._k0_arr = np.array([monthly_weibull[m][0] for m in MONTHS_ORDERED], dtype=np.float64)
        self._c0_arr = np.array([monthly_weibull[m][1] for m in MONTHS_ORDERED], dtype=np.float64)
        self._calm_arr = np.array(
            [float(monthly_calm_frac[m]) if monthly_calm_frac else 0.0 for m in MONTHS_ORDERED],
            dtype=np.float64,
        )
        self._rho_stn_arr = np.array(
            [float(monthly_rho_stn[m]) if monthly_rho_stn else wind_mod.RHO_AIR_0 for m in MONTHS_ORDERED],
            dtype=np.float64,
        )
        self._hours_arr = np.ascontiguousarray(DAYS_ARRAY * 24.0, dtype=np.float64)
        self._month_hours_int = np.ascontiguousarray(
            [int(DAYS_IN_MONTH[m]) * 24 for m in MONTHS_ORDERED], dtype=np.int64
        )

        nodes, weights = leggauss(128)
        half = 0.5 * (wind_mod.V_RATED - wind_mod.V_CUT_IN)
        mid = 0.5 * (wind_mod.V_RATED + wind_mod.V_CUT_IN)
        self._v_gl = np.ascontiguousarray(half * nodes + mid, dtype=np.float64)
        self._w_gl = np.ascontiguousarray(half * weights, dtype=np.float64)

        x_gl = wind_mod.scale_to_cheb(self._v_gl)
        a_c, b_c = coeffs
        self._cheb_a = np.ascontiguousarray(a_c, dtype=np.float64)
        self._cheb_b = np.ascontiguousarray(b_c, dtype=np.float64)
        self._cp_a_gl = np.ascontiguousarray(chebval(x_gl, a_c), dtype=np.float64)
        self._cp_b_gl = np.ascontiguousarray(chebval(x_gl, b_c), dtype=np.float64)
        x_rated = float(wind_mod.scale_to_cheb(wind_mod.V_RATED))
        self._cp_a_rated = float(chebval(x_rated, a_c))
        self._cp_b_rated = float(chebval(x_rated, b_c))
        self._crf_val = float(crf(self.discount_rate, self.lifetime))

    def _evaluate(self, X: np.ndarray, out: dict, *args: Any, **kwargs: Any) -> None:
        is_1d = np.ndim(X) == 1
        X_arr = np.ascontiguousarray(np.atleast_2d(X), dtype=np.float64)
        ppi = wind_mod.PPI_2002_2024
        if self._empirical_weather is not None:
            v_10m_hr, t_c_hr, p_kpa_hr = self._empirical_weather
            F, G, aep = eval_turbine_empirical_batch_numba(
                X_arr,
                v_10m_hr,
                t_c_hr,
                p_kpa_hr,
                self._k0_arr,
                self._c0_arr,
                self._month_hours_int,
                self._cheb_a,
                self._cheb_b,
                self._cp_a_rated,
                self._cp_b_rated,
                self.h0_m,
                self.min_clearance_m,
                self.rho_stn_mean,
                self._crf_val,
                ppi["blade"],
                ppi["gearbox"],
                ppi["low_speed_shaft"],
                ppi["main_bearings"],
                ppi["mechanical_brake"],
                ppi["generator"],
                ppi["vfd"],
                ppi["electrical_connection"],
                ppi["pitch"],
                ppi["yaw"],
                ppi["control_safety"],
                ppi["hydraulic_cooling"],
                ppi["hub"],
                ppi["nose_cone"],
                ppi["mainframe"],
                ppi["nacelle_cover"],
                ppi["installation"],
                ppi["foundation"],
                wind_mod.BOS_LINEAR_2024_USD_PER_KW,
                wind_mod.WISDEM_TOWER_USD_COEFF_2024,
                wind_mod.WISDEM_TOWER_MASS_EXP,
                wind_mod.TECH_MULT_CAPEX,
                wind_mod.TECH_MULT_OPEX,
                wind_mod.CPI_2002_2024,
                self.loss_fraction,
                self.capex_mult,
                self.use_empirical_hellmann,
            )
        else:
            F, G, aep = eval_turbine_batch_numba(
                X_arr,
                self._k0_arr,
                self._c0_arr,
                self._calm_arr,
                self._rho_stn_arr,
                self._hours_arr,
                self._v_gl,
                self._w_gl,
                self._cp_a_gl,
                self._cp_b_gl,
                self._cp_a_rated,
                self._cp_b_rated,
                self.h0_m,
                self.min_clearance_m,
                self.rho_stn_mean,
                self._crf_val,
                ppi["blade"],
                ppi["gearbox"],
                ppi["low_speed_shaft"],
                ppi["main_bearings"],
                ppi["mechanical_brake"],
                ppi["generator"],
                ppi["vfd"],
                ppi["electrical_connection"],
                ppi["pitch"],
                ppi["yaw"],
                ppi["control_safety"],
                ppi["hydraulic_cooling"],
                ppi["hub"],
                ppi["nose_cone"],
                ppi["mainframe"],
                ppi["nacelle_cover"],
                ppi["installation"],
                ppi["foundation"],
                wind_mod.BOS_LINEAR_2024_USD_PER_KW,
                wind_mod.WISDEM_TOWER_USD_COEFF_2024,
                wind_mod.WISDEM_TOWER_MASS_EXP,
                wind_mod.TECH_MULT_CAPEX,
                wind_mod.TECH_MULT_OPEX,
                wind_mod.CPI_2002_2024,
                self.loss_fraction,
                self.capex_mult,
                self.use_empirical_hellmann,
            )
        capacity_factor = aep / (8760.0 * X_arr[:, 1])
        out["capacity_factor"] = capacity_factor
        if self.min_capacity_factor is not None:
            G = np.column_stack((G, self.min_capacity_factor - capacity_factor))
        if self.maximize_capacity_factor:
            F = -capacity_factor[:, None]
        if is_1d:
            out["F"] = [float(F[0, 0])]
            out["G"] = [float(g) for g in G[0]]
        else:
            out["F"] = F
            out["G"] = G


def _preload_empirical_weather(
    site: SiteConfig,
    wind_speeds_override: Mapping[int | str, np.ndarray] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Load 8,760-h gap-filled (v_10m_ms, temp_c, press_kpa) arrays for direct empirical Stage 1B."""
    from mine_energy.models.dispatch import _fill_month_grid

    v_chunks: list[np.ndarray] = []
    t_chunks: list[np.ndarray] = []
    p_chunks: list[np.ndarray] = []
    for m_idx, month_name in enumerate(MONTHS_ORDERED, start=1):
        n_days = DAYS_IN_MONTH[month_name]
        n_hrs = n_days * 24
        csv_path = site.wind_months_dir / f"{MONTH_ABBR[m_idx]}.csv"
        grid_w = np.full((n_days, 24), np.nan, dtype=np.float64)
        grid_t = np.full((n_days, 24), np.nan, dtype=np.float64)
        grid_p = np.full((n_days, 24), np.nan, dtype=np.float64)
        if csv_path.is_file():
            df = pd.read_csv(
                csv_path,
                usecols=["Day", "Time (LST)", "Wind Spd (km/h)", "Temp (°C)", "Stn Press (kPa)"],
            )
            days_col = pd.to_numeric(df["Day"], errors="coerce").to_numpy()
            hours_col = pd.to_numeric(df["Time (LST)"].astype(str).str.split(":").str[0], errors="coerce").to_numpy()
            speeds_ms = pd.to_numeric(df["Wind Spd (km/h)"], errors="coerce").to_numpy(dtype=float) / 3.6
            temps_c = pd.to_numeric(df["Temp (°C)"], errors="coerce").to_numpy(dtype=float)
            press_kpa = pd.to_numeric(df["Stn Press (kPa)"], errors="coerce").to_numpy(dtype=float)
            for d_val, h_val, spd, tc, pkpa in zip(days_col, hours_col, speeds_ms, temps_c, press_kpa):
                if np.isnan(d_val) or np.isnan(h_val):
                    continue
                d_i, h_i = int(d_val), int(h_val)
                if 1 <= d_i <= n_days and 0 <= h_i <= 23:
                    if not np.isnan(spd):
                        grid_w[d_i - 1, h_i] = max(spd, 0.0)
                    if not np.isnan(tc) and tc > -273.15:
                        grid_t[d_i - 1, h_i] = tc
                    if not np.isnan(pkpa) and pkpa > 0.0:
                        grid_p[d_i - 1, h_i] = pkpa

        if wind_speeds_override is not None:
            raw_v = np.asarray(_lookup_month_value(wind_speeds_override, m_idx, month_name), dtype=float).reshape(-1)
            if raw_v.size >= n_hrs:
                v_10m = np.where(np.isfinite(raw_v[:n_hrs]) & (raw_v[:n_hrs] >= 0.0), raw_v[:n_hrs], 0.0)
            else:
                padded = np.full(n_hrs, np.nan, dtype=float)
                padded[: raw_v.size] = raw_v
                v_10m = _fill_month_grid(padded.reshape(n_days, 24), min_val=0.0, default_val=0.0)
        else:
            v_10m = _fill_month_grid(grid_w, min_val=0.0, default_val=0.0)

        v_chunks.append(v_10m)
        t_chunks.append(_fill_month_grid(grid_t, min_val=None, default_val=15.0))
        p_chunks.append(_fill_month_grid(grid_p, min_val=50.0, default_val=101.325))

    return (
        np.ascontiguousarray(np.concatenate(v_chunks), dtype=np.float64),
        np.ascontiguousarray(np.concatenate(t_chunks), dtype=np.float64),
        np.ascontiguousarray(np.concatenate(p_chunks), dtype=np.float64),
    )


def empirical_wind_intensity(v10_hr, monthly_weibull, h0_m, lifetime, loss_frac, use_empirical_hellmann):
    h_ratio_50 = 50.0 / h0_m
    v50_sum = 0.0
    n_tot = 0
    offset = 0
    for m in MONTHS_ORDERED:
        n_hrs = int(DAYS_IN_MONTH[m]) * 24
        v_slice = v10_hr[offset : offset + n_hrs]
        k0_m, c0_m = monthly_weibull[m]
        if use_empirical_hellmann:
            v50_m = np.where(v_slice > 0.0, v_slice * (h_ratio_50**wind_mod.HELLMANN_ALPHA), 0.0)
        else:
            alpha_m = wind_mod.shear_coefficient(c0_m, h0_m)
            c_adj_m = wind_mod.compute_c(50.0, c0_m, h0_m, alpha_m)
            k_adj_m = wind_mod.compute_k(50.0, k0_m, h0_m)
            v50_m = np.where(v_slice > 0.0, c_adj_m * ((v_slice / c0_m) ** (k0_m / k_adj_m)), 0.0)
        v50_sum += float(np.sum(v50_m))
        n_tot += n_hrs
        offset += n_hrs
    v_mean_50m = v50_sum / max(n_tot, 1)
    ei_gross = wind_mod.intensity_g_per_kwh(v_mean_50m, lifetime=float(lifetime))
    intensity = ei_gross / max(1.0 - float(loss_frac), 1e-6)
    return intensity, v_mean_50m


def _optimize_turbine_classes(problem_kwargs, winner, seed, verbose):
    """Lowest-LCOE turbines at rising capacity factor in each rated-power class."""
    def solve(**kwargs):
        res = minimize(_TurbineOptProblem(**problem_kwargs, **kwargs), DE(pop_size=60, F=0.6, CR=0.9, sampling=LHS()),
                       DefaultSingleObjectiveTermination(ftol=1e-6, xtol=1e-4, period=20, n_max_gen=200),
                       seed=seed, save_history=False, verbose=verbose)
        if res.X is None:
            raise RuntimeError(f"No feasible turbine for {kwargs}")
        return tuple(map(float, res.X))

    def capacity_factor(x):
        out = {}
        _TurbineOptProblem(**problem_kwargs)._evaluate(np.array(x), out)
        return float(out["capacity_factor"][0])

    designs = []
    for name, limits in RATED_POWER_CLASSES_KW.items():
        cheapest = winner if limits[0] <= winner[1] <= limits[1] else solve(rated_power_class_kw=limits)
        highest = solve(rated_power_class_kw=limits, maximize_capacity_factor=True)
        base, gain = capacity_factor(cheapest), capacity_factor(highest) - capacity_factor(cheapest)
        for level in CAPACITY_FACTOR_LEVELS:
            x = cheapest if level == 0 else solve(rated_power_class_kw=limits, min_capacity_factor=base + level * gain)
            designs.append((x, name, level))
    return designs


def optimize_site_turbine(
    site: SiteConfig,
    *,
    threads: int = 8,
    seed: int = 1,
    discount_rate: float = DEFAULT_DISCOUNT_RATE,
    lifetime: int = DEFAULT_LIFETIME_YEARS,
    keep_alternatives: bool = True,
    verbose: bool = False,
    loss_fraction: float = 0.0,
    use_empirical_hellmann: bool = False,
    use_empirical_hourly: bool = False,
    wind_speeds_override: Mapping[int | str, np.ndarray] | None = None,
    weibull_override: Mapping[int | str, tuple[float, float]] | None = None,
    fixed_design: tuple[float, float, float] | None = None,
    fixed_alternatives: Sequence[tuple[float, float, float]] = (),
    capex_mult: float = 1.0,
    out_dir: Path | None = None,
) -> dict[str, Any]:
    """Run Stage 1B wind turbine DE (or fixed reference design) and write `optimized_turbine.json`."""
    loss_frac = float(loss_fraction)
    if not (0.0 <= loss_frac < 1.0):
        raise ValueError(f"loss_fraction must be in [0.0, 1.0), got {loss_fraction}")
    cap_mult = float(capex_mult)
    if cap_mult < 0.0:
        raise ValueError(f"capex_mult must be non-negative, got {capex_mult}")

    target_dir = site.stage1_dir if out_dir is None else Path(out_dir)
    target_dir.mkdir(parents=True, exist_ok=True)

    # Resolve monthly Weibull, calm fractions, and station air densities
    target_weibull_csv = target_dir / "weibull_parameters_summary.csv"
    source_weibull_csv = target_weibull_csv if target_weibull_csv.is_file() else (site.stage1_dir / "weibull_parameters_summary.csv")

    if weibull_override is not None:
        monthly_weibull = _normalize_weibull_override(weibull_override)
        if source_weibull_csv.is_file():
            monthly_calm_frac, monthly_rho_stn = wind_mod.load_monthly_wind_extras_csv(source_weibull_csv)
        else:
            monthly_calm_frac = {m: 0.0 for m in MONTHS_ORDERED}
            monthly_rho_stn = {m: wind_mod.RHO_AIR_0 for m in MONTHS_ORDERED}
        if wind_speeds_override is not None:
            for month_num, month_name in enumerate(MONTHS_ORDERED, start=1):
                raw_speeds = np.asarray(_lookup_month_value(wind_speeds_override, month_num, month_name), dtype=float)
                valid_speeds = raw_speeds[np.isfinite(raw_speeds) & (raw_speeds >= 0.0)]
                if valid_speeds.size > 0:
                    monthly_calm_frac[month_name] = float(np.mean(valid_speeds == 0.0))
    elif wind_speeds_override is not None:
        fit_site_weibull(
            site,
            threads=threads,
            seed=seed,
            verbose=verbose,
            wind_speeds_override=wind_speeds_override,
            out_dir=target_dir,
        )
        monthly_weibull = wind_mod.load_monthly_weibull_csv(target_weibull_csv)
        monthly_calm_frac, monthly_rho_stn = wind_mod.load_monthly_wind_extras_csv(target_weibull_csv)
    else:
        monthly_weibull = wind_mod.load_monthly_weibull_csv(source_weibull_csv)
        monthly_calm_frac, monthly_rho_stn = wind_mod.load_monthly_wind_extras_csv(source_weibull_csv)

    coeffs = wind_mod.load_chebyshev_coeffs()
    empirical_weather = (
        _preload_empirical_weather(site, wind_speeds_override=wind_speeds_override)
        if use_empirical_hourly
        else None
    )

    # Unit designs offered to Stage 2, as (geometry, class name, capacity-factor level)
    designs = [(tuple(map(float, x)), None, None) for x in fixed_alternatives]

    # 1. Determine turbine geometry: fixed reference design OR Stage 1B DE
    if fixed_design is not None:
        if len(fixed_design) != 3:
            raise ValueError(f"fixed_design must be (R_m, Pr_kW, H_m), got {fixed_design}")
        radius, pr_kw, hub_h = float(fixed_design[0]), float(fixed_design[1]), float(fixed_design[2])
        if radius <= 0.0 or pr_kw <= 0.0 or hub_h <= 0.0:
            raise ValueError(f"fixed_design values must be positive, got {fixed_design}")
    else:
        prev_threads = numba.get_num_threads()
        if threads >= 1:
            numba.set_num_threads(max(1, min(int(threads), int(numba.config.NUMBA_NUM_THREADS))))
        try:
            problem_kwargs = dict(
                monthly_weibull=monthly_weibull,
                h0_m=site.wind.anemometer_height_m,
                min_clearance_m=site.wind.min_ground_clearance_m,
                coeffs=coeffs,
                discount_rate=discount_rate,
                lifetime=lifetime,
                monthly_calm_frac=monthly_calm_frac,
                monthly_rho_stn=monthly_rho_stn,
                loss_fraction=loss_frac,
                capex_mult=cap_mult,
                use_empirical_hellmann=use_empirical_hellmann,
                empirical_weather=empirical_weather,
            )
            problem = _TurbineOptProblem(**problem_kwargs)
            algo = DE(pop_size=100, F=0.6, CR=0.9, sampling=LHS())
            term = DefaultSingleObjectiveTermination(ftol=1e-7, xtol=1e-4, period=30, n_max_gen=500)
            res = minimize(problem, algo, term, seed=seed, save_history=False, verbose=verbose)
            if res.X is not None and keep_alternatives:
                designs = _optimize_turbine_classes(problem_kwargs, tuple(map(float, res.X)), seed, verbose)
        finally:
            numba.set_num_threads(prev_threads)

        if res.X is None:
            raise RuntimeError(f"Stage 1B wind turbine DE found no feasible solution for {site.site_id}")
        radius, pr_kw, hub_h = float(res.X[0]), float(res.X[1]), float(res.X[2])

    # 2. Evaluate exact final solution (empirical 8,760-h OR scipy.integrate.quad Weibull) & Padey (2012) LCA
    def evaluate_design(radius, pr_kw, hub_h):
        weibull_monthly = wind_mod.monthly_energy_breakdown(
            pr_kw,
            radius,
            hub_h,
            monthly_weibull,
            h0_m=site.wind.anemometer_height_m,
            monthly_calm_frac=monthly_calm_frac,
            monthly_rho_stn=monthly_rho_stn,
            loss_fraction=loss_frac,
            use_hellmann=use_empirical_hellmann,
            coeffs=coeffs,
        )
        from mine_energy.models.dispatch import build_site_hourly_wind_kw

        design = {
            "Best Radius (m)": radius,
            "Best Rated Power (kW)": pr_kw,
            "Hub Height (m)": hub_h,
            "Loss Fraction": float(loss_frac),
            "Use Empirical Hellmann": bool(use_empirical_hellmann),
        }
        hr_kw = build_site_hourly_wind_kw(site, stage1_dir=target_dir, design=design,
                                          weibull=monthly_weibull, use_hellmann=use_empirical_hellmann,
                                          wind_speeds_override=wind_speeds_override)
        if use_empirical_hourly:
            monthly = {}
            offset = 0
            for m in MONTHS_ORDERED:
                n_hrs = int(DAYS_IN_MONTH[m]) * 24
                monthly[m] = float(np.sum(hr_kw[offset : offset + n_hrs]))
                offset += n_hrs
        else:
            monthly = weibull_monthly
        aep_kwh = float(sum(monthly.values()))
        icc = wind_mod.calc_icc(radius, pr_kw * 1000.0, hub_h) * cap_mult
        yearly = wind_mod.calculate_yearly_om(pr_kw * 1000.0, aep_kwh * 1000.0)
        lcoe_val = calculate_lcoe(icc, yearly, aep_kwh, discount_rate=discount_rate, lifetime=lifetime)
        if use_empirical_hourly and empirical_weather is not None:
            intensity, v_mean_50m = empirical_wind_intensity(
                empirical_weather[0], monthly_weibull, site.wind.anemometer_height_m, lifetime,
                loss_frac, use_empirical_hellmann)
        else:
            intensity, v_mean_50m = wind_mod.wind_emissions_intensity_for_site(
                monthly_weibull,
                h_ref=site.wind.anemometer_height_m,
                hub_height_m=hub_h,
                lifetime=float(lifetime),
                monthly_calm_frac=monthly_calm_frac,
                loss_fraction=loss_frac,
                use_hellmann=use_empirical_hellmann,
            )

        payload: dict[str, Any] = {
            "Best Radius (m)": radius,
            "Best Rated Power (kW)": pr_kw,
            "Hub Height (m)": hub_h,
            "Reference Anemometer Height (m)": float(site.wind.anemometer_height_m),
            "Mean Wind Speed 50m (m/s)": v_mean_50m,
            "Mean Station Air Density (kg/m3)": float(np.mean(list(monthly_rho_stn.values()))),
            "Loss Fraction": float(loss_frac),
            "Use Empirical Hellmann": bool(use_empirical_hellmann),
            "Use Empirical Hourly": bool(use_empirical_hourly),
            "CAPEX Multiplier": float(cap_mult),
            "Levelized Cost of Energy (USD/kWh)": lcoe_val,
            "Annual Energy (kWh)": aep_kwh,
            "Capacity Factor": aep_kwh / (8760.0 * pr_kw),
            "Monthly Energy (kWh)": monthly,
            "Annual Cost (USD/year)": yearly,
            "Initial Capital Cost (USD)": icc,
            "Emissions Intensity (g CO2e/kWh)": intensity,
        }
        empirical = float(hr_kw.sum())
        weibull = float(sum(weibull_monthly.values()))
        payload["Empirical Hourly AEP (kWh)"] = empirical
        payload["Weibull AEP (kWh)"] = weibull
        payload["Weibull vs Empirical AEP Error (%)"] = 100 * (weibull - empirical) / empirical if empirical else None
        return payload

    winner = (radius, pr_kw, hub_h)
    payload = evaluate_design(*winner)
    alternatives = []
    for x, name, level in designs:
        labels = {} if name is None else {"Rated Power Class": name, "Capacity Factor Level": level}
        if np.allclose(x, winner):
            payload.update(labels)
        else:
            alternatives.append(evaluate_design(*x) | labels)
    alternatives.sort(key=lambda design: design["Levelized Cost of Energy (USD/kWh)"])
    payload["alternatives"] = []
    for design in alternatives:
        # Designs fixed by the caller stay as given.
        if fixed_design is not None or not any(_same_turbine(design, d) for d in (payload, *payload["alternatives"])):
            payload["alternatives"].append(design)
    (target_dir / "optimized_turbine.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return payload
