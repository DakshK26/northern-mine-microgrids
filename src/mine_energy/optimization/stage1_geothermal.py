"""Stage 1D: Binary geothermal ORC plant Differential Evolution optimizer.

Pipeline output written to `site.stage1_dir`:
  - `test_geo_ideal.json` (optimal working fluid, well depth, brine flow rate, monthly net kW,
    CAPEX breakdown, O&M, LCOE, pumping setting depth, and Lacirignola + Xie lifecycle GHG)

Primary Sources:
  - Seasonal output swing limit (<= 60% between peak & minimum ambient-cooled month):
    GRC Transactions: https://publications.mygeoenergynow.org/grc/1034886.pdf
  - Brine mass flow bounds [10, 140] kg/s:
    Post-2010 Nevada binary empirical mode ~2,500 gpm (~140.7 kg/s @ 175 C) in Mines (2016,
    INL/EXT-16-38751, App. B1 p. 156); NREL Earthshot 110 kg/s baseline & 125 kg/s target:
    https://docs.nrel.gov/docs/fy23osti/84822.pdf
  - Depth bounds [3,500, 5,100] m constrained by GSC Open File 6167 KRR training range:
    Grasby, Majorowicz & Ko (2009): https://emrlibrary.gov.yk.ca/gsc/open_files/6167.pdf
  - Subsurface Ramey heat loss, CoolProp ORC (bubble-point pinch), GETEM 2016 costs
    and Lacirignola (2014) + Xie et al. (2025/2026) LCA:
    see `mine_energy.models.geothermal`
"""

from __future__ import annotations

import json
import math
import multiprocessing
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
from pymoo.algorithms.soo.nonconvex.de import DE
from pymoo.core.problem import Problem
from pymoo.optimize import minimize
from pymoo.termination.default import DefaultSingleObjectiveTermination

from mine_energy.config import SiteConfig
from mine_energy.economics import DEFAULT_DISCOUNT_RATE, DEFAULT_LIFETIME_YEARS, calculate_lcoe
from mine_energy.models import geothermal as geo_mod

# Maximum allowed relative seasonal output swing between coldest & warmest months (%)
# Source: GRC Transactions https://publications.mygeoenergynow.org/grc/1034886.pdf
GEOTHERMAL_SWING_LIMIT_PCT: float = 60.0


class GeothermalInfeasibleError(RuntimeError):
    """Raised when no physically feasible binary geothermal ORC design exists for a site/shift."""

_WORKER_PLANT: geo_mod.GeothermalPlantModel | None = None
_WORKER_SWING_LIMIT: float = GEOTHERMAL_SWING_LIMIT_PCT
_WORKER_DISCOUNT_RATE: float = DEFAULT_DISCOUNT_RATE
_WORKER_LIFETIME: int = DEFAULT_LIFETIME_YEARS
_WORKER_FAILED_WELL_MULT: float = 1.0
_WORKER_CAPEX_MULT: float = 1.0


def _seasonal_swing_pct(net_kw: np.ndarray) -> float:
    """Compute (P_peak - P_min) / P_min * 100 across the 12 monthly ambient states."""
    kw_peak = float(np.max(net_kw))
    kw_low = float(np.min(net_kw))
    if kw_low <= 0.0:
        return float("inf")
    return ((kw_peak - kw_low) / kw_low) * 100.0


def _evaluate_candidate(
    plant: geo_mod.GeothermalPlantModel,
    fluid: str,
    x: np.ndarray,
    *,
    swing_limit_pct: float,
    discount_rate: float,
    lifetime: int,
    failed_well_mult: float = 1.0,
    capex_mult: float = 1.0,
) -> tuple[float, float, float, float]:
    """Evaluate one [p3_frac, depth_m, m_dot_kg_s] candidate -> (LCOE, g_swing, g_pump_depth, peak net kW)."""
    try:
        p3_frac = float(x[0])
        depth_m = float(x[1])
        m_dot = float(x[2])

        annual_kwh, monthly_profile, peak = plant.annual_power_by_month(
            fluid, depth_m, m_dot, p3_frac=p3_frac
        )
        net_arr = np.array([m["net_kW"] for m in monthly_profile], dtype=float)
        swing_pct = _seasonal_swing_pct(net_arr)

        if annual_kwh <= 0.0 or not math.isfinite(swing_pct) or peak["brk"] is None or peak["meta"] is None:
            return 100.0, float(swing_limit_pct + 1.0), 1000.0, 0.0

        # GETEM sizes & staffs plant on net ORC output P_ORC = P_gen_gross - P_wf_pump - P_ACC (excl. well pumps)
        p_orc_kw = float(peak["brk"]["P_orc_net_kW"])
        d_pump_m = float(peak["meta"]["pump_setting_depth_m"])
        if not math.isfinite(d_pump_m):
            return 100.0, float(swing_limit_pct + 1.0), 1000.0, 0.0

        total_cap, geo_cap, orc_cap = plant.capex(
            depth_m, m_dot, p_orc_kw, peak["meta"], peak["brk"], failed_well_mult=failed_well_mult
        )
        total_cap *= float(capex_mult)
        geo_cap *= float(capex_mult)
        orc_cap *= float(capex_mult)
        total_om, *_ = plant.yearly_om(
            p_orc_kw,
            orc_cap,
            geo_cap,
            m_brine_prod_per_well=m_dot,
            depth_m=depth_m,
            failed_well_mult=failed_well_mult,
            capex_mult=capex_mult,
        )
        lcoe_val = calculate_lcoe(
            total_cap,
            total_om,
            annual_kwh,
            discount_rate=discount_rate,
            lifetime=lifetime,
        )
        if not math.isfinite(lcoe_val) or lcoe_val <= 0.0:
            return 100.0, float(swing_limit_pct + 1.0), 1000.0, 0.0

        g_swing = float(swing_pct - swing_limit_pct)
        g_pump = float(d_pump_m - geo_mod.LINESHAFT_MAX_DEPTH_M)
        return float(lcoe_val), g_swing, g_pump, float(net_arr.max())
    except Exception:
        return 100.0, float(swing_limit_pct + 1.0), 1000.0, 0.0


def _init_geo_worker(
    plant: geo_mod.GeothermalPlantModel,
    swing_limit_pct: float,
    discount_rate: float,
    lifetime: int,
    failed_well_mult: float = 1.0,
    capex_mult: float = 1.0,
) -> None:
    """Populate process-local plant & economic constants once per worker."""
    global _WORKER_PLANT, _WORKER_SWING_LIMIT, _WORKER_DISCOUNT_RATE, _WORKER_LIFETIME
    global _WORKER_FAILED_WELL_MULT, _WORKER_CAPEX_MULT
    _WORKER_PLANT = plant
    _WORKER_SWING_LIMIT = float(swing_limit_pct)
    _WORKER_DISCOUNT_RATE = float(discount_rate)
    _WORKER_LIFETIME = int(lifetime)
    _WORKER_FAILED_WELL_MULT = float(failed_well_mult)
    _WORKER_CAPEX_MULT = float(capex_mult)


def _eval_geo_worker(task: tuple[str, np.ndarray]) -> tuple[float, float, float, float]:
    """ProcessPool worker entry point evaluating a single (fluid, x) candidate."""
    assert _WORKER_PLANT is not None
    fluid, x = task
    return _evaluate_candidate(
        _WORKER_PLANT,
        fluid,
        x,
        swing_limit_pct=_WORKER_SWING_LIMIT,
        discount_rate=_WORKER_DISCOUNT_RATE,
        lifetime=_WORKER_LIFETIME,
        failed_well_mult=_WORKER_FAILED_WELL_MULT,
        capex_mult=_WORKER_CAPEX_MULT,
    )


# Stage 2 choices: the lowest-LCOE plant of every fluid in each net-capacity class (peak monthly
# net output, MW). Per-fluid optimization follows Astolfi et al. (2014),
# https://doi.org/10.1016/j.energy.2013.11.057. Half of the binary plants operating worldwide
# are below 4.5 MW (Wieland et al. 2023, https://doi.org/10.1016/j.applthermaleng.2023.119980).
NET_CAPACITY_CLASSES_MW = {"small": (0.0, 3.0), "medium": (3.0, 6.0), "large": (6.0, math.inf)}


class _GeoOptProblem(Problem):
    """3-variable [p3_frac, depth_m, m_dot_kg_s] for a single fluid, 1-obj (LCOE), 2-constr (swing, d_pump).

    `net_capacity_class_mw` adds lower and upper limits on peak monthly net output.
    """

    def __init__(
        self,
        plant: geo_mod.GeothermalPlantModel,
        fluid: str = "Isobutane",
        *,
        pool: ProcessPoolExecutor | None = None,
        swing_limit_pct: float = GEOTHERMAL_SWING_LIMIT_PCT,
        discount_rate: float = DEFAULT_DISCOUNT_RATE,
        lifetime: int = DEFAULT_LIFETIME_YEARS,
        failed_well_mult: float = 1.0,
        capex_mult: float = 1.0,
        net_capacity_class_mw: tuple[float, float] | None = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(
            n_var=3,
            n_obj=1,
            n_ieq_constr=2 if net_capacity_class_mw is None else 4,
            xl=np.array([0.05, 3500.0, 10.0]),
            xu=np.array([1.0, 5100.0, float(plant.max_prod_well_flow_kg_s)]),
            **kwargs,
        )
        self.plant = plant
        self.fluid = str(fluid)
        self.pool = pool
        self.net_capacity_class_mw = net_capacity_class_mw
        self.swing_limit_pct = float(swing_limit_pct)
        self.discount_rate = float(discount_rate)
        self.lifetime = int(lifetime)
        self.failed_well_mult = float(failed_well_mult)
        self.capex_mult = float(capex_mult)

    def _evaluate(self, X: np.ndarray, out: dict, *args: Any, **kwargs: Any) -> None:
        rows = [np.asarray(row, dtype=float) for row in X]
        if self.pool is not None:
            results = list(self.pool.map(_eval_geo_worker, [(self.fluid, row) for row in rows]))
        else:
            results = [
                _evaluate_candidate(
                    self.plant,
                    self.fluid,
                    row,
                    swing_limit_pct=self.swing_limit_pct,
                    discount_rate=self.discount_rate,
                    lifetime=self.lifetime,
                    failed_well_mult=self.failed_well_mult,
                    capex_mult=self.capex_mult,
                )
                for row in rows
            ]
        arr = np.asarray(results, dtype=float)
        out["F"] = arr[:, [0]]
        out["G"] = arr[:, 1:3]
        if self.net_capacity_class_mw is not None:
            lo, hi = self.net_capacity_class_mw
            net_mw = arr[:, 3] / 1000.0
            out["G"] = np.column_stack((out["G"], lo - net_mw, np.where(np.isinf(hi), -1.0, net_mw - hi)))


def optimize_site_geothermal(
    site: SiteConfig,
    *,
    threads: int = 8,
    seed: int = 1,
    swing_limit_pct: float = GEOTHERMAL_SWING_LIMIT_PCT,
    discount_rate: float = DEFAULT_DISCOUNT_RATE,
    lifetime: int = DEFAULT_LIFETIME_YEARS,
    temp_shift_c: float = 0.0,
    egs_mode: bool = False,
    failed_well_mult: float = 1.0,
    fixed_design: tuple[str, float, float] | None = None,
    capex_mult: float = 1.0,
    keep_alternatives: bool = True,
    verbose: bool = False,
) -> dict[str, Any]:
    """Run deterministic 10-fluid Stage 1D geothermal DE and write `site.stage1_dir/test_geo_ideal.json`."""
    site.stage1_dir.mkdir(parents=True, exist_ok=True)
    plant = geo_mod.GeothermalPlantModel.from_site(
        site.geothermal,
        site.temp_data_dir / "monthly_mean_temp.csv",
        temp_shift_c=temp_shift_c,
        egs_mode=egs_mode,
    )

    candidates = []
    allowed = geo_mod.active_fluids()
    p3_frac_opt: float | None = None
    if fixed_design is not None:
        fluid, depth_m_raw, m_dot_raw = fixed_design
        fluid = str(fluid)
        if fluid not in allowed:
            raise ValueError(f"Fixed fluid {fluid} excluded by fluid policy")
        depth_m = float(depth_m_raw)
        m_dot = float(m_dot_raw)
    else:
        def _solve_all(pool: ProcessPoolExecutor | None) -> None:
            def solve(cand_fluid, idx, capacity_class=None):
                algo = DE(pop_size=50, F=0.6, CR=0.9)
                term = DefaultSingleObjectiveTermination(
                    xtol=1e-6, cvtol=1e-6, ftol=1e-4, period=20, n_max_gen=200
                )
                problem = _GeoOptProblem(
                    plant,
                    cand_fluid,
                    pool=pool,
                    swing_limit_pct=swing_limit_pct,
                    discount_rate=discount_rate,
                    lifetime=lifetime,
                    failed_well_mult=failed_well_mult,
                    capex_mult=capex_mult,
                    net_capacity_class_mw=capacity_class,
                )
                res = minimize(problem, algo, term, seed=int(seed) + idx, save_history=False, verbose=verbose)
                if res.X is None or res.F is None:
                    return None
                lcoe_cand = float(np.asarray(res.F).reshape(-1)[0])
                if not math.isfinite(lcoe_cand):
                    return None
                if res.G is not None and np.any(np.asarray(res.G).reshape(-1) > 1e-6):
                    return None
                x_best = np.asarray(res.X, dtype=float).reshape(-1)
                return (lcoe_cand, cand_fluid, *map(float, x_best))

            for idx, cand_fluid in enumerate(geo_mod.COMMON_FLUIDS):
                if cand_fluid not in allowed:
                    continue
                best = solve(cand_fluid, idx)
                if best is None:
                    continue
                candidates.append(best)
                if not keep_alternatives:
                    continue
                net_mw = _evaluate_candidate(
                    plant, cand_fluid, np.array(best[2:]), swing_limit_pct=swing_limit_pct,
                    discount_rate=discount_rate, lifetime=lifetime,
                )[3] / 1000.0
                for lo, hi in NET_CAPACITY_CLASSES_MW.values():
                    # The unrestricted optimum already represents its own class.
                    if not lo <= net_mw < hi:
                        other = solve(cand_fluid, idx, (lo, hi))
                        if other is not None:
                            candidates.append(other)

        if int(threads) > 1:
            # Always use "spawn" context to avoid Linux fork-after-Numba/CVXPY threadpool deadlocks on HPC
            with ProcessPoolExecutor(
                max_workers=int(threads),
                mp_context=multiprocessing.get_context("spawn"),
                initializer=_init_geo_worker,
                initargs=(plant, swing_limit_pct, discount_rate, lifetime, failed_well_mult, capex_mult),
            ) as pool:
                _solve_all(pool)
        else:
            _solve_all(None)

        if not candidates:
            raise GeothermalInfeasibleError(
                f"No feasible geothermal design found across all {len(geo_mod.COMMON_FLUIDS)} "
                f"candidate fluids for site {site.site_id}"
            )
        _, fluid, p3_frac_opt, depth_m, m_dot = min(candidates, key=lambda item: item[0])

    # Re-evaluate winning (fluid, p3_frac, depth, m_dot) for full monthly profile, CAPEX, O&M & LCA
    def evaluate_design(fluid, p3_frac_opt, depth_m, m_dot):
        annual_kwh, monthly_profile, peak = plant.annual_power_by_month(fluid, depth_m, m_dot, p3_frac=p3_frac_opt)
        min_monthly_kw = min(float(m["net_kW"]) for m in monthly_profile)
        if annual_kwh <= 0.0 or min_monthly_kw <= 0.0 or peak["brk"] is None or peak["meta"] is None:
            raise GeothermalInfeasibleError(
                f"Geothermal design ({fluid}, depth={depth_m} m, m_dot={m_dot} kg/s) infeasible for {site.site_id} "
                f"(annual_kwh={annual_kwh:.1f}, min_monthly_kw={min_monthly_kw:.1f})"
            )

        p_orc_kw = float(peak["brk"]["P_orc_net_kW"])
        p_gross_kw = float(peak["brk"]["P_gross_kW"])
        total_cap, geo_cap, orc_cap = plant.capex(
            depth_m, m_dot, p_orc_kw, peak["meta"], peak["brk"], failed_well_mult=failed_well_mult
        )
        total_cap *= float(capex_mult)
        geo_cap *= float(capex_mult)
        orc_cap *= float(capex_mult)
        total_om, *_ = plant.yearly_om(
            p_orc_kw,
            orc_cap,
            geo_cap,
            m_brine_prod_per_well=m_dot,
            depth_m=depth_m,
            failed_well_mult=failed_well_mult,
            capex_mult=capex_mult,
        )
        lcoe_val = calculate_lcoe(total_cap, total_om, annual_kwh, discount_rate=discount_rate, lifetime=lifetime)

        lca_sf = 1.0 if egs_mode else geo_mod.LCA_SF
        n_drilled_lca = plant.drilled_well_count(failed_well_mult=failed_well_mult)
        n_stim_lca = (float(plant.n_inj_wells) / geo_mod.EGS_STIM_SUCCESS_RATE) if egs_mode else 0.0
        fluid_fugitive = geo_mod.working_fluid_fugitive_g_per_kwh(fluid, p_gross_kw, float(lifetime), annual_kwh)
        intensity = geo_mod.egs_intensity_g_per_kwh(
            depth_m,
            float(lifetime),
            float(plant.n_prod_wells) * m_dot,
            p_orc_kw,
            annual_kwh,
            n_wells=n_drilled_lca,
            n_stim_wells=n_stim_lca,
            fluid=fluid,
            p_gross_kw=p_gross_kw,
            lca_sf=lca_sf,
        )

        payload: dict[str, Any] = {
            "ideal_fluid": fluid,
            "ideal_p3_frac": p3_frac_opt,
            "ideal_depth": depth_m,
            "ideal_flow_rate": m_dot,
            "LCOE": lcoe_val,
            "capex": total_cap,
            "geo_wellfield_capex": geo_cap,
            "orc_surface_capex": orc_cap,
            "annual_generation": annual_kwh,
            "net_capacity_class": next(name for name, (lo, hi) in NET_CAPACITY_CLASSES_MW.items()
                                       if max(float(m["net_kW"]) for m in monthly_profile) / 1000.0 < hi * (1 + 1e-6)),
            "operations_maintenance": total_om,
            "P_ORC_kW": p_orc_kw,
            "P_gross_kW": p_gross_kw,
            "pump_setting_depth_m": float(peak["meta"]["pump_setting_depth_m"]),
            "eta_second_law_getem": float(peak["meta"]["eta_second_law"]),
            "eta_second_law_ref_10c": float(peak["meta"].get("eta_second_law_ref_10c", peak["meta"]["eta_second_law"])),
            "dT_pinch_bp_K": float(peak["meta"]["dT_pinch_bp_K"]),
            "fluid_gwp_100": float(geo_mod.FLUID_GWP_100[fluid]),
            "fluid_fugitive_g_per_kwh": float(fluid_fugitive),
            "monthly_profile": [
                {
                    "month": int(m["month"]),
                    "net_kW": float(m["net_kW"]),
                    "monthly_kwh": float(m["monthly_kwh"]),
                }
                for m in monthly_profile
            ],
            "Emissions Intensity (g CO2e/kWh)": intensity,
        }
        return payload

    payload = evaluate_design(fluid, p3_frac_opt, depth_m, m_dot)
    def peak_kw(design):
        return max(row["net_kW"] for row in design["monthly_profile"])

    payload["alternatives"] = []
    for row in sorted(candidates)[1:] if keep_alternatives else ():
        design = evaluate_design(*row[1:])
        # One fluid can return the same plant on either side of a class limit; keep the cheaper one.
        if not any(d["ideal_fluid"] == design["ideal_fluid"] and abs(peak_kw(design) / peak_kw(d) - 1) < 0.05
                   for d in (payload, *payload["alternatives"])):
            payload["alternatives"].append(design)
    payload["allowed_fluids"] = list(allowed)
    (site.stage1_dir / "test_geo_ideal.json").write_text(json.dumps(payload, indent=4) + "\n", encoding="utf-8")
    return payload


def write_infeasible_geo_placeholder(
    stage1_dir: Path,
    *,
    fluid: str,
    depth_m: float,
    flow_kg_s: float,
    reason: str,
) -> dict[str, Any]:
    """Write a clean zero-output `test_geo_ideal.json` when geothermal is physically infeasible."""
    stage1_dir.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {
        "geo_feasible": False,
        "infeasible_reason": str(reason),
        "ideal_fluid": str(fluid),
        "ideal_depth": float(depth_m),
        "ideal_flow_rate": float(flow_kg_s),
        "LCOE": 0.0,
        "capex": 0.0,
        "geo_wellfield_capex": 0.0,
        "orc_surface_capex": 0.0,
        "annual_generation": 0.0,
        "operations_maintenance": 0.0,
        "P_ORC_kW": 0.0,
        "P_gross_kW": 0.0,
        "monthly_profile": [
            {"month": int(m), "net_kW": 0.0, "monthly_kwh": 0.0}
            for m in range(1, 13)
        ],
        "Emissions Intensity (g CO2e/kWh)": 0.0,
    }
    (stage1_dir / "test_geo_ideal.json").write_text(json.dumps(payload, indent=4) + "\n", encoding="utf-8")
    return payload


def optimize_available_geothermal(site, **kwargs):
    try:
        return optimize_site_geothermal(site, **kwargs)
    except GeothermalInfeasibleError as exc:
        return write_infeasible_geo_placeholder(site.stage1_dir, fluid="", depth_m=0.,
                                                flow_kg_s=0., reason=str(exc))
