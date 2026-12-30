"""Stage 2 MCDM representative selection, CSV persistence, and solution formatting helpers.

The three-objective TOPSIS weights here (0.7/0.1/0.2) mark a representative point in the files written by each
search. The systems presented in the paper come from the four-criterion ranking in `analysis/records.py`.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Mapping

import numpy as np

from mine_energy.economics import DEFAULT_LIFETIME_YEARS
from mine_energy.models.diesel import OVERHAUL_CAPEX_FRACTION, OVERHAUL_INTERVAL_HOURS

# Intended representative MCDM objective selector & weights: [LCOE, Emissions, Social Disagreement]
DEFAULT_MCDM_SELECTOR: str = "topsis"
DEFAULT_MCDM_WEIGHTS: tuple[float, float, float] = (0.7, 0.1, 0.2)
# Fixed upper anchor bounds [0, hi] for IIA-invariant TOPSIS: baseline 100%-Diesel reference mine
# (7.18% real discount rate, 30-yr lifetime, $1.13/L Diavik diesel: LCOE = $0.31612010/kWh,
# ECCC CFR + Alsema lifecycle emissions = 869.984593 g CO2e/kWh, max social disagreement = 100.0%).
DEFAULT_TOPSIS_ANCHOR_HI: tuple[float, float, float] = (1.25 * 0.31612010, 869.984593, 100.0)


# ===========================================================================
# 1. Representative selection from a Pareto front
# ===========================================================================


def topsis_scores(
    F: np.ndarray,
    weights: tuple[float, float, float] | np.ndarray | None = DEFAULT_MCDM_WEIGHTS,
    anchor_hi: tuple[float, float, float] | np.ndarray = DEFAULT_TOPSIS_ANCHOR_HI,
) -> np.ndarray:
    """Fixed-anchor closeness of each row, with all three objectives minimized."""
    if weights is None or len(weights) != 3:
        raise ValueError("weights must be length 3")
    w = np.asarray(weights, dtype=float)
    w = w / (w.sum() + 1e-12)
    hi = np.asarray(anchor_hi, dtype=float)
    f_norm = np.clip(F / hi[None, :], 0.0, 1.0)
    v = f_norm * w[None, :]
    # Fixed ideal (0) and fixed anti-ideal (w) guarantee strict IIA invariance across fronts.
    d_pos = np.linalg.norm(v, axis=1)
    d_neg = np.linalg.norm(w[None, :] - v, axis=1)
    denom_sum = d_pos + d_neg
    denom = np.where(denom_sum <= 1e-12, 1.0, denom_sum)
    return d_neg / denom


def select_nd_index(
    F: np.ndarray,
    selector: str = DEFAULT_MCDM_SELECTOR,
    index: int = 0,
    weights: tuple[float, float, float] | np.ndarray | None = DEFAULT_MCDM_WEIGHTS,
    anchor_hi: tuple[float, float, float] | np.ndarray = DEFAULT_TOPSIS_ANCHOR_HI,
) -> int:
    """Select one representative row from non-dominated objective matrix F (n, 3)."""
    sel = selector.lower()
    if sel == "index":
        return int(index)
    if sel == "min_lcoe":
        return int(np.argmin(F[:, 0]))
    if sel == "min_intensity":
        return int(np.argmin(F[:, 1]))
    if sel == "min_social":
        return int(np.argmin(F[:, 2]))
    if sel == "topsis":
        return int(np.argmax(topsis_scores(F, weights, anchor_hi)))
    if sel == "topsis_minmax":
        if weights is None or len(weights) != 3:
            raise ValueError("weights must be length 3")
        w = np.asarray(weights, dtype=float)
        w = w / (w.sum() + 1e-12)
        ideal = F.min(axis=0)
        nadir = F.max(axis=0)
        span = nadir - ideal
        f_norm = (F - ideal) / np.where(span <= 1e-12, 1.0, span)
        v = f_norm * w[None, :]
        v_ideal = v.min(axis=0)
        v_anti = v.max(axis=0)
        d_pos = np.linalg.norm(v - v_ideal[None, :], axis=1)
        d_neg = np.linalg.norm(v - v_anti[None, :], axis=1)
        denom_sum = d_pos + d_neg
        denom = np.where(denom_sum <= 1e-12, 1.0, denom_sum)
        return int(np.argmax(d_neg / denom))
    if sel == "weights":
        if weights is None or len(weights) != 3:
            raise ValueError("weights must be length 3")
        w = np.asarray(weights, dtype=float)
        w = w / (w.sum() + 1e-12)
        ideal = F.min(axis=0)
        nadir = F.max(axis=0)
        span = nadir - ideal
        f_norm = (F - ideal) / np.where(span <= 1e-12, 1.0, span)
        return int(np.argmin(f_norm @ w))
    raise ValueError(f"Unknown selector: {selector}")


# ===========================================================================
# 2. Stage 2 CSV Artifact Writer (`pareto_front`, `cost_inputs`, `hourly_adequacy`)
# ===========================================================================


def save_stage2_csvs(
    out_dir: Path,
    X_nd: np.ndarray,
    F_nd: np.ndarray,
    extras_nd: list[dict[str, Any]],
    best_idx: int,
    bsf_history: tuple[np.ndarray, np.ndarray] | None = None,
) -> None:
    """Write Stage 2 CSV outputs cleanly into `out_dir`."""
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Pareto objective + decision + annual technology generation table (12 columns)
    kwh_w = np.array([e["annual_kwh"]["wind"] for e in extras_nd], dtype=float)
    kwh_s = np.array([e["annual_kwh"]["solar"] for e in extras_nd], dtype=float)
    kwh_g = np.array([e["annual_kwh"]["geo"] for e in extras_nd], dtype=float)
    kwh_n = np.array([e["annual_kwh"]["smr"] for e in extras_nd], dtype=float)
    kwh_d = np.array([e["annual_kwh"].get("diesel", 0.0) for e in extras_nd], dtype=float)

    pf_mat = np.column_stack(
        [
            np.rint(X_nd[:, 0]).astype(int),
            X_nd[:, 1],
            np.rint(X_nd[:, 2]).astype(int),
            X_nd[:, 3],
            F_nd[:, 0],
            F_nd[:, 1],
            F_nd[:, 2],
            kwh_w,
            kwh_s,
            kwh_g,
            kwh_n,
            kwh_d,
        ]
    )
    np.savetxt(
        out_dir / "pareto_front.csv",
        pf_mat,
        delimiter=",",
        header=(
            "n_turbines,pv_km2,n_geoplants,smr_MW,"
            "LCOE_$/kWh,Emissions_gCO2e_per_kWh,Social_Disagreement_%,"
            "kWh_wind,kWh_solar,kWh_geo,kWh_nuclear,kWh_diesel"
        ),
        comments="",
        fmt=("%d", "%.10f", "%d", "%.6f", "%.12f", "%.12f", "%.12f", "%.6f", "%.6f", "%.6f", "%.6f", "%.6f"),
    )

    battery = [(i, e["power_ratings_kw"]["batt"] / 1000.0, e["power_ratings_kw"]["batt_duration_h"]) for i, e in enumerate(extras_nd)]
    np.savetxt(out_dir / "battery_sizes.csv", battery, delimiter=",", header="id,batt_MW,batt_h", comments="", fmt=("%d", "%.12f", "%.12f"))

    # 2. Cost summary table (including 7 timed-cash-flow columns)
    is_best = (np.arange(len(F_nd)) == best_idx).astype(int)
    cost_mat = np.column_stack(
        [
            np.arange(len(F_nd), dtype=int),
            np.rint(X_nd[:, 0]).astype(int),
            X_nd[:, 1],
            np.rint(X_nd[:, 2]).astype(int),
            X_nd[:, 3],
            F_nd[:, 0],
            F_nd[:, 1],
            F_nd[:, 2],
            np.array([e["costs"]["capex"]["total"] for e in extras_nd], dtype=float),
            np.array([e["costs"]["annual_om"]["total"] for e in extras_nd], dtype=float),
            np.array([e["costs"]["capex"]["diesel"] for e in extras_nd], dtype=float),
            np.array([e["costs"]["annual_om"]["diesel"] for e in extras_nd], dtype=float),
            is_best,
            np.array([e["costs"].get("capex0", e["costs"]["capex"])["total"] for e in extras_nd], dtype=float),
            np.array([e["costs"].get("capex0", e["costs"]["capex"])["diesel"] for e in extras_nd], dtype=float),
            np.array([e["costs"].get("capex0", {}).get("batt", 0.0) for e in extras_nd], dtype=float),
            np.array([e["power_ratings_kw"].get("batt_life_yr", 16.0) for e in extras_nd], dtype=float),
            np.array([e["costs"].get("capex0", {}).get("backup_diesel", 0.0) for e in extras_nd], dtype=float),
            np.array([e.get("hourly", {}).get("backup_diesel_eq_hrs", 0.0) for e in extras_nd], dtype=float),
            np.array([e["costs"].get("diesel_eq_hrs", 8760.0) for e in extras_nd], dtype=float),
        ]
    )
    np.savetxt(
        out_dir / "cost_inputs.csv",
        cost_mat,
        delimiter=",",
        header=(
            "id,n_turbines,pv_km2,n_geoplants,smr_MW,"
            "lcoe_usd_per_kwh,intensity_gco2e_per_kwh,social_percent,"
            "capex_total_usd,annual_om_total_usd_per_year,"
            "diesel_capex_usd,diesel_annual_om_usd_per_year,is_best,"
            "capex0_total_usd,diesel_capex0_usd,batt_capex0_usd,"
            "batt_life_yr,backup_diesel_capex0_usd,backup_diesel_eq_hrs,diesel_eq_hrs"
        ),
        comments="",
        fmt=(
            "%d",
            "%d",
            "%.10f",
            "%d",
            "%.6f",
            "%.12f",
            "%.12f",
            "%.12f",
            "%.2f",
            "%.2f",
            "%.2f",
            "%.2f",
            "%d",
            "%.2f",
            "%.2f",
            "%.2f",
            "%.6f",
            "%.2f",
            "%.6f",
            "%.6f",
        ),
    )

    # 3. Optional best-so-far NSGA-II convergence trajectory
    if bsf_history is not None:
        gens, bsf = bsf_history
        hist_mat = np.column_stack([gens, bsf])
        np.savetxt(
            out_dir / "best_so_far_history.csv",
            hist_mat,
            delimiter=",",
            header="generation,LCOE_best_so_far,Intensity_best_so_far,Social_best_so_far",
            comments="",
            fmt=("%d", "%.10f", "%.10f", "%.10f"),
        )

    # 4. 8,760-h dispatch adequacy & backup diesel metrics
    if extras_nd and "hourly" in extras_nd[0]:
        hr_mat = np.column_stack(
            [
                np.arange(len(F_nd), dtype=int),
                np.array([e["hourly"]["diesel_backup_kwh"] for e in extras_nd], dtype=float),
                np.array([e["hourly"]["diesel_backup_pct"] for e in extras_nd], dtype=float),
                np.array([e["hourly"]["max_diesel_kw"] for e in extras_nd], dtype=float),
                np.array([e["hourly"]["pre_diesel_lolp_pct"] for e in extras_nd], dtype=float),
                np.array([e["hourly"]["max_consec_deficit_h"] for e in extras_nd], dtype=int),
                np.array([e["hourly"]["curtailed_kwh"] for e in extras_nd], dtype=float),
                np.array([e["hourly"]["curtailment_pct"] for e in extras_nd], dtype=float),
                np.array([e["hourly"]["batt_eq_full_cycles"] for e in extras_nd], dtype=float),
            ]
        )
        np.savetxt(
            out_dir / "hourly_adequacy.csv",
            hr_mat,
            delimiter=",",
            header=(
                "id,diesel_backup_kwh,diesel_backup_pct,max_diesel_kw,"
                "pre_diesel_lolp_pct,max_consec_deficit_h,curtailed_kwh,curtailment_pct,batt_eq_full_cycles"
            ),
            comments="",
            fmt=("%d", "%.2f", "%.4f", "%.2f", "%.4f", "%d", "%.2f", "%.4f", "%.2f"),
        )


# ===========================================================================
# 3. Timed Cash-Flow Reconstruction
# ===========================================================================


def _reconstruct_timed_events(
    *,
    batt_capex0: float,
    batt_life_yr: float,
    backup_diesel_capex0: float,
    backup_diesel_eq_hrs: float,
    diesel_capex0: float,
    diesel_eq_hrs: float,
    lifetime: int,
) -> tuple[list[tuple[float, float]], list[tuple[float, float]]]:
    """Build future (t_yr, amount_usd) replacement & overhaul events for system and diesel."""
    events_sol: list[tuple[float, float]] = []
    if batt_capex0 > 0.0 and batt_life_yr > 0.0 and lifetime > 0:
        n_packs = int(math.ceil(float(lifetime) / float(batt_life_yr) - 1e-12))
        for k in range(1, n_packs):
            events_sol.append((float(k) * float(batt_life_yr), float(batt_capex0)))
    if backup_diesel_capex0 > 0.0 and backup_diesel_eq_hrs > 0.0 and lifetime > 0:
        interval_yr = OVERHAUL_INTERVAL_HOURS / float(backup_diesel_eq_hrs)
        k = 1
        while k * interval_yr < float(lifetime):
            events_sol.append((k * interval_yr, OVERHAUL_CAPEX_FRACTION * float(backup_diesel_capex0)))
            k += 1

    events_dsl: list[tuple[float, float]] = []
    if diesel_capex0 > 0.0 and diesel_eq_hrs > 0.0 and lifetime > 0:
        interval_yr = OVERHAUL_INTERVAL_HOURS / float(diesel_eq_hrs)
        k = 1
        while k * interval_yr < float(lifetime):
            events_dsl.append((k * interval_yr, OVERHAUL_CAPEX_FRACTION * float(diesel_capex0)))
            k += 1
    return events_sol, events_dsl


def build_timed_events_from_extras(
    extras: Mapping[str, Any],
    *,
    lifetime: int = DEFAULT_LIFETIME_YEARS,
) -> dict[str, Any]:
    """Extract Year-0 CAPEX, annual O&M, and timed replacement/overhaul events from `extras`."""
    cap_pv = extras["costs"]["capex"]
    cap0 = extras["costs"].get("capex0", cap_pv)
    om = extras["costs"]["annual_om"]
    events_sol, events_dsl = _reconstruct_timed_events(
        batt_capex0=float(cap0.get("batt", 0.0)),
        batt_life_yr=float(extras.get("power_ratings_kw", {}).get("batt_life_yr", 16.0)),
        backup_diesel_capex0=float(cap0.get("backup_diesel", 0.0)),
        backup_diesel_eq_hrs=float(extras.get("hourly", {}).get("backup_diesel_eq_hrs", 0.0)),
        diesel_capex0=float(cap0["diesel"]),
        diesel_eq_hrs=float(extras["costs"].get("diesel_eq_hrs", 8760.0)),
        lifetime=int(lifetime),
    )
    return {
        "sol_capex_pv": float(cap_pv["total"]),
        "sol_capex0": float(cap0["total"]),
        "sol_om": float(om["total"]),
        "diesel_capex_pv": float(cap_pv["diesel"]),
        "diesel_capex0": float(cap0["diesel"]),
        "diesel_om": float(om["diesel"]),
        "timed_events_sol": events_sol,
        "timed_events_diesel": events_dsl,
    }


def save_selected_trace(problem, x, out_dir):
    trace = np.empty((8760, 8))
    problem.build_extras_from_X(x, trace=trace)
    np.savetxt(out_dir / "selected_hourly_dispatch.csv", trace, delimiter=",", comments="",
               header="load_kw,clean_kw,initial_soc_kwh,charge_kw,discharge_kw,diesel_kw,curtailed_kw,final_soc_kwh")
