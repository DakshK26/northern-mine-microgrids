"""Joint Latin Hypercube Monte Carlo uncertainty propagation across Stage 1 and Stage 2.

Samples 14 source-backed priors via `scipy.stats.qmc.LatinHypercube` (13 Triangular priors
mapped via inverse-CDF `scipy.stats.triang.ppf` + 1 Uniform quantile index for the empirical
day-aligned circular 168-h synoptic block-bootstrap wind pool ranked by clipped AEP):
  1. `discount_rate`:   Tri(0.0407, 0.0718, 0.1200)  Butcher / Ovalle / CIM real WACC
  2. `diesel_price`:    Tri(0.94,   1.13,   2.40)    Butcher Barge / Diavik / Fly-in USD/L
  3. `wind_capex_mult`: Tri(0.67,   1.00,   2.00)    LBNL-Stehly / Base / Diavik-AACE5
  4. `solar_capex_mult`:Tri(0.75,   1.00,   1.50)    NREL ATB Adv / Base / AACE4
  5. `geo_capex_mult`:  Tri(0.50,   1.00,   2.00)    GeoVision Int-1 / Base / AACE5
  6. `batt_capex_mult`: Tri(0.75,   1.00,   1.24)    Cole & Karmakar 2030 Low/Mid/High
  7. `smr_capex_mult`:  Tri(0.75,   1.00,   2.25)    Butcher Low without its northern factor / Base / NuScale FOAK
  8. `wind_boot_q`:     Unif(0.0,   1.0)             direct quantile into 168-h clipped-AEP bootstrap pool
  9. `geo_temp_shift_c`:Tri(-15.0,  0.0,   +15.0)    coupled Stage 1 geothermal T(z) shift (C)
 10. `acc_wind`:        Tri(0.72,   0.86,   0.88)    ARI 2025 / Ipsos build-new / Ipsos use
 11. `acc_solar`:       Tri(0.77,   0.90,   0.92)    ARI 2025 / Ipsos build-new / Ipsos use
 12. `acc_geo`:         Tri(0.52,   0.67,   0.76)    Friser EGS pilot / hydro / Ipsos-EFI BC
 13. `acc_nuclear`:     Tri(0.43,   0.51,   0.63)    ARI <50km-CNA / Ipsos new / ARI 2025
 14. `acc_diesel`:      Tri(0.29,   0.47,   0.51)    Abacus-CEC / Abacus 2024 / ARI proxy

The Weibull fit and the turbine DE run once per invocation. Each draw re-evaluates those turbines
in its own wind, evaluates the solar unit, runs the geothermal ORC DE with `capex_mult=1.0` and
then runs Stage 2 NSGA-II (`capex_multipliers` and
`social_weights` applied strictly in Stage 2, avoiding double-multiplication) and writes
an atomic checkpoint JSON.
"""

from __future__ import annotations

import dataclasses
import json
import math
import os
import shutil
import socket
import time
import uuid
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import qmc, triang

from mine_energy.analysis.sensitivity import (
    _advisory_lock,
    build_wind_bootstrap_pool,
    select_wind_bootstrap_quantile,
)
from mine_energy.config import SiteConfig, load_site
from mine_energy.economics import (
    DEFAULT_LIFETIME_YEARS,
    discounted_payback_year,
    pv_cumulative_cost_curve,
)
from mine_energy.models.geothermal import active_fluids
from mine_energy.optimization import stage1 as stage1_mod
from mine_energy.optimization.stage2 import (
    DEFAULT_MCDM_WEIGHTS,
    NoFeasiblePortfolio,
    run_nsga2,
)
from mine_energy.optimization.stage2_io import build_timed_events_from_extras

MC_PRIOR_ORDER: tuple[str, ...] = (
    "discount_rate",
    "diesel_price",
    "wind_capex_mult",
    "solar_capex_mult",
    "geo_capex_mult",
    "batt_capex_mult",
    "smr_capex_mult",
    "wind_boot_q",
    "geo_temp_shift_c",
    "acc_wind",
    "acc_solar",
    "acc_geo",
    "acc_nuclear",
    "acc_diesel",
)

# Direct Uniform(0, 1) quantile index for empirical block-bootstrap wind pool
# (avoids triangular tail compression that would halve bootstrap variance & under-sample P05/P95 10x)
MC_UNIFORM_PRIORS: dict[str, tuple[float, float]] = {
    "wind_boot_q": (0.0, 1.0),
}

MC_TRIANGULAR_PRIORS: dict[str, tuple[float, float, float]] = {
    "discount_rate": (0.0407, 0.0718, 0.1200),
    "diesel_price": (0.94, 1.13, 2.40),
    "wind_capex_mult": (0.67, 1.00, 2.00),
    "solar_capex_mult": (0.75, 1.00, 1.50),
    "geo_capex_mult": (0.50, 1.00, 2.00),
    "batt_capex_mult": (0.75, 1.00, 1.24),
    "smr_capex_mult": (0.75, 1.00, 2.25),
    "geo_temp_shift_c": (-15.0, 0.0, 15.0),
    "acc_wind": (0.72, 0.86, 0.88),
    "acc_solar": (0.77, 0.90, 0.92),
    "acc_geo": (0.52, 0.67, 0.76),
    "acc_nuclear": (0.43, 0.51, 0.63),
    "acc_diesel": (0.29, 0.47, 0.51),
}

def sample_lhs_priors(n_draws: int = 500, seed: int = 42) -> list[dict[str, float]]:
    """Sample `n_draws` 14D joint LHS draws (13 Triangular + 1 Uniform `wind_boot_q`)."""
    if n_draws <= 0:
        raise ValueError(f"n_draws must be positive, got {n_draws}")
    sampler = qmc.LatinHypercube(d=len(MC_PRIOR_ORDER), seed=int(seed))
    u = sampler.random(n=int(n_draws))
    # Guard exact 0.0 / 1.0 endpoints cleanly for inverse-CDF stability
    u = np.clip(u, 1e-12, 1.0 - 1e-12)

    cols: dict[str, np.ndarray] = {}
    for j, name in enumerate(MC_PRIOR_ORDER):
        if name in MC_UNIFORM_PRIORS:
            low, high = MC_UNIFORM_PRIORS[name]
            cols[name] = low + u[:, j] * (high - low)
        else:
            low, mode, high = MC_TRIANGULAR_PRIORS[name]
            span = high - low
            c_shape = (mode - low) / span
            cols[name] = triang.ppf(u[:, j], c=c_shape, loc=low, scale=span)

    draws: list[dict[str, float]] = []
    for i in range(int(n_draws)):
        row = {"draw_idx": int(i)}
        for name in MC_PRIOR_ORDER:
            row[name] = float(cols[name][i])
        draws.append(row)
    return draws


def classify_architecture(
    wind_pct: float,
    solar_pct: float,
    geo_pct: float,
    smr_pct: float,
    *,
    presence_threshold_pct: float = 5.0,
) -> tuple[str, str]:
    """Return `(dominant_tech, architecture_label)` from delivered clean-energy shares (%)."""
    dom_map = {
        "Wind": float(wind_pct),
        "Solar": float(solar_pct),
        "Geothermal": float(geo_pct),
        "SMR": float(smr_pct),
    }
    dominant_tech = max(dom_map, key=lambda k: dom_map[k])

    arch_items = (
        ("Wind", float(wind_pct)),
        ("Solar", float(solar_pct)),
        ("Geo", float(geo_pct)),
        ("SMR", float(smr_pct)),
    )
    present = [name for name, pct in arch_items if pct >= presence_threshold_pct]
    if not present:
        present = [max(arch_items, key=lambda kv: kv[1])[0]]
    return dominant_tech, "+".join(present)


def _unique_tmp_tag() -> str:
    return f"{socket.gethostname()}.{os.getpid()}.{uuid.uuid4().hex[:8]}"


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.parent / f".{path.name}.{_unique_tmp_tag()}.tmp"
    tmp.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def _write_infeasible_geo_sentinel(stage1_dir: Path) -> dict[str, Any]:
    """Write a zero-output Stage 1 geothermal JSON when negative T(z) shift yields no positive ORC."""
    payload: dict[str, Any] = {
        "ideal_fluid": "Infeasible",
        "ideal_p3_frac": None,
        "ideal_depth": 0.0,
        "ideal_flow_rate": 0.0,
        "LCOE": 0.0,
        "capex": 0.0,
        "geo_wellfield_capex": 0.0,
        "orc_surface_capex": 0.0,
        "annual_generation": 0.0,
        "operations_maintenance": 0.0,
        "P_ORC_kW": 0.0,
        "P_gross_kW": 0.0,
        "pump_setting_depth_m": 0.0,
        "monthly_profile": [
            {"month": m_idx, "net_kW": 0.0, "monthly_kwh": 0.0}
            for m_idx in range(1, 13)
        ],
        "Emissions Intensity (g CO2e/kWh)": 0.0,
        "feasible": False,
        "geo_feasible": False,
    }
    (stage1_dir / "test_geo_ideal.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return payload


def run_monte_carlo_draw(
    site: SiteConfig,
    draw_params: dict[str, float],
    *,
    out_dir: Path,
    wind_pool: Any | None = None,
    fixed_wind_design: tuple[float, float, float] | None = None,
    fixed_wind_alternatives: tuple[tuple[float, float, float], ...] = (),
    pop_size: int = 300,
    n_gen: int = 12_000,
    processes: int = 64,
    threads: int = 16,
    seed: int = 42,
    lifetime: int = DEFAULT_LIFETIME_YEARS,
    weights: tuple[float, float, float] = DEFAULT_MCDM_WEIGHTS,
    max_diesel_backup_frac: float | None = None,
    types_per_technology: int | None = 2,
    overwrite: bool = False,
    quiet: bool = False,
) -> dict[str, Any]:
    """Execute one coupled Stage 1 + Stage 2 Monte Carlo draw and write atomic checkpoint JSON."""
    draw_idx = int(draw_params["draw_idx"])
    ckpt_path = out_dir / "draws" / f"{site.site_id}_draw_{draw_idx:03d}.json"
    if ckpt_path.is_file() and not overwrite:
        cached = json.loads(ckpt_path.read_text(encoding="utf-8"))
        if cached.get("max_diesel_backup_frac") != max_diesel_backup_frac:
            raise ValueError(f"Diesel policy differs from {ckpt_path}")
        return cached

    pool = (
        wind_pool
        if wind_pool is not None
        else build_wind_bootstrap_pool(site, block_hours=168, n_boot=1000, seed=int(seed), turbine_design=fixed_wind_design)
    )

    discount_rate = float(draw_params["discount_rate"])
    diesel_price = float(draw_params["diesel_price"])
    wind_capex_mult = float(draw_params["wind_capex_mult"])
    solar_capex_mult = float(draw_params["solar_capex_mult"])
    geo_capex_mult = float(draw_params["geo_capex_mult"])
    batt_capex_mult = float(draw_params["batt_capex_mult"])
    smr_capex_mult = float(draw_params["smr_capex_mult"])
    wind_boot_q = float(draw_params["wind_boot_q"])
    geo_temp_shift_c = float(draw_params["geo_temp_shift_c"])
    acc_wind = float(draw_params.get("acc_wind", 0.86))
    acc_solar = float(draw_params.get("acc_solar", 0.90))
    acc_geo = float(draw_params.get("acc_geo", 0.67))
    acc_nuclear = float(draw_params.get("acc_nuclear", 0.51))
    acc_diesel = float(draw_params.get("acc_diesel", 0.47))
    social_weights = {
        "wind": acc_wind,
        "solar": acc_solar,
        "geo": acc_geo,
        "nuclear": acc_nuclear,
        "diesel": acc_diesel,
    }

    draw_seed = int(seed) + draw_idx + 1
    tmp_root = out_dir / f"tmp_{site.site_id}_draw_{draw_idx:03d}_{_unique_tmp_tag()}"
    tmp_s1 = tmp_root / "stage1"
    tmp_s2 = tmp_root / "cur_sim"
    tmp_s1.mkdir(parents=True, exist_ok=True)
    tmp_s2.mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()
    try:
        draw_demand = dataclasses.replace(site.demand, diesel_price_usd_per_litre=diesel_price)
        draw_cfg = dataclasses.replace(
            site,
            demand=draw_demand,
            stage1_dir_override=tmp_s1,
            cur_sim_dir_override=tmp_s2,
        )

        # 1. Coupled Stage 1 Wind (block-bootstrap quantile -> Weibull -> Turbine DE, capex_mult=1.0)
        wind_override = select_wind_bootstrap_quantile(pool, wind_boot_q)
        wt_res = stage1_mod.optimize_site_turbine(
            draw_cfg,
            threads=threads,
            seed=draw_seed,
            discount_rate=discount_rate,
            lifetime=lifetime,
            verbose=False,
            capex_mult=1.0,
            fixed_design=fixed_wind_design,
            fixed_alternatives=fixed_wind_alternatives,
            use_empirical_hourly=True,
            wind_speeds_override=wind_override,
            out_dir=tmp_s1,
        )

        # 2. Coupled Stage 1 Solar (capex_mult=1.0)
        stage1_mod.evaluate_site_solar_unit(
            draw_cfg,
            discount_rate=discount_rate,
            lifetime=lifetime,
            capex_mult=1.0,
        )

        # 3. Coupled Stage 1 Geothermal (temp_shift_c, capex_mult=1.0)
        geo_feasible = True
        try:
            geo_res = stage1_mod.optimize_site_geothermal(
                draw_cfg,
                threads=threads,
                seed=draw_seed,
                discount_rate=discount_rate,
                lifetime=lifetime,
                temp_shift_c=geo_temp_shift_c,
                capex_mult=1.0,
                verbose=False,
            )
        except stage1_mod.GeothermalInfeasibleError:
            # Catch ONLY genuine geothermal infeasibility; let BrokenProcessPool / worker crashes fail loudly
            geo_feasible = False
            geo_res = _write_infeasible_geo_sentinel(tmp_s1)

        # 4. Stage 2 NSGA-II (apply all 5 CAPEX multipliers strictly in Stage 2)
        capex_multipliers = {
            "wind": wind_capex_mult,
            "solar": solar_capex_mult,
            "geo": geo_capex_mult,
            "battery": batt_capex_mult,
            "smr": smr_capex_mult,
        }
        xu_draw = None if geo_feasible else (100.0, 600.0, 0.0, 40.0)
        s2_res = run_nsga2(
            draw_cfg,
            pop_size=pop_size,
            n_gen=n_gen,
            seed=draw_seed,
            n_processes=processes,
            weights=weights,
            out_dir=tmp_s2,
            stage1_dir=tmp_s1,
            discount_rate=discount_rate,
            lifetime=lifetime,
            capex_multipliers=capex_multipliers,
            social_weights=social_weights,
            xu=xu_draw,
            max_diesel_backup_frac=max_diesel_backup_frac,
            types_per_technology=types_per_technology,
            wind_speeds_override=wind_override,  # every turbine option sees the resampled weather
            verbose=not quiet,
        )

        extras = s2_res["best_extras"]

        kwh = extras["annual_kwh"]
        tot_del = float(kwh["total"]) if float(kwh["total"]) > 0.0 else 1.0
        wind_pct = 100.0 * float(kwh["wind"]) / tot_del
        solar_pct = 100.0 * float(kwh["solar"]) / tot_del
        geo_pct = 100.0 * float(kwh["geo"]) / tot_del
        smr_pct = 100.0 * float(kwh["smr"]) / tot_del
        diesel_pct = 100.0 * float(kwh.get("diesel", 0.0)) / tot_del
        dominant_tech, architecture = classify_architecture(wind_pct, solar_pct, geo_pct, smr_pct)

        traj = build_timed_events_from_extras(extras, lifetime=lifetime)
        be = discounted_payback_year(
            traj["sol_capex0"],
            traj["diesel_capex0"],
            traj["sol_om"],
            traj["diesel_om"],
            r=discount_rate,
            lifetime=lifetime,
            timed_events_new=traj["timed_events_sol"],
            timed_events_baseline=traj["timed_events_diesel"],
        )
        pv_sol = pv_cumulative_cost_curve(
            lifetime,
            traj["sol_capex0"],
            traj["sol_om"],
            discount=discount_rate,
            timed_events=traj["timed_events_sol"],
        )
        pv_dsl = pv_cumulative_cost_curve(
            lifetime,
            traj["diesel_capex0"],
            traj["diesel_om"],
            discount=discount_rate,
            timed_events=traj["timed_events_diesel"],
        )

        x_best = extras["X"]
        f_best = extras["F"]
        hr = extras.get("hourly", {})
        pwr = extras.get("power_ratings_kw", {})
        costs = extras.get("costs", {})
        runtime_sec = round(time.perf_counter() - t0, 2)

        hardware = extras.get("hardware", {})
        record: dict[str, Any] = {
            **{f"selected_{key}": value for key, value in hardware.items()},
            "site_id": site.site_id,
            "short_code": site.short_code,
            "draw_idx": draw_idx,
            "seed": draw_seed,
            "discount_rate": discount_rate,
            "diesel_price": diesel_price,
            "wind_capex_mult": wind_capex_mult,
            "solar_capex_mult": solar_capex_mult,
            "geo_capex_mult": geo_capex_mult,
            "batt_capex_mult": batt_capex_mult,
            "smr_capex_mult": smr_capex_mult,
            "wind_boot_q": wind_boot_q,
            "geo_temp_shift_c": geo_temp_shift_c,
            "acc_wind": acc_wind,
            "acc_solar": acc_solar,
            "acc_geo": acc_geo,
            "acc_nuclear": acc_nuclear,
            "acc_diesel": acc_diesel,
            "geo_feasible": geo_feasible,
            "stage1_wind_R_m": float(wt_res["Best Radius (m)"]),
            "stage1_wind_Pr_kW": float(wt_res["Best Rated Power (kW)"]),
            "stage1_wind_H_m": float(wt_res["Hub Height (m)"]),
            "stage1_geo_fluid": str(geo_res.get("ideal_fluid", "")),
            "stage1_geo_depth_m": float(geo_res.get("ideal_depth", 0.0)),
            "stage1_geo_mdot_kgs": float(geo_res.get("ideal_flow_rate", 0.0)),
            "n_turbines": int(x_best[0]),
            "pv_km2": float(x_best[1]),
            "n_geoplants": int(x_best[2]),
            "smr_MW": float(x_best[3]),
            "lcoe_usd_per_kwh": float(f_best[0]),
            "emissions_g_per_kwh": float(f_best[1]),
            "social_pct": float(f_best[2]),
            "capex_musd": float(costs["capex"]["total"]) / 1e6,
            "capex0_musd": float(costs.get("capex0", costs["capex"])["total"]) / 1e6,
            "annual_om_musd": float(costs["annual_om"]["total"]) / 1e6,
            "payback_yr": float(be) if math.isfinite(be) else None,
            "pv_savings_musd": float((pv_dsl[-1] - pv_sol[-1]) / 1e6),
            "wind_pct": float(wind_pct),
            "solar_pct": float(solar_pct),
            "geo_pct": float(geo_pct),
            "smr_pct": float(smr_pct),
            "diesel_pct": float(diesel_pct),
            "diesel_backup_pct": float(hr.get("diesel_backup_pct", diesel_pct)),
            "curtailment_pct": float(hr.get("curtailment_pct", 0.0)),
            "batt_kw": float(pwr.get("batt", 0.0)),
            "batt_mwh": float(pwr.get("batt_energy_mwh", 0.0)),
            "dominant_tech": dominant_tech,
            "architecture": architecture,
            "n_nd": int(s2_res["n_nd"]),
            "max_diesel_backup_frac": max_diesel_backup_frac,
            "search_status": "feasible",
            "runtime_sec": runtime_sec,
        }
        # The whole front, so that another ranking rule can be applied to the same draws later
        fronts = ckpt_path.parent.parent / "fronts"
        fronts.mkdir(parents=True, exist_ok=True)
        pd.read_csv(tmp_s2 / "pareto_front.csv").to_csv(fronts / f"{ckpt_path.stem}.csv.gz", index=False, float_format="%.8g")
        _atomic_write_json(ckpt_path, record)
        return record
    except NoFeasiblePortfolio:
        if max_diesel_backup_frac is None:
            raise
        # Keep the sampled parameters and the failure in the denominator.
        record = dict(draw_params, site_id=site.site_id, short_code=site.short_code,
                      seed=draw_seed, n_nd=0, search_status="none_found",
                      max_diesel_backup_frac=max_diesel_backup_frac,
                      architecture="No feasible portfolio found", runtime_sec=time.perf_counter() - t0)
        _atomic_write_json(ckpt_path, record)
        return record
    finally:
        shutil.rmtree(tmp_root, ignore_errors=True)


def run_site_monte_carlo(
    site_id: str,
    *,
    n_draws: int = 500,
    start_idx: int = 0,
    end_idx: int | None = None,
    pop_size: int = 300,
    n_gen: int = 12_000,
    processes: int = 64,
    threads: int = 16,
    seed: int = 42,
    out_dir: Path,
    max_diesel_backup_frac: float | None = None,
    types_per_technology: int | None = 2,
    overwrite: bool = False,
    quiet: bool = False,
) -> list[dict[str, Any]]:
    """Run LHS Monte Carlo draws `[start_idx, end_idx)` for a single site."""
    site = load_site(site_id)
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest = out_dir / f"{site.site_id}_design.json"
    config = dict(schema=4, max_diesel_backup_frac=max_diesel_backup_frac, n_draws=n_draws, seed=seed, pop_size=pop_size,
                  n_gen=n_gen, fluids=list(active_fluids()))
    if types_per_technology is None:
        config["unrestricted_designs"] = True
    with _advisory_lock(manifest.with_suffix(".lock")):
        if manifest.exists():
            if json.loads(manifest.read_text()) != config:
                raise ValueError(f"Monte Carlo design differs from {manifest}. Use a fresh output directory.")
        elif any((out_dir / "draws").glob(f"{site.site_id}_draw_*.json")):
            raise ValueError(f"Unversioned checkpoints in {out_dir}. Use a fresh output directory.")
        else:
            _atomic_write_json(manifest, config)
    draws = sample_lhs_priors(n_draws=n_draws, seed=seed)
    hi = n_draws if end_idx is None else min(int(end_idx), int(n_draws))
    lo = max(0, int(start_idx))
    if lo >= hi:
        return []

    # Check if every draw in slice is already completed so we avoid building bootstrap pool unnecessarily
    needed_indices = [
        i for i in range(lo, hi)
        if overwrite or not (out_dir / "draws" / f"{site.site_id}_draw_{i:03d}.json").is_file()
    ]
    pool = None
    base_wind_design: tuple[float, float, float] | None = None
    base_wind_alternatives: tuple[tuple[float, float, float], ...] = ()
    if needed_indices:
        # Compute the baseline turbine options once on chronological weather so MC wind-bootstrap
        # draws evaluate interannual wind variability on fixed turbine models (no shear-shrinking).
        base_tmp = out_dir / f"tmp_{site.site_id}_base_wt_{_unique_tmp_tag()}"
        base_tmp.mkdir(parents=True, exist_ok=True)
        try:
            stage1_mod.fit_site_weibull(site, threads=threads, seed=int(seed), verbose=False, out_dir=base_tmp)
            wt_base = stage1_mod.optimize_site_turbine(
                site, threads=threads, seed=int(seed), verbose=False, use_empirical_hourly=True, out_dir=base_tmp
            )
            base_wind_design, *others = (
                (float(w["Best Radius (m)"]), float(w["Best Rated Power (kW)"]), float(w["Hub Height (m)"]))
                for w in (wt_base, *wt_base["alternatives"])
            )
            base_wind_alternatives = tuple(others)
            pool = build_wind_bootstrap_pool(
                site,
                block_hours=168,
                n_boot=1000,
                seed=int(seed),
                ref_stage1_dir=base_tmp,
                turbine_design=base_wind_design,
            )
        finally:
            shutil.rmtree(base_tmp, ignore_errors=True)

    results: list[dict[str, Any]] = []
    for i in range(lo, hi):
        rec = run_monte_carlo_draw(
            site,
            draws[i],
            out_dir=out_dir,
            wind_pool=pool,
            fixed_wind_design=base_wind_design,
            fixed_wind_alternatives=base_wind_alternatives,
            pop_size=pop_size,
            n_gen=n_gen,
            processes=processes,
            threads=threads,
            seed=seed,
            max_diesel_backup_frac=max_diesel_backup_frac,
            types_per_technology=types_per_technology,
            overwrite=overwrite,
            quiet=quiet,
        )
        results.append(rec)
        if not quiet and rec["n_nd"] == 0:
            print(f"[{site.short_code} draw {i}] No feasible portfolio found")
        elif not quiet:
            print(
                f"[{site.short_code} draw {i:03d}/{n_draws}] "
                f"{rec['architecture']} | LCOE=${rec['lcoe_usd_per_kwh']:.4f}/kWh | "
                f"GHG={rec['emissions_g_per_kwh']:.1f} g | Social={rec['social_pct']:.1f}% "
                f"({rec['runtime_sec']:.1f}s)",
                flush=True,
            )
    return results


