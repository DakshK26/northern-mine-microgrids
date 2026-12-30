#!/usr/bin/env python3
"""Working-fluid decision, benchmark of the four search methods and diesel cost ceilings.

fluids     both stages with every working fluid and with the low-GWP list, for one site
decide     writes fluid_policy.json once `fluids` has run at the three sites
benchmark  one search with one method, one budget (evaluations or clock) and one seed
premiums   searches with LCOE ceilings of 1.00, 1.10 and 1.25 times the diesel cost. Its first-stage designs
           are the reference designs of the sensitivity cases and the uncertainty draws
summarize  hypervolume and IGD+ of every saved front, once the benchmark of a site is complete
"""
import argparse
import dataclasses
import json
import os
import shutil
import time
from pathlib import Path

import numpy as np
import pandas as pd
from pymoo.indicators.hv import HV
from pymoo.indicators.igd_plus import IGDPlus
from pymoo.util.nds.non_dominated_sorting import NonDominatedSorting

from mine_energy.config import SITE_IDS, load_site
from mine_energy.models.geothermal import active_fluids
from mine_energy.optimization import stage1
from mine_energy.optimization.joint_stage2 import run_joint_nsga2
from mine_energy.optimization.stage1_geothermal import write_infeasible_geo_placeholder
from mine_energy.optimization.stage2 import run_nsga2

# one_type limits the class designs to one turbine and one plant type, as in the joint search.
METHODS = ("single_design", "one_type", "two_stage", "joint")
OBJECTIVES = ["LCOE_$/kWh", "Emissions_gCO2e_per_kWh", "Social_Disagreement_%"]


def save_json(path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def prepare(site, directory, args, method):
    directory.mkdir(parents=True)
    cfg = dataclasses.replace(site, stage1_dir_override=directory)
    stage1.fit_site_weibull(cfg, threads=args.cores, seed=args.seed)
    stage1.evaluate_site_solar_unit(cfg)
    if method != "joint":
        stage1.optimize_site_turbine(cfg, threads=args.cores, seed=args.seed, use_empirical_hourly=True,
                                    keep_alternatives=method != "single_design")
        stage1.optimize_available_geothermal(cfg, threads=args.cores, seed=args.seed,
                                            keep_alternatives=method != "single_design")
    return directory


def sizing(site, stage1_dir, out_dir, args, **kwargs):
    return run_nsga2(site, stage1_dir=stage1_dir, out_dir=out_dir, seed=args.seed, n_gen=args.generations,
                     pop_size=args.population, n_processes=args.cores, verbose=False,
                     max_diesel_backup_frac=args.max_diesel_backup_frac,
                     types_per_technology=None if args.unrestricted else 2, **kwargs)


def fluid_trials(site, root, args):
    if os.environ.get("MINE_FLUID_POLICY"):
        raise ValueError("Fluid trials require the full fluid set")
    base = root / "fluids" / site.site_id
    unrestricted = prepare(site, base / "all" / "stage1", args, "two_stage")
    restricted = base / "restricted" / "stage1"
    shutil.copytree(unrestricted, restricted)
    geo = json.loads((unrestricted / "test_geo_ideal.json").read_text())
    # Stage 1 solves DE independently for each fluid with a stable seed per fluid.
    # Filtering those winners gives the exact restricted Stage 1 search at the same seed.
    candidates = [g for g in [geo, *geo.get("alternatives", [])]
                  if g["annual_generation"] > 0 and g["ideal_fluid"] not in ("R245fa", "R134a")]
    if candidates:
        candidates.sort(key=lambda g: g["LCOE"])
        payload = dict(candidates[0], alternatives=[{k: v for k, v in g.items() if k != "alternatives"}
                                                    for g in candidates[1:]],
                       allowed_fluids=[f for f in active_fluids() if f not in ("R245fa", "R134a")])
        save_json(restricted / "test_geo_ideal.json", payload)
    else:
        write_infeasible_geo_placeholder(restricted, fluid="", depth_m=0, flow_kg_s=0,
                                         reason="No feasible low-GWP design in the per-fluid search")
    rows = []
    for path in (unrestricted, restricted):
        result = sizing(site, path, path.parent / "cur_sim", args)
        g = json.loads((path / "test_geo_ideal.json").read_text())
        rows.append(dict(site=site.site_id, policy=path.parent.name, fluid=g["ideal_fluid"],
                         geo_unit_lcoe=g["LCOE"], geo_unit_aep_kwh=g["annual_generation"],
                         geo_unit_capex_usd=g["capex"], geo_unit_om_usd=g["operations_maintenance"],
                         geo_count=int(result["best_X"][2]), system_lcoe=result["best_F"][0],
                         seed=args.seed, population=args.population, generations=args.generations))
    pd.DataFrame(rows).to_csv(base / "comparison.csv", index=False)


def decide(root):
    rows = []
    for site in SITE_IDS:
        pair = pd.read_csv(root / "fluids" / site / "comparison.csv").set_index("policy")
        full, low = pair.loc["all"], pair.loc["restricted"]
        active = full.geo_count > 0
        feasible = low.geo_unit_aep_kwh > 0
        geo_ratio = low.geo_unit_lcoe / full.geo_unit_lcoe if feasible and full.geo_unit_lcoe > 0 else None
        system_ratio = low.system_lcoe / full.system_lcoe
        rows.append(dict(site=site, uses_geo=bool(active), low_gwp_feasible=bool(feasible),
                         geo_lcoe_ratio=geo_ratio, system_lcoe_ratio=system_ratio,
                         passes=bool(not active or (geo_ratio is not None and max(geo_ratio, system_ratio) <= 1.05))))
    save_json(root / "fluid_policy.json", dict(exclude_high_gwp=all(row["passes"] for row in rows), sites=rows))


def benchmark(site, root, args):
    directory = root / "benchmark" / site.site_id / args.regime / args.method / str(args.seed)
    started = time.perf_counter()
    s1 = prepare(site, directory / "stage1", args, args.method)
    preprocess = time.perf_counter() - started
    timed = args.regime == "clock"
    runner = run_joint_nsga2 if args.method == "joint" else run_nsga2
    options = dict(geo_workers=args.cores) if args.method == "joint" else dict(
        use_menu=args.method != "single_design", types_per_technology=1 if args.method != "two_stage" else None if args.unrestricted else 2)
    result = runner(site, stage1_dir=s1, out_dir=directory / "cur_sim", seed=args.seed,
                    n_gen=2**31-1 if timed else args.generations, pop_size=args.population,
                    n_processes=args.cores, verbose=False, checkpoint_dir=directory / "fronts",
                    max_diesel_backup_frac=args.max_diesel_backup_frac,
                    started=started, budget_seconds=args.seconds if timed else None, **options)
    hardware = result["best_extras"].get("hardware", {}) if result["n_nd"] else {}
    if not result["n_nd"] or not result["best_X"][0]:
        rating = None
    elif args.method == "joint":
        rating = result["best_X"][5]
    elif "n_wind_1" in hardware:
        # Mean rating of the installed turbines
        slots = [key.split("_")[-1] for key, n in hardware.items() if key.startswith("n_wind_") and n]
        rating = (sum(hardware[f"n_wind_{k}"] * hardware[f"wind_Pr_kW_{k}"] for k in slots)
                  / sum(hardware[f"n_wind_{k}"] for k in slots))
    else:
        rating = json.loads((s1 / "optimized_turbine.json").read_text())["Best Rated Power (kW)"]
    with np.load(sorted((directory / "fronts").glob("*.npz"))[-1]) as last:
        if not timed and int(last["n_eval"]) != args.population * args.generations:
            raise RuntimeError("Stage 2 evaluation count differs from the matched budget")
    extra = dict(unrestricted_designs=args.method == "two_stage") if args.unrestricted else {}
    save_json(directory / "result.json", dict(site=site.site_id, method=args.method, regime=args.regime, **extra,
              seed=args.seed, population=args.population, generations=args.generations, cores=args.cores,
              budget_seconds=args.seconds if timed else None, preprocessing_seconds=preprocess,
              total_seconds=time.perf_counter()-started, selected_wind_kw=rating, best_hardware=hardware, n_nd=result["n_nd"],
              max_diesel_backup_frac=args.max_diesel_backup_frac, best_F=result["best_F"], allowed_fluids=list(active_fluids())))


def premiums(site, root, args):
    base = root / "premiums" / site.site_id
    s1 = prepare(site, base / "stage1", args, "two_stage")
    rows = []
    for multiple in (1., 1.1, 1.25):
        out = base / f"{multiple:.2f}"
        res = sizing(site, s1, out, args, diesel_cost_multiple=multiple)
        front = pd.read_csv(out / "pareto_front.csv")[OBJECTIVES].to_numpy()
        for name, idx in (("topsis", res["best_idx"]), ("min_ghg", front[:, 1].argmin()),
                          ("min_social", front[:, 2].argmin()), ("min_cost", front[:, 0].argmin())):
            rows.append(dict(site=site.site_id, cost_multiple=multiple, selection=name, row=int(idx),
                             lcoe=front[idx, 0], emissions=front[idx, 1], social=front[idx, 2]))
    pd.DataFrame(rows).to_csv(base / "comparison.csv", index=False)


def summarize(site, root, args):
    base = root / "benchmark" / site.site_id
    records, final_fronts, bounds, trials = [], [], [], []
    for regime in ("evaluations", "clock"):
        for method in METHODS:
            for seed in args.seeds:
                directory = base / regime / method / str(seed)
                meta = json.loads((directory / "result.json").read_text())
                files = sorted((directory / "fronts").glob("*.npz"))
                if not files:
                    raise ValueError(f"Missing convergence checkpoints in {directory}")
                trials.append({
                    "method": method, "regime": regime, "seed": seed,
                    "total_seconds": meta["total_seconds"], "clock_budget_seconds": meta["budget_seconds"],
                    "selected_wind_kw": meta["selected_wind_kw"],
                    **dict(zip(("topsis_lcoe", "topsis_emissions", "topsis_social"),
                               meta["best_F"] or [None, None, None], strict=True)),
                })
                for file in files:
                    with np.load(file) as data:
                        front = data["F"]
                        records.append((meta, int(data["generation"]), int(data["n_eval"]), float(data["seconds"]), front))
                        if len(front):
                            bounds.extend([front.min(axis=0), front.max(axis=0)])
                            if file == files[-1]:
                                final_fronts.append(front)
    # One shared normalization and empirical reference front for every seed, method and checkpoint at this site.
    configurations = {(m["cores"], m["population"], m["generations"], tuple(m["allowed_fluids"])) for m, *_ in records}
    clocks = {m["budget_seconds"] for m, *_ in records if m["regime"] == "clock"}
    if len(configurations) != 1 or len(clocks) != 1:
        raise ValueError("Benchmark runs have inconsistent resources, budgets or fluids")
    if not final_fronts:
        raise ValueError("No feasible terminal fronts at this site; a convergence reference cannot be formed")
    lo, hi = np.min(bounds, axis=0), np.max(bounds, axis=0)
    span = np.where(hi > lo, hi - lo, 1.)
    union = np.unique(np.vstack(final_fronts), axis=0)
    reference = union[NonDominatedSorting().do(union, only_non_dominated_front=True)]
    np.savez_compressed(base / "reference.npz", F=reference, lo=lo, hi=hi)
    hv, igd = HV(ref_point=np.full(3, 1.1)), IGDPlus((reference - lo) / span)
    rows = []
    for meta, gen, n_eval, elapsed, f in records:
        normalized = (f - lo) / span
        rows.append(dict(**{k: meta[k] for k in ("site", "method", "regime", "seed", "preprocessing_seconds")},
                         generation=gen, n_eval=n_eval, seconds=elapsed, feasible_points=len(f),
                         hv=float(hv(normalized)) if len(f) else 0.0,
                         igd_plus=float(igd(normalized)) if len(f) else np.nan))
    table = pd.DataFrame(rows)
    table.to_csv(base / "convergence.csv", index=False)
    keys = ["method", "regime", "seed"]
    endpoints = table.groupby(keys, sort=False).tail(1).merge(pd.DataFrame(trials), on=keys, validate="one_to_one")
    endpoints.to_csv(base / "endpoints.csv", index=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("fluids","decide","benchmark","premiums","summarize"))
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--site", choices=SITE_IDS, default=SITE_IDS[0])
    parser.add_argument("--method", choices=METHODS, default="two_stage")
    parser.add_argument("--regime", choices=("clock","evaluations"), default="evaluations")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--seeds", type=int, nargs="+", default=[1,2,3,4,5])
    parser.add_argument("--cores", type=int, default=64)
    parser.add_argument("--population", type=int, default=300)
    parser.add_argument("--generations", type=int, default=12000)
    parser.add_argument("--seconds", type=float, default=900)
    parser.add_argument("--max-diesel-backup-frac", type=float, default=None,
                        help="Largest share of annual demand that diesel may serve. The paper uses 0.03.")
    parser.add_argument("--unrestricted", action="store_true",
                        help="Let the two-stage search install every retained design instead of two per technology.")
    args = parser.parse_args()
    if args.action == "decide":
        decide(args.root)
    else:
        if args.action in ("benchmark","premiums"):
            policy = args.root / "fluid_policy.json"
            if not policy.is_file():
                parser.error(f"Missing three-site fluid decision {policy}")
            os.environ["MINE_FLUID_POLICY"] = str(policy.resolve())
        procedures = dict(fluids=fluid_trials, benchmark=benchmark, premiums=premiums, summarize=summarize)
        procedures[args.action](load_site(args.site), args.root, args)


if __name__ == "__main__":
    main()
