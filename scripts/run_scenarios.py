"""Run each one-at-a-time case through both stages under a common annual diesel policy.

Every case starts from a copy of the reference Stage 1 folder and repeats the steps it changes.
Run the working-fluid decision and the cost ceilings first (run_experiments.py fluids, decide, premiums).
"""
import argparse
import json
import math
import os
import shutil
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

from mine_energy.analysis.sensitivity import (
    SENSITIVITY_SCENARIOS, prepare_scenario_stage1,
)
from mine_energy.config import SITE_IDS, load_site
from mine_energy.economics import DEFAULT_DISCOUNT_RATE, DEFAULT_LIFETIME_YEARS
from mine_energy.optimization import stage1, stage1_geothermal, stage1_wind
from mine_energy.optimization.stage2 import NoFeasiblePortfolio, run_nsga2

POLICIES = {"baseline": .03, "diesel_uncapped": None, "diesel_cap_4pct": .04}
# Alternative definitions of the Stage 1 unit classes, as limits between classes.
CLASSES = {
    "classes_coarse": dict(power_kw=[3875.], levels=(0., .98), net_mw=[6.]),
    "classes_shifted": dict(power_kw=[3000., 5250.], levels=(0., .5, .98), net_mw=[4., 7.5]),
    "classes_fine": dict(power_kw=[2000., 3250., 4500., 5750.], levels=(0., 1/3, 2/3, .98), net_mw=[1.5, 3., 4.5, 6., 7.5]),
}
CASES = [*POLICIES, "one_type_each", *CLASSES, *sorted(SENSITIVITY_SCENARIOS)]


def set_classes(power_kw, levels, net_mw):
    def bands(limits):
        return {f"class_{i + 1}": pair for i, pair in enumerate(zip(limits[:-1], limits[1:]))}
    stage1_wind.RATED_POWER_CLASSES_KW = bands([750., *power_kw, 7000.])
    stage1_wind.CAPACITY_FACTOR_LEVELS = levels
    stage1_geothermal.NET_CAPACITY_CLASSES_MW = bands([0., *net_mw, math.inf])


def inputs(site, key, baseline, stage1_dir, threads):
    """Stage 2 settings for one case, after re-running the Stage 1 steps that it changes."""
    shutil.copytree(baseline, stage1_dir)
    cfg = replace(site, stage1_dir_override=stage1_dir)
    if key in POLICIES:
        return site, dict(stage1_dir=stage1_dir, max_diesel_backup_frac=POLICIES[key])
    if key == "one_type_each":
        return site, dict(stage1_dir=stage1_dir, max_diesel_backup_frac=.03, types_per_technology=1)
    if key in CLASSES:
        set_classes(**CLASSES[key])
        stage1.optimize_site_turbine(cfg, threads=threads, seed=1, use_empirical_hourly=True)
        stage1.optimize_available_geothermal(cfg, threads=threads, seed=1)
        return site, dict(stage1_dir=stage1_dir, max_diesel_backup_frac=.03)
    s = SENSITIVITY_SCENARIOS[key]
    rate = s.discount_rate or DEFAULT_DISCOUNT_RATE
    xu, wind_speeds, _ = prepare_scenario_stage1(
        site, cfg, s, baseline, wind_pool=None, xu=s.xu or (100., 600., 15., 40.), discount_rate=rate,
        lifetime=DEFAULT_LIFETIME_YEARS, seed=1, threads=threads)
    if s.diesel_price_usd_per_l is not None:
        site = replace(site, demand=replace(site.demand, diesel_price_usd_per_litre=s.diesel_price_usd_per_l))
    cap = .03 if s.max_diesel_backup_frac is None else s.max_diesel_backup_frac
    return site, dict(
        stage1_dir=stage1_dir, discount_rate=rate,
        capex_multipliers=s.capex_multipliers, social_weights=s.social_weights, xu=xu,
        om_multipliers=s.om_multipliers, smr_min_frac=s.smr_min_frac, free_storage=s.free_storage,
        batt_duration_h=s.batt_duration_h, use_hellmann=s.wind_use_hellmann,
        max_diesel_backup_frac=cap, enforce_diesel_ceiling=s.enforce_diesel_ceiling,
        wind_speeds_override=wind_speeds,
    )


def run(key, site_id, args):
    policy = args.root / "fluid_policy.json"
    if not policy.is_file():
        raise SystemExit(f"Missing three-site fluid decision {policy}")
    os.environ["MINE_FLUID_POLICY"] = str(policy.resolve())
    site = load_site(site_id)
    dest = args.root / "oat" / key / site.short_code
    dest.mkdir(parents=True)
    site, kwargs = inputs(site, key, args.root / "premiums" / site.site_id / "stage1", dest / "stage1", args.threads)
    kwargs.setdefault("types_per_technology", None if args.unrestricted else 2)
    cap = kwargs["max_diesel_backup_frac"]
    meta = dict(site=site.short_code, setting=key, stage1="stage1", types_per_technology=kwargs["types_per_technology"],
                seed=1, gens=args.generations, pop=args.population,
                max_diesel_backup_frac=cap, enforce_diesel_ceiling=kwargs.get("enforce_diesel_ceiling", True))
    try:
        result = run_nsga2(site, **kwargs, seed=1, n_gen=meta["gens"], pop_size=meta["pop"],
                           n_processes=args.threads, out_dir=dest, verbose=False)
    except NoFeasiblePortfolio as exc:
        meta.update(search_status="none_found", reason=str(exc))
    else:
        front = pd.read_csv(dest / "pareto_front.csv")
        demand = site.demand.annual_demand_kwh
        if not len(front) or (cap is not None and front.kWh_diesel.max() > demand * cap + .001):
            raise ValueError(f"Invalid front for {dest}")
        np.testing.assert_allclose(front.filter(regex="^kWh_").sum(axis=1), demand, rtol=0, atol=.001)
        meta.update(search_status="feasible", best_idx=int(result["best_idx"]))
    (dest / "summary.json").write_text(json.dumps(meta, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", type=Path, help="Experiment folder with fluid_policy.json and premiums/")
    choice = parser.add_mutually_exclusive_group(required=True)
    choice.add_argument("--list", action="store_true", help="Print the task number, case and site of every run")
    choice.add_argument("--task", type=int, help="Task number from --list, for a job array")
    choice.add_argument("--case", choices=CASES, metavar="CASE")
    parser.add_argument("--site", choices=SITE_IDS, default=SITE_IDS[0], help="Used with --case")
    parser.add_argument("--threads", type=int, default=16)
    parser.add_argument("--population", type=int, default=300)
    parser.add_argument("--generations", type=int, default=12000)
    parser.add_argument("--unrestricted", action="store_true",
                        help="Let the search install every retained design instead of two per technology.")
    args = parser.parse_args()
    tasks = [(key, sid) for key in CASES for sid in SITE_IDS]
    if args.list:
        for i, (key, sid) in enumerate(tasks):
            print(i, key, sid)
        return
    if args.root is None:
        parser.error("--root is required")
    if args.task is not None and not 0 <= args.task < len(tasks):
        parser.error(f"Expected a task in 0-{len(tasks) - 1}")
    run(*(tasks[args.task] if args.task is not None else (args.case, args.site)), args)


if __name__ == "__main__":
    main()
