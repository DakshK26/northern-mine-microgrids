#!/usr/bin/env python3
"""Run Stage 1 resource fits and component-level DE optimizations for one or all sites."""

from __future__ import annotations

import argparse
import dataclasses
from pathlib import Path

from mine_energy.config import SITE_IDS, load_site
from mine_energy.optimization import stage1

ALL_STEPS = ("weibull", "turbine", "solar", "geo")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--site", default="all", help="Site ID (cs1, cs2, cs3, or 'all').")
    parser.add_argument(
        "--steps",
        default=",".join(ALL_STEPS),
        help=f"Comma-separated Stage 1 steps from {ALL_STEPS}.",
    )
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=None,
        help="Directory for Stage 1 outputs (defaults to site outputs/stage1; appends <site_id> when --site all).",
    )
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()

    steps = [s.strip().lower() for s in args.steps.split(",") if s.strip()]
    targets = SITE_IDS if args.site.lower() == "all" else (args.site,)

    for sid in targets:
        cfg = load_site(sid)
        if args.out_dir is not None:
            target_s1 = (args.out_dir / cfg.site_id) if len(targets) > 1 else args.out_dir
            cfg = dataclasses.replace(cfg, stage1_dir_override=target_s1)
        print(f"\n=== Stage 1: {cfg.short_code} ({cfg.display_name}) ===")
        if "weibull" in steps:
            df = stage1.fit_site_weibull(cfg, threads=args.threads, seed=args.seed, verbose=args.verbose)
            print(f"  [weibull] saved {len(df)} months -> {cfg.stage1_dir / 'weibull_parameters_summary.csv'}")
        if "turbine" in steps:
            res = stage1.optimize_site_turbine(cfg, use_empirical_hourly=True, threads=args.threads, seed=args.seed, verbose=args.verbose)
            print(
                f"  [turbine] R={res['Best Radius (m)']:.2f} m, Pr={res['Best Rated Power (kW)']:.1f} kW, "
                f"H={res['Hub Height (m)']:.2f} m, LCOE=${res['Levelized Cost of Energy (USD/kWh)']:.4f}/kWh"
            )
        if "solar" in steps:
            unit, _ = stage1.evaluate_site_solar_unit(cfg)
            print(
                f"  [solar] AEP={unit['Annual Energy Output (kWh)']:.2f} kWh/m2, "
                f"LCOE=${unit['Levelized Cost of Energy (USD/kWh)']:.4f}/kWh"
            )
        if "geo" in steps:
            res = stage1.optimize_available_geothermal(cfg, threads=args.threads, seed=args.seed, verbose=args.verbose)
            print(
                f"  [geo] fluid={res['ideal_fluid']}, depth={res['ideal_depth']:.1f} m, "
                f"m_dot={res['ideal_flow_rate']:.1f} kg/s, LCOE=${res['LCOE']:.4f}/kWh"
            )


if __name__ == "__main__":
    main()
