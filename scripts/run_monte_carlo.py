#!/usr/bin/env python3
"""Run the Latin hypercube uncertainty draws. Every draw repeats the second-stage search.

Run the working-fluid decision first (run_experiments.py fluids, then decide). Draws go to <root>/mc.
A draw that is already there is skipped, so a range can be resumed or split between jobs.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

from mine_energy.analysis.monte_carlo import run_site_monte_carlo
from mine_energy.config import SITE_IDS, load_site


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--site",
        default="all",
        choices=("cs1", "cs2", "cs3", "cs1_ellesmere", "cs2_mayo", "cs3_fort_smith", "all"),
        help="Target site ID or 'all'.",
    )
    parser.add_argument("--n-draws", type=int, default=500)
    parser.add_argument("--start-idx", type=int, default=0)
    parser.add_argument(
        "--end-idx",
        type=int,
        default=None,
        help="Exclusive draw index end (defaults to --n-draws).",
    )
    parser.add_argument("--pop-size", type=int, default=300)
    parser.add_argument("--n-gen", type=int, default=12_000)
    parser.add_argument("--processes", type=int, default=64)
    parser.add_argument("--threads", type=int, default=16)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--root", type=Path, required=True, help="Experiment folder that holds fluid_policy.json")
    parser.add_argument("--max-diesel-backup-frac", type=float, default=None,
                        help="Largest share of annual demand that diesel may serve. The paper uses 0.03.")
    parser.add_argument("--unrestricted", action="store_true",
                        help="Let the search install every retained design instead of two per technology.")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args()

    if args.max_diesel_backup_frac is not None and not 0 <= args.max_diesel_backup_frac <= 1:
        parser.error("Expected an annual diesel fraction in [0, 1]")
    targets = SITE_IDS if args.site == "all" else (load_site(args.site).site_id,)
    policy = args.root / "fluid_policy.json"
    if not policy.is_file():
        parser.error(f"Missing three-site fluid decision {policy}")
    os.environ["MINE_FLUID_POLICY"] = str(policy.resolve())
    for sid in targets:
        run_site_monte_carlo(
            sid,
            n_draws=args.n_draws,
            start_idx=args.start_idx,
            end_idx=args.end_idx,
            pop_size=args.pop_size,
            n_gen=args.n_gen,
            processes=args.processes,
            threads=args.threads,
            seed=args.seed,
            out_dir=args.root / "mc",
            max_diesel_backup_frac=args.max_diesel_backup_frac,
            types_per_technology=None if args.unrestricted else 2,
            overwrite=args.overwrite,
            quiet=args.quiet,
        )


if __name__ == "__main__":
    main()
