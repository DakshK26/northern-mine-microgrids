#!/usr/bin/env python3
"""Rebuild filled hourly and monthly mean temperature CSVs from raw ECCC monthly CSVs."""

from __future__ import annotations

import argparse

from mine_energy.config import SITE_IDS, load_site
from mine_energy.preprocessing.temperature import build_site_temperature_profiles


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--site", default="all", help="Site ID (cs1, cs2, cs3, or 'all').")
    args = parser.parse_args()

    targets = SITE_IDS if args.site.lower() == "all" else (args.site,)
    for sid in targets:
        cfg = load_site(sid)
        summary = build_site_temperature_profiles(cfg.wind_months_dir, cfg.temp_data_dir)
        print(f"[{cfg.short_code}] Rebuilt {cfg.temp_data_dir} | annual mean = {summary['mean_temp_c'].mean():.3f} C")


if __name__ == "__main__":
    main()
