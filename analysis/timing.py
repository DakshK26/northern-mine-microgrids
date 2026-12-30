"""Replay hourly generation profiles for Sections 4.3 and 4.4, without resizing.

Usage: python analysis/timing.py <run archive> [results folder]
Run compare.py first.
Wind pairs use separate 900 s fronts. Solar years use the systems selected from the pooled fronts.
"""
from dataclasses import replace
import json
import os
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.optimize import brentq

from compare import CODES, OBJ, RESULTS, read, slots
from mine_energy.config import load_site
from mine_energy.economics import HOURS_ARRAY
from mine_energy.models import dispatch
from records import WEIGHTS, first_ranked
from systems import SIZES, load, replay


def match_wind_energy(donor_kw, target_kwh, rating_kw):
    """Scale a donor profile on hourly intervals, retaining zeros and capping each hour."""
    if not np.isfinite(donor_kw).all() or (donor_kw < 0).any() or not np.isfinite([target_kwh, rating_kw]).all():
        raise ValueError("Invalid wind output, target or rating")
    positive = donor_kw[donor_kw > 0]
    if target_kwh <= 0 or rating_kw <= 0 or target_kwh > rating_kw * positive.size:
        raise ValueError("Cannot match annual generation within the rating during positive wind hours")

    def energy_gap(scale):
        return np.minimum(scale * donor_kw, rating_kw).sum() - target_kwh

    # At this bound even the smallest positive observation reaches nameplate.
    scale = brentq(energy_gap, 0.0, 2 * rating_kw / positive.min(), xtol=1e-13)
    matched = np.minimum(scale * donor_kw, rating_kw)
    np.testing.assert_allclose(matched.sum(), target_kwh, rtol=0, atol=0.001)
    return matched, scale


def reconstruct(root, sid, row):
    model = load(root, sid, row)
    x = row[SIZES].to_numpy(float)
    e = model.build_extras_from_X(x)
    np.testing.assert_allclose(e["F"], row[OBJ].to_numpy(float), rtol=1e-6)
    return model, x, e["power_ratings_kw"]


def wind_pair(root, sid, seed):
    """Compare each system with itself. Both selections must have wind."""
    picks = {}
    for method in ("single_design", "two_stage"):
        run = root / "benchmark" / sid / "clock" / method / str(seed)
        meta = json.loads((run / "result.json").read_text())
        if meta["site"] != sid or meta["budget_seconds"] != 900:
            raise ValueError(f"Expected a 900 s search for {sid} in {run}")
        front = read(run)
        row = first_ranked(front, WEIGHTS)
        if (row.regime, row.method, row.seed) != ("clock", method, seed):
            raise ValueError(f"Run mismatch for {sid}, {method}, seed {seed}")
        picks[method] = row
    if any(r.n_turbines == 0 for r in picks.values()):
        return []

    systems = {k: reconstruct(root, sid, r) for k, r in picks.items()}
    wind = {k: m.hourly_profiles.wind_kw_per_turbine * x[0] for k, (m, x, _) in systems.items()}
    rows = []
    for method, (model, x, battery) in systems.items():
        other = "single_design" if method == "two_stage" else "two_stage"
        r = picks[method]
        # Use turbine nameplates, not the equivalent power used in storage calculations.
        rating = sum(r[f"n_wind_{j}"] * r[f"wind_Pr_kW_{j}"] for j in slots(r.index, "wind") if r.get(f"n_wind_{j}", 0) > 0)
        own = wind[method]
        if own.max() > rating + 1e-6:
            raise ValueError(f"Original wind output exceeds nameplate at {sid}, seed {seed}")
        matched, scale = match_wind_energy(wind[other], own.sum(), rating)
        for case, kw, factor in (("own", own, 1.), ("other_timing", matched, scale)):
            result = replay(model, x, battery, wind_kw=kw)
            if case == "own":
                np.testing.assert_allclose(result["diesel_pct"], r.diesel, atol=1e-6, rtol=0)
            rows.append(dict(site=CODES[sid], seed=seed, method=method, row=int(r.row), case=case,
                             wind_gwh=kw.sum() / 1e6, rated_mw=rating / 1e3, peak_wind_mw=kw.max() / 1e3,
                             scale=factor, battery_mw=battery["batt"] / 1e3,
                             battery_mwh=battery["batt_energy_mwh"], **result))
    return rows


def solar_years(root, out, sid):
    """Use the production PV calculation for each year and verify all twelve monthly yields."""
    cfg = load_site(sid)
    front = pd.read_csv(out / f"{CODES[sid]}_two_stage.csv")
    r = first_ranked(front, WEIGHTS)
    model, x, battery = reconstruct(root, sid, r)
    source = f"{r.regime}/{r.method}/{r.seed}"
    s1 = root / "benchmark" / sid / source / "stage1"
    target = pd.read_csv(s1 / "irradiance_parameters_summary.csv")["Monthly Yield (kWh/m2)"].to_numpy()
    cuts = np.cumsum(HOURS_ARRAY.astype(int))[:-1]
    reference = dispatch._select_median_ghi_file(cfg)
    rows = []
    for path in sorted(cfg.solar_ghi_dir.glob(cfg.solar.file_glob)):
        # Source files are named 'EUREKA_CWEEDS2011_ - YYYY' or 'POWER_Point_Hourly_YYYY0101_...'.
        year = int(path.stem[-4:] if cfg.solar.data_format == "cweeds" else path.name.split("_")[3][:4])
        single_year = replace(cfg, solar=replace(cfg.solar, file_glob=path.name))
        pv = dispatch.build_site_hourly_pv_kw_per_m2(single_year, s1)
        monthly = np.array([v.sum() for v in np.split(pv, cuts)])
        np.testing.assert_allclose(monthly, target, atol=1e-6, rtol=0)
        result = replay(model, x, battery, pv_kw_per_m2=pv)
        if path == reference:
            np.testing.assert_allclose(pv, model.hourly_profiles.pv_kw_per_m2, atol=1e-10, rtol=0)
            np.testing.assert_allclose(result["diesel_pct"], r.diesel, atol=1e-6, rtol=0)
        # Unit yield in kWh/m² multiplied by installed area in km² gives GWh.
        rows.append(dict(site=CODES[sid], source=source, row=int(r.row), year=year, baseline=path == reference,
                         area_m2=x[1] * 1e6, pv_gwh=pv.sum() * x[1], **result))
    if sorted(r["year"] for r in rows) != list(range(2005, 2018)) or sum(r["baseline"] for r in rows) != 1:
        raise ValueError(f"Incomplete solar record for {sid}")
    return rows


def main(root, out=RESULTS):
    os.environ["MINE_FLUID_POLICY"] = str(root / "fluid_policy.json")
    wind = pd.DataFrame([r for sid in CODES for seed in range(1, 6) for r in wind_pair(root, sid, seed)])
    solar = pd.DataFrame([r for sid in CODES for r in solar_years(root, out, sid)])
    print(wind.groupby(["site", "method", "case"])[["wind_gwh", "diesel_pct", "curtailed_gwh"]].median())
    print(solar.groupby("site").diesel_pct.agg(["min", "max"]))
    wind.to_csv(out / "wind_timing.csv", index=False)
    solar.to_csv(out / "solar_timing.csv", index=False)


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
