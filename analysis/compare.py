"""Check the ten two-stage searches of each site and pool their fronts.

Usage: python analysis/compare.py <run archive> [results folder]

Writes CS*_two_stage.csv, the non-dominated designs of all ten searches with the equipment of each one.
Fronts minimize LCOE, emissions intensity and social disagreement. Rows are ordered by TOPSIS closeness on
those three objectives, with fixed anchors and 0.70/0.10/0.20 weights. records.py applies the four-criterion
ranking of the article. Mix labels count technologies that deliver at least 5% of demand.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from mine_energy.analysis.pareto import non_dominated_mask
from mine_energy.config import SITE_IDS
from mine_energy.optimization.stage2_io import topsis_scores

RESULTS = Path(__file__).resolve().parents[1] / "results"
OBJ = ["LCOE_$/kWh", "Emissions_gCO2e_per_kWh", "Social_Disagreement_%"]
ENERGY = ["kWh_wind", "kWh_solar", "kWh_geo", "kWh_nuclear", "kWh_diesel"]
NAMES = ["wind", "pv", "geo", "smr", "diesel"]
DEMAND = 119729980.0
CODES = dict(zip(SITE_IDS, ("CS1", "CS2", "CS3")))


def slots(columns, tech):
    """Numbers of the saved design slots of one technology, for example 1 and 2 for n_wind_1 and n_wind_2."""
    prefix = f"n_{tech}_"
    return sorted(int(c[len(prefix):]) for c in columns if c.startswith(prefix) and c[len(prefix):].isdigit())


def hardware_columns(columns):
    return [c for c in columns if c.rsplit("_", 1)[-1].isdigit()]


def read(directory):
    """One run's front with readable equipment, after the policy and energy-balance checks."""
    cur, meta = directory / "cur_sim", json.loads((directory / "result.json").read_text())
    f = pd.read_csv(cur / "pareto_front.csv")
    assert len(f) and np.isfinite(f.to_numpy()).all(), directory
    np.testing.assert_allclose(f[ENERGY].sum(axis=1), DEMAND, atol=.001, rtol=0)
    assert f.kWh_diesel.max() <= .03 * DEMAND + .001 and meta["max_diesel_backup_frac"] == .03
    assert (f[OBJ[0]] <= .31612011).all() and (f[OBJ[1]] <= 869.984594).all()
    f[NAMES] = 100 * f[ENERGY].to_numpy() / DEMAND
    f = f.join(pd.read_csv(cur / "battery_sizes.csv").set_index("id"), validate="one_to_one")
    path = cur / ("joint_designs.csv" if meta["method"] == "joint" else "hardware_designs.csv")
    if path.exists():
        h = pd.read_csv(path)
        assert len(h) == len(f)
        if "n_wind_1" in h:
            for tech, total in (("wind", f.n_turbines), ("geo", f.n_geoplants)):
                assert h[[f"n_{tech}_{k}" for k in slots(h, tech)]].sum(axis=1).eq(total).all()
        else:
            h = h.rename(columns={c: c + "_1" for c in h.columns if c.startswith(("wind_", "geo_"))})
            h["n_wind_1"], h["n_geo_1"] = f.n_turbines, f.n_geoplants
    else:
        w = json.loads((directory / "stage1/optimized_turbine.json").read_text())
        g = json.loads((directory / "stage1/test_geo_ideal.json").read_text())
        h = pd.DataFrame(dict(n_wind_1=f.n_turbines, wind_R_m_1=w["Best Radius (m)"], wind_Pr_kW_1=w["Best Rated Power (kW)"],
                              wind_H_m_1=w["Hub Height (m)"], n_geo_1=f.n_geoplants, geo_fluid_1=g["ideal_fluid"],
                              geo_depth_m_1=g["ideal_depth"], geo_mdot_kgs_1=g["ideal_flow_rate"]))
    return pd.concat([f, h[hardware_columns(h)]], axis=1).assign(
        method=meta["method"], regime=meta["regime"], seed=meta["seed"], row=f.index)


def mix(frame):
    return ["+".join(n for n in NAMES[:4] if r[n] >= 5) for _, r in frame[NAMES].iterrows()]


def describe(r):
    parts = []
    for k in slots(r.index, "wind"):
        n = r.get(f"n_wind_{k}")
        if pd.notna(n) and n > 0:
            parts.append(f"{int(n)}x{r[f'wind_Pr_kW_{k}'] / 1000:.2f} MW turbine (rotor {2 * r[f'wind_R_m_{k}']:.0f} m, hub {r[f'wind_H_m_{k}']:.0f} m)")
    for k in slots(r.index, "geo"):
        n = r.get(f"n_geo_{k}")
        if pd.notna(n) and n > 0:
            net = r.get(f"geo_peak_net_kW_{k}")
            size = f"{net / 1000:.1f} MW " if pd.notna(net) else ""
            parts.append(f"{int(n)}x{size}{r[f'geo_fluid_{k}']} plant ({r[f'geo_depth_m_{k}'] / 1000:.2f} km)")
    if r.pv_km2 * 1e6 >= 1:
        parts.append(f"{r.pv_km2 * 1e6:,.0f} m2 PV")
    if r.smr_MW > 0:
        parts.append(f"{r.smr_MW:.0f} MW SMR")
    if r.get("batt_MW", 0) > 0:
        parts.append(f"{r.batt_MW:.1f} MW/{r.batt_MW * r.batt_h:.0f} MWh battery")
    return " + ".join(parts)


def pool(frame):
    p = frame.drop_duplicates(OBJ)
    p = p[non_dominated_mask(p[OBJ].to_numpy())].copy()
    p["topsis"] = topsis_scores(p[OBJ].to_numpy())
    p = p.sort_values("topsis", ascending=False)
    p["rank"] = np.arange(1, len(p) + 1)
    p["mix"], p["system"] = mix(p), [describe(r) for _, r in p.iterrows()]
    return p


def main(root, out=RESULTS):
    out.mkdir(parents=True, exist_ok=True)
    for sid, code in CODES.items():
        runs = [read(d.parent) for d in sorted((root / "benchmark" / sid).glob("*/two_stage/*/cur_sim"))]
        assert len(runs) == 10, f"Expected ten two-stage searches at {code}"
        p = pool(pd.concat(runs, ignore_index=True))
        p.to_csv(out / f"{code}_two_stage.csv", index=False)
        print(code, len(p), "designs. Mixes (%):", (100 * p["mix"].value_counts(normalize=True)).round(1).to_dict())


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
