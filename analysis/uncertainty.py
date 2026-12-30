"""First-ranked systems in the one-at-a-time cases and in the uncertainty draws.

Usage: python analysis/uncertainty.py <run archive> [results folder]

Every case and draw has its own two-stage search, ranked with the four criteria of records.WEIGHTS.
sensitivity.csv  110 cases and the baseline per site, with the hypervolume of the class and one-type cases
mc_draws.csv     the sampled inputs and the first-ranked system of every draw
mc_bands.csv     quantiles over the draws of each site
mc_mixes.csv     share of the draws with each generation mix
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from pymoo.indicators.hv import HV

from compare import CODES, DEMAND, ENERGY, NAMES, OBJ, RESULTS, describe, hardware_columns, mix
from mine_energy.analysis.monte_carlo import MC_PRIOR_ORDER
from mine_energy.analysis.sensitivity import SENSITIVITY_SCENARIOS
from mine_energy.optimization.stage2_io import select_nd_index
from records import WEIGHTS, closeness
from systems import SIZES


def cases(root):
    rows, fronts = [], {}
    for path in sorted((root / "oat").glob("*/*/summary.json")):
        meta, cur = json.loads(path.read_text()), path.parent
        s = SENSITIVITY_SCENARIOS.get(meta["setting"])
        tag = dict(site=meta["site"], scenario=meta["setting"], group=s.group if s else "design_choice", status=meta["search_status"])
        if meta["search_status"] != "feasible":
            rows.append(tag)
            continue
        f = pd.read_csv(cur / "pareto_front.csv")
        np.testing.assert_allclose(f[ENERGY].sum(axis=1), DEMAND, atol=.001, rtol=0)
        # The search ranks its front on three objectives. Repeated designs can swap places after the rounding in
        # the CSV, so that ranking is checked by value.
        np.testing.assert_allclose(f.loc[select_nd_index(f[OBJ].to_numpy()), OBJ].astype(float), f.loc[meta["best_idx"], OBJ].astype(float), rtol=1e-9)
        f[NAMES] = 100 * f[ENERGY].to_numpy() / DEMAND
        f = f.join(pd.read_csv(cur / "battery_sizes.csv").set_index("id"), validate="one_to_one")
        path = cur / "hardware_designs.csv"  # absent when each technology has a single design
        h = pd.read_csv(path) if path.exists() else pd.DataFrame(index=f.index)
        fronts[meta["site"], meta["setting"]] = f
        i = int(np.argmax(closeness(f, WEIGHTS)))
        r = pd.concat([f, h[hardware_columns(h)]], axis=1).loc[i]
        mixes = pd.Series(mix(f)).value_counts(normalize=True)
        rows.append(dict(**tag, row=i, mix=mix(r.to_frame().T)[0], **r[OBJ], **r[NAMES], **r[SIZES], system=describe(r) if len(h.columns) else "",
                         front_top_mix=mixes.index[0], front_mixed_pct=100 * mixes[mixes.index.str.contains("\\+", regex=True)].sum(),
                         min_lcoe=f[OBJ[0]].min(), min_emissions=f[OBJ[1]].min(), min_social=f[OBJ[2]].min()))
    table = pd.DataFrame(rows)
    for site, g in table.groupby("site"):
        keys = [k for k in g.scenario if k in ("baseline", "one_type_each") or k.startswith("classes_")]
        bounds = np.vstack([fronts[site, k][OBJ].to_numpy() for k in keys])
        lo, hi = bounds.min(0), bounds.max(0)
        for k in keys:
            table.loc[(table.site == site) & (table.scenario == k), "hv"] = HV(ref_point=np.full(3, 1.1))((fronts[site, k][OBJ].to_numpy() - lo) / (hi - lo))
    return table


def draws(root):
    rows = []
    for path in sorted((root / "mc/draws").glob("*.json")):
        d = json.loads(path.read_text())
        row = dict(site=CODES[d["site_id"]], draw_idx=d["draw_idx"], seed=d["seed"], **{k: d[k] for k in MC_PRIOR_ORDER}, status=d["search_status"], front=d["n_nd"])
        if d["search_status"] == "feasible":
            f = pd.read_csv(root / "mc/fronts" / f"{path.stem}.csv.gz")
            f[NAMES] = 100 * f[ENERGY].to_numpy() / DEMAND
            np.testing.assert_allclose(f.loc[select_nd_index(f[OBJ].to_numpy()), OBJ].astype(float), [d[k] for k in ("lcoe_usd_per_kwh", "emissions_g_per_kwh", "social_pct")], rtol=1e-5)
            i = int(np.argmax(closeness(f, WEIGHTS)))
            r = f.loc[i]
            row.update(row=i, mix=mix(r.to_frame().T)[0], **r[OBJ], **r[NAMES], **r[SIZES])
        rows.append(row)
    return pd.DataFrame(rows)


def main(root, out=RESULTS):
    oat = cases(root)
    oat.to_csv(out / "sensitivity.csv", index=False)
    print(oat.groupby(["site", "status"]).size().to_string())
    print(oat.groupby("site").mix.value_counts().to_string())
    mc = draws(root)
    mc.to_csv(out / "mc_draws.csv", index=False)
    groups = mc[mc.status == "feasible"].groupby("site")
    groups[[*OBJ, *NAMES]].quantile([.05, .25, .5, .75, .95]).rename_axis(["site", "quantile"]).to_csv(out / "mc_bands.csv")
    share = groups.mix.value_counts(normalize=True).mul(100).rename("draws_pct")
    share.to_csv(out / "mc_mixes.csv")
    print(share.round(1).to_string())


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
