"""Compare the searches without a limit on designs per technology with those limited to two (Appendix B.3).

Usage: python analysis/unrestricted.py <unrestricted archive> <run archive> <pooled folder> [results folder]

The unrestricted archive repeats every experiment with `--unrestricted`. Run compare.py and records.py on it first,
with the pooled folder as their results folder. Searches are paired by seed under common scales at each site.
Three tables go to <results folder>/design_dispatch.
unrestricted_pairs.csv        change in hypervolume of each matched search
unrestricted_systems.csv      selected system of each study
unrestricted_sensitivity.csv  designs installed by the first-ranked system of every one-at-a-time case
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from pymoo.indicators.hv import HV

from compare import CODES, DEMAND, ENERGY, NAMES, OBJ, RESULTS, read, slots
from mine_energy.analysis.monte_carlo import MC_TRIANGULAR_PRIORS, MC_UNIFORM_PRIORS
from records import WEIGHTS, closeness


def types(frame, tech):
    cols = [f"n_{tech}_{i}" for i in slots(frame, tech)]
    return frame[cols].gt(0).sum(axis=1).to_numpy()


def matched_searches(root, previous, pooled, reference, out):
    pairs, totals = [], []
    hv = HV(ref_point=np.full(3, 1.1))
    for sid, code in CODES.items():
        # Use one scale covering the recorded checkpoints of both studies.
        old, new = [r / "benchmark" / sid for r in (previous, root)]
        with np.load(old/"reference.npz") as a, np.load(new/"reference.npz") as b:
            lo, hi = np.minimum(a["lo"], b["lo"]), np.maximum(a["hi"], b["hi"])
        assert np.all(hi > lo)

        def score(f):
            return hv((f - lo) / (hi - lo))

        for regime in ("evaluations", "clock"):
            for seed in range(1, 6):
                dirs = [p / regime / "two_stage" / str(seed) for p in (old, new)]
                meta = [json.loads((d/"result.json").read_text()) for d in dirs]
                for key in ("site", "method", "regime", "seed", "population", "cores", "generations",
                            "budget_seconds", "max_diesel_backup_frac", "allowed_fluids"):
                    if meta[0][key] != meta[1][key]:
                        raise ValueError(f"Unmatched {key} in {dirs}")
                assert meta[1]["unrestricted_designs"]
                a, b = [read(d) for d in dirs]
                wa, ga = types(a, "wind"), types(a, "geo")
                assert max(wa.max(), ga.max()) <= 2
                w, g = types(b, "wind"), types(b, "geo")
                assert (b.n_turbines <= 100).all() and (b.n_geoplants <= 15).all()
                f = b[OBJ].to_numpy()
                h2, hall = score(a[OBJ].to_numpy()), score(f)
                keep = (w <= 2) & (g <= 2)
                subset = score(f[keep]) if keep.any() else 0.
                pairs.append(dict(site=code, regime=regime, seed=seed, hv_two=h2, hv_all=hall,
                                  change_pct=100*(hall/h2-1), many_design_hv_share_pct=100*(1-subset/hall),
                                  front=len(b), three_plus=(~keep).sum(), max_wind=w.max(), max_geo=g.max(),
                                  min_lcoe_two=a[OBJ[0]].min(), min_lcoe_all=b[OBJ[0]].min(),
                                  seconds_two=meta[0]["total_seconds"], seconds_all=meta[1]["total_seconds"]))
        for label, frame in (("original", reference), ("unrestricted", pooled)):
            p = pd.read_csv(frame/"presented.csv")
            pick = p[p.site == code].iloc[0]
            r = pd.read_csv(frame/f"{code}_two_stage.csv")
            sel = r[(r.regime + "/two_stage/" + r.seed.astype(str) == pick.source) & (r.row == pick.row)]
            assert len(sel) == 1
            totals.append(dict(site=code, treatment=label, front=len(r),
                               three_plus=((types(r, "wind") > 2) | (types(r, "geo") > 2)).sum(),
                               wind_types=types(sel, "wind")[0], geo_types=types(sel, "geo")[0],
                               **pick[["system", *OBJ, "diesel_gwh", "peak_diesel_mw", "curtailed_gwh"]]))
    df = pd.DataFrame(pairs)
    df.to_csv(out/"unrestricted_pairs.csv", index=False)
    pd.DataFrame(totals).to_csv(out/"unrestricted_systems.csv", index=False)
    print(df.groupby(["site", "regime"]).change_pct.agg(["min", "median", "max"]))


def sensitivity(root, out):
    """Designs per technology in the first-ranked system of every one-at-a-time case."""
    rows = []
    for path in sorted((root / "oat").glob("*/*/summary.json")):
        f = pd.read_csv(path.with_name("pareto_front.csv"))
        f[NAMES] = 100 * f[ENERGY].to_numpy() / DEMAND
        i = int(np.argmax(closeness(f, WEIGHTS)))
        hardware = path.with_name("hardware_designs.csv")
        if hardware.exists():
            h = pd.read_csv(hardware)
            n = [types(h, tech)[i] for tech in ("wind", "geo")]
        else:  # one fixed design per technology
            n = [int(f.loc[i, c] > 0) for c in ("n_turbines", "n_geoplants")]
        rows.append(dict(site=path.parts[-2], scenario=path.parts[-3], front_row=i, wind_types=n[0], geo_types=n[1]))
    table = pd.DataFrame(rows).sort_values(["scenario", "site"])
    assert len(table) == 333
    table.to_csv(out / "unrestricted_sensitivity.csv", index=False)
    print("Cases with three or more designs of one technology", (table[["wind_types", "geo_types"]].max(axis=1) > 2).sum())


def check_draws(root, previous):
    fields = [*MC_TRIANGULAR_PRIORS, *MC_UNIFORM_PRIORS]
    for sid in CODES:
        manifest = json.loads((root / "mc" / f"{sid}_design.json").read_text())
        assert manifest.pop("unrestricted_designs")
        assert manifest == json.loads((previous / "mc" / f"{sid}_design.json").read_text())
        for i in range(500):
            path = Path("mc/draws") / f"{sid}_draw_{i:03d}.json"
            a, b = [json.loads((r/path).read_text()) for r in (previous, root)]
            assert all(a[k] == b[k] for k in ("seed", "site_id", "draw_idx", *fields)), path
            if b["search_status"] == "feasible":
                assert b["diesel_pct"] <= 3.000001
                for tech, total in [("wind", "n_turbines"), ("geo", "n_geoplants")]:
                    ns = [v for k, v in b.items() if k.startswith(f"selected_n_{tech}_")]
                    if ns:
                        assert sum(ns) == b[total], path


def main(root, previous, pooled, results=RESULTS):
    out = results / "design_dispatch"
    out.mkdir(exist_ok=True)
    matched_searches(root, previous, pooled, results, out)
    sensitivity(root, out)
    check_draws(root, previous)


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
