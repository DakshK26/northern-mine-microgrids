"""Checks of the search settings quoted in the text and Appendix B.2 that no other table holds.

Usage: python analysis/search_checks.py <run archive> [results folder]
Run compare.py first. Writes search_checks.csv with one value per row.
class_limits  hypervolume change (%) when the class limits move, from one search per site
scaling       median hypervolume gain (%) of the framework at equal time. "recorded" scales by all recorded
              fronts, as in the article, and "final" by the final fronts alone
reuse         sensitivity scenarios of 110 whose first-stage units match the baseline in geometry, output and
              cost ("identical"), or only in geometry to one part in 10,000 ("geometry")
emissions     smallest emissions cut (%) relative to diesel on the final front
survey        distance of candidate weights from the survey weights, in percentage points
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from pymoo.indicators.hv import HV

from compare import CODES, OBJ, RESULTS

UNITS = {"optimized_turbine": ("Best Radius (m)", "Best Rated Power (kW)", "Hub Height (m)", "Annual Energy (kWh)", "Initial Capital Cost (USD)"),
         "test_geo_ideal": ("ideal_depth", "ideal_flow_rate", "ideal_p3_frac", "annual_generation", "capex")}
DIESEL_G_PER_KWH = 869.984593
# Table VI of Votteler and Brent (2017), https://doi.org/10.17159/2411-9717/2017/v117n3a11
SURVEY = np.array([468, 70, 107, 202]) / 847 * 100


def units(case, columns):
    out = {}
    for name, keys in UNITS.items():
        first = json.loads((case / "stage1" / f"{name}.json").read_text())
        rows = [first, *first.get("alternatives", [])]
        out[name] = [r.get("ideal_fluid") for r in rows], np.array([[r.get(k) or 0 for k in keys[:columns]] for r in rows], float)
    return out


def same(a, b, tolerance):
    return all(a[k][0] == b[k][0] and a[k][1].shape == b[k][1].shape and np.allclose(a[k][1], b[k][1], rtol=tolerance, atol=0) for k in a)


def main(root, out=RESULTS):
    rows, hv = [], HV(ref_point=np.full(3, 1.1))
    for sid, code in CODES.items():
        def add(check, item, value):
            rows.append(dict(check=check, site=code, item=item, value=value))
        def front(path):
            return pd.read_csv(path / "pareto_front.csv")[OBJ].to_numpy()
        z = np.load(root / "benchmark" / sid / "reference.npz")
        def score(f, lo=z["lo"], hi=z["hi"]):
            return hv((f - lo) / (hi - lo))

        base = score(front(root / "oat" / "baseline" / code))
        for case in ("classes_shifted", "classes_coarse", "classes_fine"):
            add("class_limits", case, 100 * (score(front(root / "oat" / case / code)) / base - 1))

        fronts = {(m, s): front(root / "benchmark" / sid / "clock" / m / str(s) / "cur_sim")
                  for m in ("two_stage", "single_design", "one_type", "joint") for s in range(1, 6)}
        final = np.vstack(list(fronts.values()))
        for name, bounds in dict(recorded=(z["lo"], z["hi"]), final=(final.min(0), final.max(0))).items():
            h = {k: score(f, *bounds) for k, f in fronts.items()}
            for m in ("single_design", "one_type", "joint"):
                add("scaling", f"{name}/{m}", np.median([100 * (h["two_stage", s] / h[m, s] - 1) for s in range(1, 6)]))

        cases = sorted(p.parent for p in (root / "oat").glob(f"*/{code}/summary.json") if p.parts[-3] != "baseline")
        assert len(cases) == 110
        for name, columns, tolerance in (("identical", 5, 0), ("geometry", 3, 1e-4)):
            reference = units(root / "oat" / "baseline" / code, columns)
            add("reuse", name, sum(same(units(c, columns), reference, tolerance) for c in cases))

        pool = pd.read_csv(out / f"{code}_two_stage.csv")
        add("emissions", "smallest_cut_pct", 100 * (1 - pool[OBJ[1]].max() / DIESEL_G_PER_KWH))
    for w in ((55, 10, 10, 25), (55, 5, 15, 25)):
        rows.append(dict(check="survey", site="all", item="/".join(map(str, w)), value=np.abs(np.array(w) - SURVEY).sum()))
    table = pd.DataFrame(rows)
    table.to_csv(out / "search_checks.csv", index=False)
    print(table.pivot(index=["check", "item"], columns="site", values="value").round(2).to_string())


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
