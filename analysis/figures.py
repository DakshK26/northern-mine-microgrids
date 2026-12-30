"""Draw every data figure of the article and supplement. Nothing is placed by hand.

Usage: python analysis/figures.py <run archive> [results folder]
Run the other analysis scripts first. Files go to <results folder>/figures. Figures 1 and S2.3 are schematics without data and are not drawn here.
"""
import json
import sys
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from burnup_figure import plot_burnup_figure
from compare import CODES, OBJ, RESULTS
from records import WEIGHTS, first_ranked
from mine_energy.config import REPO_ROOT, load_site
from mine_energy.economics import MONTH_ABBR
from mine_energy.models import wind as wind_model
from mine_energy.models.wind import load_speeds_from_eccc_csv

INK, TEAL, BLUE, OCHRE, SLATE = "#172f45", "#007b74", "#365ca3", "#b4591b", "#798995"
SITES = dict(CS1="Ellesmere Island", CS2="Mayo", CS3="Fort Smith")
SOURCE_COLORS = dict(wind="#2455A0", geo="#006559", smr="#B53641", pv="#F0C34C", diesel="#e0701d")
COLORS, MARKERS = (TEAL, BLUE, OCHRE), "os^"
TECH_COLORS = dict(wind="#4E79A7", solar="#E69F00", geo="#9C755F", nuclear="#59A14F")
RED = "#9f392d"
MONTHS = "January February March April May June July August September October November December".split()
mpl.rcdefaults()  # ignore personal matplotlib settings
mpl.rcParams.update({"font.size": 10, "pdf.fonttype": 42, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.labelcolor": INK, "text.color": INK, "axes.axisbelow": True})


def save(fig, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path.with_suffix(".pdf"), bbox_inches="tight", pad_inches=.06, metadata={"CreationDate": None})
    plt.close(fig)


def site_fronts(fronts, picks, out):
    """Figure 2. Pooled fronts colored by generation mix, with the four-criterion selection."""
    mixes = {
        "wind": ("Wind", SOURCE_COLORS["wind"]), "geo": ("Geothermal", SOURCE_COLORS["geo"]),
        "wind+pv": ("Wind + PV", "#8199D9"), "wind+geo": ("Wind + geothermal", "#91A339"),
        "wind+smr": ("Wind + SMR", "#934A88"), "pv+geo": ("PV + geothermal", "#DF8E00"),
        "smr": ("SMR", SOURCE_COLORS["smr"]), "wind+pv+geo": ("Wind + PV + geothermal", "#169CB3"),
    }
    fig, axes = plt.subplots(3, 3, figsize=(7.6, 8.45))
    fig.subplots_adjust(left=.093, right=.993, bottom=.164, top=.943, wspace=.237, hspace=.36)
    marker = dict(marker="D", ms=5.15, mfc="#13191F", mec="white", mew=.85, ls="none")
    for col, (site, name) in enumerate(SITES.items()):
        frame = fronts[site]
        choice = first_ranked(frame, WEIGHTS)
        np.testing.assert_allclose(choice[OBJ].to_numpy(float), picks.loc[site, OBJ].to_numpy(float),
                                   rtol=1e-8, atol=1e-9)
        if frame["mix"].isna().any():
            raise ValueError(f"Missing generation mix for {site}")
        axes[0, col].set_title(name, fontsize=11.7, weight="bold", pad=10)
        cost, ghg, social = OBJ
        for row, (x, y) in enumerate(((cost, ghg), (cost, social), (ghg, social))):
            ax = axes[row, col]
            scale = 100 if x == cost else 1
            for key, group in frame.groupby("mix"):
                ax.scatter(scale * group[x], group[y], color=mixes[key][1], s=3.6, alpha=.82, linewidths=0)
            ax.plot(scale * choice[x], choice[y], zorder=5, **marker)
            ax.grid(color="#E1E5E8", linewidth=.51)
            ax.tick_params(length=2.6, width=.6, pad=3.4, labelsize=9, colors="#212931")
            ax.spines[["bottom", "left"]].set(color="#53606A", linewidth=.72)
            if x == cost:
                ax.set(xticks=[10, 15, 20, 25, 30], xlim=(7.5, 33.4))
            else:
                ax.set(xticks=[20, 40, 60, 80], xlim=(8, 92))
            if y == ghg:
                ax.set(yticks=[20, 40, 60, 80], ylim=(8, 92))
            else:
                ax.set_yticks(([15, 25, 35, 45], [27, 29, 31, 33], [18, 23, 28, 33])[col])
                ax.margins(y=.092)
            ax.text(.958 if row else .042, .955, f"({chr(97 + 3 * row + col)})",
                    ha="right" if row else "left", va="top", size=9.4, weight="bold", transform=ax.transAxes)

            # At Mayo both minima and the selection coincide. Ring the diamond once.
            for i in frame[[x, y]].idxmin().unique():
                point = frame.loc[i]
                ax.plot(scale * point[x], point[y], marker="o", ms=8.6 if i == choice.name else 4.1,
                        mfc="none" if i == choice.name else "white", mec="#1D252D", mew=.85, zorder=4)
    axes[0, 0].set_ylabel("GHG intensity (g CO₂e/kWh)", fontsize=9.8)
    for ax in axes[1:, 0]:
        ax.set_ylabel("Social disagreement (%)", fontsize=9.8)
    for ax in axes[:2, 1]:
        ax.set_xlabel("System LCOE (2024 US¢/kWh)", fontsize=10.5)
    axes[2, 1].set_xlabel("Life-cycle GHG intensity (g CO₂e/kWh)", fontsize=10.5)
    handles = [Line2D([], [], ls="none", marker="o", color=color, ms=6.2, label=name)
               for name, color in mixes.values()]
    fig.legend(handles=handles, loc="lower center", ncol=4, frameon=False, bbox_to_anchor=(.52, .025),
               handlelength=.85, handletextpad=.35, columnspacing=1.6, fontsize=9.4)
    symbols = [Line2D([], [], label="Selected system", **marker),
               Line2D([], [], ls="none", marker="o", mfc="white", mec="#1D252D", ms=5, label="Objective minimum")]
    fig.legend(handles=symbols, ncol=2, handlelength=.85, handletextpad=.42, loc="lower center",
               bbox_to_anchor=(.52, -.008), frameon=False, fontsize=9.4)
    save(fig, out / "site_fronts")


def benchmark(pairs, out):
    """Figure 3. Hypervolume gains from the two equipment comparisons at equal time."""
    panels = [("A  vs. lowest-LCOE designs only", "single_design", BLUE),
              ("B  vs. one design per technology", "one_type", TEAL)]
    fig, axes = plt.subplots(1, 2, figsize=(7.8, 2.25), sharey=True)
    for ax, (title, other, c) in zip(axes, panels):
        q = pairs[(pairs.regime == "clock") & (pairs.other == other)]
        for j, site in enumerate(SITES):
            v = q[q.site == site].sort_values("seed")["hv_gain_pct"].to_numpy()
            assert len(v) == 5 and np.isfinite(v).all()
            ax.barh(j, np.median(v), .34, color=c, alpha=.2)
            ax.plot(v, j + np.linspace(-.26, .26, 5), "o", ms=3.2, color=SLATE)
            ax.plot(np.median(v), j, "D", ms=5.5, color=c)
            ax.text(1.02, j, f"{np.median(v):+.1f}%".replace("-", "−"), transform=ax.get_yaxis_transform(), va="center", color=c, weight="bold", size=9)
        ax.axvline(0, color=INK, lw=.8)
        ax.set_title(title, loc="left", fontsize=10, weight="bold", color=c)
        ax.grid(axis="x", alpha=.3)
        ax.margins(x=.08)
        ax.xaxis.set_major_formatter(lambda x, _: f"{x:g}%")
        ax.tick_params(axis="y", length=0)
    axes[0].set_yticks(range(3), SITES.values())
    axes[0].set_ylim(2.5, -.5)
    fig.legend(handles=[Line2D([], [], ls="", marker="o", ms=3.2, color=SLATE, label="Paired seed"), Line2D([], [], ls="", marker="D", ms=5.5, color=INK, label="Median")],
               loc="lower center", ncol=2, frameon=False, bbox_to_anchor=(.5, -.09))
    fig.tight_layout(w_pad=3.2)
    save(fig, out / "benchmark")


def dispatch(comp, out):
    """Figure 4. The 168 consecutive hours with the most diesel generation summed over the three sites."""
    traces = {c: pd.read_csv(comp / "systems" / c / "hourly.csv") / 1e3 for c in SITES}
    total = sum(t.diesel_kw for t in traces.values())
    start = int(total.rolling(168).sum().shift(-167).idxmax())
    fig, axes = plt.subplots(3, 1, figsize=(7.6, 4.9), sharex=True, sharey=True)
    x = np.arange(168)
    for ax, (code, t) in zip(axes, traces.items()):
        w = t.iloc[start:start + 168]
        direct = np.minimum(w.clean_kw, w.load_kw).to_numpy()
        ax.stackplot(np.append(x, 168), *[np.append(v, v[-1]) for v in (direct, w.discharge_kw.to_numpy(), w.diesel_kw.to_numpy())],
                     colors=("#8acaca", BLUE, "#e0701d"), step="post", lw=0)
        ax.step(np.append(x, 168), np.append(w.load_kw, w.load_kw.iloc[-1]), where="post", color=INK, lw=1.3)
        ax.set_title(SITES[code], loc="left", fontsize=9.5, weight="bold", pad=3)
        ax.set_title(f"Diesel in window {w.diesel_kw.sum():,.1f} MWh", loc="right", fontsize=8.5, pad=3)
        ax.set(xlim=(0, 168), ylim=(0, 17), yticks=[0, 8, 16], ylabel="MW")
        for d in range(24, 168, 24):
            ax.axvline(d, color="white", lw=.8)
    axes[-1].set_xticks(range(12, 168, 24), [f"Day {d}" for d in range(1, 8)])
    axes[-1].tick_params(axis="x", length=0)
    fig.legend(handles=[Patch(color="#8acaca", label="Direct non-diesel supply"), Patch(color=BLUE, label="Battery discharge"), Patch(color="#e0701d", label="Diesel"),
                        Line2D([], [], color=INK, label="Mine demand")], loc="upper center", ncol=4, frameon=False, fontsize=9)
    fig.supxlabel(f"Model hours {start:,}–{start + 167:,}", fontsize=9, y=.01)
    fig.tight_layout(rect=(0, .01, 1, .95))
    save(fig, out / "dispatch")


def geothermal(units, out):
    """Figure 5. Geothermal units and selected systems against the shift in subsurface temperature.

    The four-criterion selection is kept even when it switches generation mix.
    """
    panels = [("unit_geo_depth_m", "Well depth (km)", 1e-3), ("unit_geo_GWh", "Plant output\n(GWh/year)", 1),
              ("unit_geo_cents", "Plant LCOE\n(US¢/kWh)", 1), ("system_cents", "System LCOE\n(US¢/kWh)", 1)]
    fig, axes = plt.subplots(len(panels), 3, figsize=(8.3, 7.1), sharex=True)
    for j, (code, name) in enumerate(SITES.items()):
        q = units.loc[code].dropna(subset=["geo_shift_C"]).sort_values("geo_shift_C")
        assert len(q) == 7
        for i, (col, label, scale) in enumerate(panels):
            ax = axes[i, j]
            # Discrete searches can switch technologies. Do not interpolate between them.
            ax.axhline(q.loc[q.geo_shift_C == 0, col].item()*scale, ls=":", color=SLATE, lw=1)
            ax.scatter(q.geo_shift_C, q[col] * scale, color=BLUE, s=24, zorder=3)
            for t in q.geo_shift_C[q[col].isna()]:
                ax.axvspan(t - 1.2, t + 1.2, color=RED, alpha=.14, lw=0)
                ax.text(t, .5, "Infeasible", rotation=90, transform=ax.get_xaxis_transform(), ha="center", va="center", color=RED, size=8.5)
            ax.grid(alpha=.3)
            ax.margins(y=.18)
            if i == 0:
                ax.set_ylim(4.4, 5.2)
            ax.set(xticks=[-15, 0, 15], xlim=(-18, 18))
            if j == 0:
                ax.set_ylabel(label)
        axes[0, j].set_title(name, weight="bold", fontsize=10.5)
        axes[0, j].invert_yaxis()
    fig.supxlabel("Change in subsurface temperature (°C)", fontsize=10)
    fig.align_ylabels()
    fig.tight_layout(h_pad=.6)
    save(fig, out / "atlas_geothermal")


def finance(cost, picks, out):
    """Figure 6. Savings of the selected systems under fuel, discount-rate and capital-cost stresses, with the equipment fixed."""
    margin = 100 * (cost.diesel_lcoe - cost[OBJ[0]])
    base = 100 * (picks.diesel_lcoe - picks[OBJ[0]])
    fig, axes = plt.subplots(2, 3, figsize=(10, 6.2))
    gs = axes[0, 0].get_gridspec()
    for ax in axes[0]:
        ax.remove()
    lines = [("diesel", (.94, 1.07, 1.13, 1.45, 1.99, 2.4), "Diesel price (USD/L)", 1.13), ("discount", (4.07, 5, 7.18, 8.36, 10, 12), "Discount rate (%)", 7.18)]
    top = gs[0, :].subgridspec(1, 2)
    for k, (name, x, label, ref) in enumerate(lines):
        ax = fig.add_subplot(top[k])
        for j, code in enumerate(SITES):
            y = [margin[code, f"{name}_{v:.2f}".replace(".", "p")] for v in x]
            np.testing.assert_allclose(y[x.index(ref)], base[code], atol=1e-6)
            ax.plot(x, y, color=COLORS[j], marker=MARKERS[j], label=SITES[code])
        ax.axvline(ref, color=SLATE, ls=":", lw=1)
        ax.axhline(0, color=RED, lw=1)
        ax.set(xlabel=label)
        ax.grid(alpha=.3)
        if k == 0:
            ax.set_ylabel("Savings vs diesel\n(US ¢/kWh)")
            ax.legend(frameon=False, fontsize=9)
    groups = [("Wind", ["capex_wind_0p67", "capex_wind_2p00"]), ("PV", ["capex_pv_0p75", "capex_pv_0p828", "capex_pv_1p50"]),
              ("Geothermal", ["capex_geo_0p50", "capex_geo_1p50", "capex_geo_2p00"]),
              ("SMR", sorted(k for k in margin.index.get_level_values(1).unique() if k.startswith("capex_smr"))),
              ("Battery", sorted(k for k in margin.index.get_level_values(1).unique() if k.startswith("capex_batt")))]
    for j, (ax, code) in enumerate(zip(axes[1], SITES)):
        for i, (_, keys) in enumerate(groups):
            v = np.array([margin[code, k] for k in keys])
            ax.plot([min(v.min(), base[code]), max(v.max(), base[code])], [i, i], color=COLORS[j], lw=5, alpha=.3, solid_capstyle="butt")
            ax.plot(v, np.full(len(v), i), "o", color=COLORS[j], ms=5)
        ax.axvline(base[code], color=SLATE, ls=":", lw=1)
        ax.axvline(0, color=RED, lw=1)
        ax.set(title=SITES[code], yticks=range(len(groups)), yticklabels=[g for g, _ in groups] if j == 0 else [],
               xlim=(-2, 28), xlabel="Savings vs diesel (US ¢/kWh)")
        ax.invert_yaxis()
        ax.grid(axis="x", alpha=.3)
    fig.tight_layout()
    save(fig, out / "atlas_finance")


def diversity(curve, weight, out):
    """Figure 7. Supply mix of the first-ranked design as the weight on supply diversity grows."""
    fig, axes = plt.subplots(1, 3, figsize=(8.6, 2.7), sharex=True, sharey=True)
    sources = dict(wind="Wind", pv="PV", geo="Geothermal", smr="SMR", diesel="Diesel")
    for ax, (code, name) in zip(axes, SITES.items()):
        q = curve[curve.site == code]
        ax.stackplot(100 * q.diversity_weight, *[q[k] for k in sources], colors=[SOURCE_COLORS[k] for k in sources], step="post", lw=0)
        ax.axvline(100 * weight, color=INK, lw=1.1, ls="--")
        ax.set(xlim=(0, 50), ylim=(0, 100), title=name)
    axes[0].set_ylabel("Delivered energy (%)")
    fig.supxlabel("Weight on supply diversity (%)", fontsize=10, y=.02)
    fig.legend(handles=[Patch(color=SOURCE_COLORS[k], label=label) for k, label in sources.items()],
               loc="upper center", ncol=5, frameon=False, fontsize=9)
    fig.tight_layout(rect=(0, .03, 1, .92))
    save(fig, out / "diversity")


def wind_records(root, out):
    """Figure S1.1. Observed wind speeds and fitted Weibull densities in four months."""
    grid = np.linspace(.01, 24, 500)
    fig, axes = plt.subplots(3, 4, figsize=(8.2, 5.8), sharey="row", sharex=True)
    for i, (code, name) in enumerate(SITES.items()):
        cfg = load_site(code.lower())
        fit = pd.read_csv(root / "premiums" / cfg.site_id / "stage1/weibull_parameters_summary.csv")
        for ax, m in zip(axes[i], (1, 4, 7, 10)):
            speeds, r = load_speeds_from_eccc_csv(cfg.wind_months_dir / f"{MONTH_ABBR[m]}.csv"), fit.iloc[m - 1]
            assert r.Month.lower().startswith(MONTH_ABBR[m])
            np.testing.assert_allclose([(speeds == 0).mean(), speeds.max()], [r["Calm Fraction"], r["Observed Max Speed (m/s)"]])
            ax.hist(speeds[speeds > 0], bins=np.arange(25), density=True, facecolor="#c2d1e2", edgecolor="#8aa2be", lw=.5, label="Observed positive wind speeds")
            ax.plot(grid, (r.k / r.c) * (grid / r.c) ** (r.k - 1) * np.exp(-(grid / r.c) ** r.k), color="#294e80", label="Weibull density")
            ax.text(.95, .94, f"Calm hours\n{100 * r['Calm Fraction']:.1f}%", va="top", ha="right", transform=ax.transAxes, fontsize=8)
            if i == 0:
                ax.set_title(r.Month, fontsize=11)
        axes[i, 0].set_ylabel(name)
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="upper center", ncol=2, frameon=False)
    fig.supylabel("Probability density (s/m)", fontsize=10)
    fig.supxlabel("Wind speed (m/s)", fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, .95))
    save(fig, out / "combined_wind")


def wind_fit(out):
    """Figure S2.1. Power coefficient fit against the NREL reference turbines, with its error by rating."""
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.35,2.72))
    ratings = [2.3,4,5.5,7]
    v = np.linspace(wind_model.V_CUT_IN, wind_model.V_RATED, 401)
    errors=[]
    for i,p in enumerate(ratings):
        f = REPO_ROOT / f"data/nrel_turbines/{p}MW_nrel.csv"
        csv = np.loadtxt(f, delimiter=",",skiprows=1)
        values = csv[(csv[:,0]>=wind_model.V_CUT_IN)&(csv[:,0]<=wind_model.V_RATED)]
        vel,cp = values[:,0],values[:,2]
        a.plot(v,wind_model.calc_cp(v,p*1000),lw=1.1,color=BLUE,label="Fitted" if i==0 else None)
        a.scatter(vel,cp,s=11,facecolors='none',edgecolors=OCHRE,lw=.65,label="NREL" if i==0 else None,zorder=3)
        errors.append(np.sqrt(np.mean((cp-wind_model.calc_cp(vel,p*1000))**2)))
    a.set_xlabel("Wind speed (m/s)")
    a.set_ylabel("Power coefficient")
    a.set_xticks([3.25,5,6.5,8,9.75],["3.25","5","6.5","8","9.75"])
    a.legend(frameon=False,loc="lower right",fontsize=9)
    b.axvspan(.75,2.3,color=OCHRE,alpha=.11,lw=0)
    b.text(1.52,.55,"Extrapolation",rotation=90,ha='center',va="center",color=OCHRE,fontsize=9)
    b.scatter(ratings,np.array(errors)*1000,s=28,color=TEAL,zorder=3)
    b.set_xticks([.75]+ratings,["0.75","2.3","4","5.5","7"])
    b.set_xlabel("Turbine rating (MW)")
    b.set_ylabel(r"Fit RMSE ($\times 10^{-3}$)")
    b.set_ylim(0,1.08)
    for x in [a,b]: x.grid(axis="y",alpha=.24)
    fig.tight_layout(pad=.6, w_pad=1.3)
    fig.savefig(out / "wind_fit.pdf", bbox_inches="tight", pad_inches=.05, metadata={"CreationDate": None})
    plt.close(fig)


def convergence(root, out):
    """Figure S4.1. Hypervolume of the five two-stage searches with 3.6 million evaluations."""
    fig, axes = plt.subplots(1, 3, figsize=(7.7, 2.34), sharey=True)
    for ax, sid, name in zip(axes, CODES, SITES.values()):
        s = pd.read_csv(root / "benchmark" / sid / "convergence.csv").query("regime == 'evaluations' and method == 'two_stage'")
        a = s.pivot(index="generation", columns="seed", values="hv")
        assert a.shape[1] == 5 and a.index.max() == 12000 and a.notna().all().all()
        ax.fill_between(a.index, a.min(axis=1), a.max(axis=1), color=TEAL, alpha=.22)
        ax.plot(a.index, a.median(axis=1), color=TEAL, lw=1.8)
        ax.set_xscale("log")
        ax.set_xticks([1, 10, 100, 1000, 12000], labels=["1", "10", "100", "1k", "12k"])
        ax.minorticks_off()
        ax.set_title(name, fontsize=10)
        ax.grid(alpha=.24)
    axes[0].set_ylim(0, 1.04 * max(ax.dataLim.ymax for ax in axes))
    axes[0].set_ylabel("Hypervolume")
    fig.supxlabel("Generation (log scale)", fontsize=10, y=.01)
    fig.tight_layout(rect=(0, .06, 1, 1), pad=.5)
    save(fig, out / "convergence")


def costs(picks, comp, out):
    """Figure S5.1. Cumulative discounted cost of each selected system and of diesel-only supply."""
    style = {"font.family": "serif", "font.size": 9, "axes.labelcolor": "black", "text.color": "black", "axes.spines.top": True, "axes.spines.right": True, "axes.linewidth": .75}
    with plt.rc_context(style):
        fig, axes = plt.subplots(1, 3, figsize=(8.1, 3.16), sharex=True, sharey=True)
        for ax, code in zip(axes, SITES):
            q = pd.read_csv(comp / "systems" / code / "discounted_usd.csv")
            year = picks.loc[code, "payback_yr"]
            ax.plot(q.year, q.sol / 1e6, color="#0173B2", lw=1.65, label="Selected system")
            ax.plot(q.year, q.diesel / 1e6, color="#D62728", ls="--", lw=1.65, label="Diesel only")
            cost = np.interp(year, q.year, q.sol) / 1e6
            assert abs(cost - np.interp(year, q.year, q.diesel) / 1e6) < 1e-6
            ax.axvline(year, c="0.3", ls=":", lw=1)
            ax.plot(year, cost, "k*", ms=9, zorder=3, label="Break-even")
            ax.annotate(f"{year:.2f} yr", xy=(year, cost), xytext=(7, -22), textcoords="offset points", bbox=dict(fc="white", ec="0.45", lw=.6, pad=2.5), fontsize=9)
            ax.set(xlim=(-.4, 30.4), ylim=(0, 500), xticks=[0, 10, 20, 30], title=SITES[code])
            ax.minorticks_on()
            ax.tick_params(which="both", direction="in")
        axes[0].set_ylabel("Cumulative discounted cost\n(million 2024 USD)", fontsize=10)
        fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center", ncol=3, framealpha=1, fancybox=False, edgecolor="0.4")
        fig.supxlabel("Time (years)", x=.55, y=.015, fontsize=10)
        fig.subplots_adjust(wspace=.13, top=.76, bottom=.19)
        save(fig, out / "combined_cost")


def seasonal(balance, out):
    """Figure S5.2. Monthly supply measured at the load, with storage discharge counted only once."""
    sources = [("geo", "Geothermal", TECH_COLORS["geo"]), ("smr", "SMR", TECH_COLORS["nuclear"]),
               ("wind", "Wind", TECH_COLORS["wind"]), ("pv", "PV", TECH_COLORS["solar"]),
               ("battery", "Discharge", "#9272ab"), ("diesel", "Diesel", "#343434")]
    fig, axes = plt.subplots(1, 3, figsize=(9, 3.2), sharey=True)
    for ax, (code, name) in zip(axes, SITES.items()):
        q = balance[balance.site == code].sort_values("month")
        np.testing.assert_array_equal(q.month, np.arange(1, 13))
        total = np.zeros(12)
        for field, label, color in sources:
            amount = q[field + "_gwh"].to_numpy()
            ax.bar(q.month, amount, bottom=total, color=color, label=label, width=.8)
            total += amount
        np.testing.assert_allclose(total, q.demand_gwh, atol=1e-8)
        ax.set(title=name, xticks=q.month, xticklabels=list("JFMAMJJASOND"), ylim=(0, 12))
        ax.tick_params(axis="x", labelsize=8)
        ax.grid(axis="y", alpha=.3)
    axes[0].set_ylabel("Supply to mine (GWh)")
    fig.legend(*axes[0].get_legend_handles_labels(), ncol=6, loc="upper center", frameon=False)
    fig.tight_layout(rect=(0, 0, 1, .9))
    save(fig, out / "seasonal_dispatch")


def stage1(root, case, site, name):
    return json.loads((root / "oat" / case / site / "stage1" / f"{name}.json").read_text())


def monthly(unit, key, total):
    values = {str(k).lower()[:3]: v for k, v in unit[key].items()}
    y = np.array([values[m.lower()[:3]] for m in MONTHS])
    np.testing.assert_allclose(y.sum(), unit[total], rtol=1e-6)
    return y


def wind_cases(root, units, out):
    """Figure S6.1. Monthly output of the lowest-LCOE turbine, and unit cost in every wind case."""
    cases = [("wind_boot_p05", "P05", BLUE), ("baseline", "Reference", INK), ("wind_boot_p95", "P95", OCHRE)]
    rows = [*cases[:2], cases[2], ("wind_weibull_justus", "Weibull", SLATE), ("wind_ice_class2", "Icing 2.75%", SLATE), ("wind_ice_class3", "Icing 7.5%", SLATE), ("wind_ice_class4", "Icing 17.5%", SLATE)]
    fig, axes = plt.subplots(2, 3, figsize=(10, 6), sharey="row")
    for j, (code, name) in enumerate(SITES.items()):
        for case, label, c in cases:
            u = stage1(root, case, code, "optimized_turbine")
            axes[0, j].plot(range(1, 13), monthly(u, "Monthly Energy (kWh)", "Annual Energy (kWh)") / 1e6, color=c, marker="o", ms=3, label=label)
        axes[0, j].set(title=name, xticks=[1, 4, 7, 10], xticklabels=["Jan", "Apr", "Jul", "Oct"])
        for k, (case, _, c) in enumerate(rows):
            v = units.loc[(code, case), "unit_wind_cents"]
            axes[1, j].barh(k, v, .6, color=c)
            axes[1, j].text(v, k, f" {v:.2f}", va="center", size=9)
        axes[1, j].set(yticks=range(len(rows)), yticklabels=[r[1] for r in rows], xlabel="Turbine LCOE (US ¢/kWh)")
        axes[1, j].margins(x=.2)
    axes[1, 0].invert_yaxis()
    axes[0, 0].set(ylabel="Output per turbine\n(GWh/month)", ylim=(0, None))
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="upper center", ncol=3, frameon=False)
    fig.tight_layout(rect=(0, 0, 1, .95))
    save(fig, out / "atlas_wind")


def solar_cases(root, units, resource, picks, out):
    """Figure S6.2. PV yield with and without snow, PV cost under ageing and snow, and diesel use of the selected PV system."""
    fig, axes = plt.subplots(2, 3, figsize=(10, 6))
    snow = [(0, "baseline"), (1, "solar_snow_1p0"), (6.5, "solar_snow_6p5"), (12, "solar_snow_12p0")]
    age = [(0, "baseline"), (.2, "solar_deg_0p2"), (.5, "solar_deg_0p5"), (1, "solar_deg_1p0")]
    for j, (code, name) in enumerate(SITES.items()):
        ax = axes[0, j]
        for case, label, c in (("baseline", "Reference", OCHRE), ("solar_snow_12p0", "12% snow loss", BLUE)):
            u = stage1(root, case, code, "unit_panel")
            ax.plot(range(1, 13), monthly(u, "Monthly Energy Output (kWh)", "Annual Energy Output (kWh)"), color=c, marker="o", ms=3, label=label)
        ax.set(title=name, xticks=[1, 4, 7, 10], xticklabels=["Jan", "Apr", "Jul", "Oct"], ylim=(0, 60))
        for ax, cases in zip(axes[1], (age, snow)):
            ax.plot([x for x, _ in cases], [units.loc[(code, k), "pv_cents"] for _, k in cases], color=COLORS[j], marker=MARKERS[j], label=name)
    axes[0, 0].set_ylabel("PV yield (kWh/m² per month)")
    axes[0, 0].legend(frameon=False, fontsize=8.5)
    axes[1, 0].set(xlabel="Annual degradation (%)", ylabel="PV LCOE (US ¢/kWh)")
    axes[1, 1].set(xlabel="Annual snow loss (%)")
    axes[1, 0].legend(frameon=False, fontsize=8.5)
    for j, code in enumerate(SITES):
        if picks.loc[code, "pv_km2"] > 0:
            axes[1, 2].plot([x for x, _ in snow], [resource.loc[(code, "reference" if k == "baseline" else k), "diesel_pct"] for _, k in snow], color=COLORS[j], marker=MARKERS[j], label=SITES[code])
    axes[1, 2].axhline(3, color=RED, ls="--", lw=1, label="3% limit")
    axes[1, 2].set(xlabel="Annual snow loss (%)", ylabel="Diesel share, fixed equipment (%)")
    axes[1, 2].legend(frameon=False, fontsize=8.5)
    for ax in axes.flat:
        ax.grid(alpha=.3)
    fig.tight_layout()
    save(fig, out / "atlas_solar")


def main(root, comp=RESULTS):
    out = comp / "figures"
    out.mkdir(parents=True, exist_ok=True)
    fronts = {c: pd.read_csv(comp / f"{c}_two_stage.csv") for c in SITES}
    picks = pd.read_csv(comp / "presented.csv").set_index("site", verify_integrity=True)
    units = pd.read_csv(comp / "scenario_units.csv").set_index(["site", "scenario"])
    cost, resource = (pd.read_csv(comp / f"presented_{n}.csv").set_index(["site", "scenario"]) for n in ("cost", "resource"))
    # Article
    site_fronts(fronts, picks, out)
    benchmark(pd.read_csv(comp / "benchmark_pairs.csv"), out)
    dispatch(comp, out)
    geothermal(units, out)
    finance(cost, picks, out)
    diversity(pd.read_csv(comp / "diversity.csv"), WEIGHTS[3], out)
    # Supplement
    wind_records(root, out)
    wind_fit(out)
    plot_burnup_figure(out / "burnup", formats=(".pdf",))
    convergence(root, out)
    costs(picks, comp, out)
    seasonal(pd.read_csv(comp / "seasonal_dispatch.csv"), out)
    wind_cases(root, units, out)
    solar_cases(root, units, resource, picks, out)
    print(*sorted(p.name for p in out.glob("*.pdf")), sep="\n")


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
