"""Discharge burnup vs. campaign length figure generator (Fig. S2.2, after Xu 2003).

Sources:
- Burnup & campaign-length model (Xu 2003):
  https://core.ac.uk/download/pdf/4384578.pdf
"""

from __future__ import annotations

import math
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def b_cycle(t_c_months: np.ndarray, specific_power_kw_kg: float = 36.8, capacity_factor: float = 0.87) -> np.ndarray:
    """Single-batch discharge burnup (MWd/kgIHM) vs. campaign length (months)."""
    return (30.44e-3) * specific_power_kw_kg * capacity_factor * t_c_months


def b_single_batch(enrich_pct: float) -> float:
    """Single-batch discharge burnup (MWd/kgIHM) as a function of U-235 enrichment (%)."""
    return (64.6 * math.sqrt(enrich_pct + 13.4)) - 240.4


def b_enrich(enrich_pct: float, n_batches: np.ndarray) -> np.ndarray:
    """n-batch discharge burnup (MWd/kgIHM) for enrichment (%)."""
    return b_single_batch(enrich_pct) * ((2.0 * n_batches) / (n_batches + 1.0))


def enrich_t_c(
    enrich_pct: float,
    n_batches: np.ndarray,
    specific_power_kw_kg: float = 36.8,
    capacity_factor: float = 0.87,
) -> np.ndarray:
    """Campaign length (months) corresponding to n-batch refueling at enrichment (%)."""
    return (2.0 * b_single_batch(enrich_pct)) / ((30.44e-3) * specific_power_kw_kg * capacity_factor * (n_batches + 1.0))


def plot_burnup_figure(out_stem: Path, formats: tuple[str, ...] = (".pdf",)) -> list[Path]:
    """Burnup against campaign length for one to five fuel batches, with the 5% enrichment limit."""
    t_c = np.linspace(0, 72, 73)
    n = np.linspace(1, 180, 2000)

    out_stem.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(5.5, 4), dpi=300)
    for batches in range(1, 6):
        ax.plot(t_c, batches * b_cycle(t_c), label=f"n = {batches}")
    for batches, months in ((3, 18), (1, 36)):
        burnup = batches * float(b_cycle(np.array(months)))
        ax.scatter(months, burnup, zorder=3, label=f"{burnup:.0f} MWd/kg, {months} months")
    ax.plot(enrich_t_c(5.0, n), b_enrich(5.0, n), "--", label="5% enrichment")
    ax.set_ylabel("Discharge Burnup (MWd/kg)")
    ax.set_xlabel("Refuel cycle length (months)")
    ax.set_ylim(0, 250)
    ax.set_xlim(0, 70)
    ax.grid(True)
    ax.legend()
    fig.tight_layout()

    saved: list[Path] = []
    for ext in formats:
        p = out_stem.with_suffix(ext)
        fig.savefig(p, bbox_inches="tight", metadata={"CreationDate": None} if ext == ".pdf" else None)
        saved.append(p)
    plt.close(fig)
    return saved
