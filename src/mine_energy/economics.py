"""Shared economic, calendar, and mine-demand utilities."""

from __future__ import annotations

import csv
from collections.abc import Sequence
from pathlib import Path

import numpy as np

# ---------------------------------------------------------------------------
# Calendar Constants (non-leap year)
# ---------------------------------------------------------------------------

DAYS_IN_MONTH: dict[str, int] = {
    "January": 31,
    "February": 28,
    "March": 31,
    "April": 30,
    "May": 31,
    "June": 30,
    "July": 31,
    "August": 31,
    "September": 30,
    "October": 31,
    "November": 30,
    "December": 31,
}

MONTHS_ORDERED: tuple[str, ...] = (
    "January",
    "February",
    "March",
    "April",
    "May",
    "June",
    "July",
    "August",
    "September",
    "October",
    "November",
    "December",
)

MONTH_ABBR: dict[int, str] = {
    1: "jan",
    2: "feb",
    3: "mar",
    4: "apr",
    5: "may",
    6: "jun",
    7: "jul",
    8: "aug",
    9: "sep",
    10: "oct",
    11: "nov",
    12: "dec",
}

DAYS_ARRAY: np.ndarray = np.array([DAYS_IN_MONTH[m] for m in MONTHS_ORDERED], dtype=float)
HOURS_ARRAY: np.ndarray = DAYS_ARRAY * 24.0

# ---------------------------------------------------------------------------
# Shared Project Financial Defaults (single source of truth)
# ---------------------------------------------------------------------------

# Real discount rate: 7.18% mining-industry average (NI 43-101 / SEDAR real WACC basis)
# Source: Ovalle (2020), MassMin 2020, https://doi.org/10.36487/ACG_repo/2063_76
DEFAULT_DISCOUNT_RATE: float = 0.0718
DEFAULT_LIFETIME_YEARS: int = 30
# Real-dollar escalation = 0% (Fisher-equation consistency with constant 2024 USD cash flows
# and real `DEFAULT_DISCOUNT_RATE`, per Short et al. 1995 NREL/TP-462-5173, ensuring
# PV_total == LCOE * AEP / CRF across LCOE, PV trajectories, and discounted payback).
DEFAULT_ESCALATION_RATE: float = 0.0


# ---------------------------------------------------------------------------
# LCOE & Capital Recovery Factor
# Adapted from NREL LCOE documentation:
#   https://www.nrel.gov/analysis/tech-lcoe-documentation
# ---------------------------------------------------------------------------


def crf(discount_rate: float = DEFAULT_DISCOUNT_RATE, lifetime: int = DEFAULT_LIFETIME_YEARS) -> float:
    """Capital Recovery Factor: r(1+r)^n / ((1+r)^n - 1)."""
    if lifetime <= 0:
        raise ValueError(f"lifetime must be positive, got {lifetime}")
    if discount_rate == 0.0:
        return 1.0 / float(lifetime)
    factor = (1.0 + discount_rate) ** lifetime
    return float(discount_rate * factor / (factor - 1.0))


def calculate_lcoe(
    capex: float,
    annual_o_and_m: float,
    annual_generation: float,
    discount_rate: float = DEFAULT_DISCOUNT_RATE,
    lifetime: int = DEFAULT_LIFETIME_YEARS,
) -> float:
    """Calculate annualized LCOE in USD/kWh."""
    if annual_generation <= 0.0:
        return float("inf")
    annualized_capex = float(capex) * crf(discount_rate=discount_rate, lifetime=lifetime)
    return float((annualized_capex + float(annual_o_and_m)) / float(annual_generation))


# ---------------------------------------------------------------------------
# Mine Electricity Demand Scaling & Hourly Load Profile
# Sources:
#   - Victor Mine hourly electricity demand (119,729.98 MWh/yr, 15.97 MW peak):
#     Romero (2016), Appendix A2, Table A2-1 (printed pp. 347-354; PDF pp. 372-379),
#     https://laurentian.scholaris.ca/items/4df6ec6a-9ec9-4a94-993c-b0d9ab0250a2
#     (transcribed to data/victor_mine_hourly_load.csv)
#   - Diavik historical 50M L/yr diesel benchmark: Arctic Council ACAP
#     https://arctic-council.org/about/working-groups/acap/home/projects/arctic-black-carbon-case-studies-platform/diavik-wind-farm-yellow-knife-canada
#   - Diesel energy density (10.6 kWh/L): NSW DPI
#     https://www.dpi.nsw.gov.au/__data/assets/pdf_file/0011/665660/comparing-running-costs-of-diesel-lpg-and-electrical-pumpsets.pdf
#   - Average mine diesel genset efficiency (39%):
#     https://www.sciencedirect.com/science/article/pii/S0306261923004002
# ---------------------------------------------------------------------------


_DEFAULT_VICTOR_LOAD_CSV: Path = Path(__file__).resolve().parents[2] / "data" / "victor_mine_hourly_load.csv"


def load_hourly_mine_load_kw(csv_path: Path | str | None = None) -> np.ndarray:
    """Load 288-row monthly diurnal CSV and tile into a contiguous (8760,) kW array."""
    if csv_path is None:
        path = _DEFAULT_VICTOR_LOAD_CSV
    else:
        path = Path(csv_path)
        if not path.is_file():
            candidate = Path(__file__).resolve().parents[2] / path
            if candidate.is_file():
                path = candidate
    if not path.is_file():
        raise FileNotFoundError(f"Hourly mine load CSV not found: {path}")

    grid = np.full((12, 24), np.nan, dtype=np.float64)
    with path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        n_rows = 0
        for row in reader:
            m_idx = int(row["month_num"]) - 1
            h_idx = int(row["hour_idx"])
            grid[m_idx, h_idx] = float(row["load_kw"])
            n_rows += 1

    if n_rows != 288 or np.any(np.isnan(grid)):
        raise ValueError(f"Expected complete 12x24 (288-row) hourly load table in {path}, got {n_rows} rows")

    chunks = [np.tile(grid[m_idx], DAYS_IN_MONTH[m_name]) for m_idx, m_name in enumerate(MONTHS_ORDERED)]
    out = np.concatenate(chunks).astype(np.float64)
    if out.shape != (8760,):
        raise ValueError(f"Expected 8760 hourly load points, got {out.shape}")
    return out


def monthly_mine_consumption_from_hourly(load_kw_hr: np.ndarray) -> np.ndarray:
    """Aggregate an 8,760-hour load array (kW) into (12,) monthly demand in kWh."""
    arr = np.asarray(load_kw_hr, dtype=np.float64)
    if arr.shape != (8760,):
        raise ValueError(f"Expected (8760,) hourly load array, got {arr.shape}")
    out = np.empty(12, dtype=np.float64)
    offset = 0
    for m_idx, hrs in enumerate(HOURS_ARRAY.astype(int)):
        out[m_idx] = float(np.sum(arr[offset : offset + hrs]))
        offset += hrs
    return out


def monthly_mine_consumption(
    diesel_used: float,
    diesel_prod: float = 10.6,
    generator_eff: float = 0.39,
) -> dict[str, float]:
    """Return day-weighted monthly mine electricity demand in GWh/month."""
    annual_gwh = (diesel_used * diesel_prod * generator_eff) / 1e6
    total_days = float(sum(DAYS_IN_MONTH.values()))
    return {m: annual_gwh * (DAYS_IN_MONTH[m] / total_days) for m in MONTHS_ORDERED}


def eq_kw_from_monthly_dict(monthly_kwh: dict[str, float]) -> float:
    """Return peak monthly average power (kW) across 12 months."""
    max_kw = 0.0
    for month, kwh in monthly_kwh.items():
        hours = DAYS_IN_MONTH[month] * 24.0
        kw = float(kwh) / hours
        if kw > max_kw:
            max_kw = kw
    return max_kw


# ---------------------------------------------------------------------------
# Present-Value Cost Trajectories & Discounted Payback
# ---------------------------------------------------------------------------


def pv_cumulative_cost_curve(
    years: int,
    capex0: float,
    annual_cost0: float,
    *,
    escalation: float = DEFAULT_ESCALATION_RATE,
    discount: float = DEFAULT_DISCOUNT_RATE,
    timed_events: Sequence[tuple[float, float]] | None = None,
) -> np.ndarray:
    """Cumulative present-value total cost from year 0..years.

    Parameters
    ----------
    capex0:
        Upfront Year-0 capital expenditure (USD).
    annual_cost0:
        Recurring annual O&M + fuel cost (USD/yr).
    timed_events:
        Optional sequence of ``(t_yr, amount_usd)`` future capital events (e.g., Year-16
        BESS pack replacements or 25,000-hr diesel major overhauls at ``t_yr > 0``).
        Each event with ``(y - 1) < t_yr <= y`` is discounted by ``(1 + discount) ** (-t_yr)``
        and accumulated at integer year ``y``.
    """
    events = tuple((float(t_ev), float(amt)) for t_ev, amt in (timed_events or ()))
    cum = np.zeros(years + 1, dtype=float)
    cum[0] = float(capex0)
    for y in range(1, years + 1):
        nominal_y = annual_cost0 * ((1.0 + escalation) ** (y - 1))
        ev_pv = sum(
            amt / ((1.0 + discount) ** t_ev)
            for t_ev, amt in events
            if (y - 1) < t_ev <= y
        )
        cum[y] = cum[y - 1] + nominal_y / ((1.0 + discount) ** y) + ev_pv
    return cum


def discounted_payback_year(
    capex_renewable: float,
    capex_diesel: float,
    annual_om_renewable: float,
    annual_om_diesel: float,
    *,
    r: float = DEFAULT_DISCOUNT_RATE,
    lifetime: int = DEFAULT_LIFETIME_YEARS,
    g_baseline: float = DEFAULT_ESCALATION_RATE,
    g_new: float = DEFAULT_ESCALATION_RATE,
    timed_events_new: Sequence[tuple[float, float]] | None = None,
    timed_events_baseline: Sequence[tuple[float, float]] | None = None,
) -> float:
    """Permanent fractional discounted payback year (last crossing into nonnegative cumulative PV savings).

    Accounts for timed replacements/overhauls (e.g., Year-16 LFP pack replacement): if terminal
    cumulative PV savings at `lifetime` are negative, returns ``inf``; if nonnegative at every
    year ``0..lifetime``, returns ``0.0``; otherwise interpolates the crossing after the last
    negative cumulative-savings year.
    """
    pv_new = pv_cumulative_cost_curve(
        lifetime,
        capex_renewable,
        annual_om_renewable,
        escalation=g_new,
        discount=r,
        timed_events=timed_events_new,
    )
    pv_base = pv_cumulative_cost_curve(
        lifetime,
        capex_diesel,
        annual_om_diesel,
        escalation=g_baseline,
        discount=r,
        timed_events=timed_events_baseline,
    )
    diff = pv_base - pv_new  # cumulative PV savings (> 0 => renewable cheaper than baseline)
    if float(diff[-1]) < 0.0:
        return float("inf")
    neg_idx = np.flatnonzero(diff < 0.0)
    if neg_idx.size == 0:
        return 0.0
    last_neg = int(neg_idx[-1])
    if last_neg >= lifetime:
        return float("inf")
    d0 = float(diff[last_neg])
    d1 = float(diff[last_neg + 1])
    step = d1 - d0
    if step <= 0.0:
        return float(last_neg + 1)
    frac = float(np.clip(-d0 / step, 0.0, 1.0))
    return float(last_neg + frac)
