"""Hourly ambient temperature aggregation and WMO/Cerlini/Wilks circular gap-filling.

Methodology & References:
  1. QC / completeness weights (WMO, 2018, Guide to Climatological Practices, WMO-No.100):
     relative threshold n_req = max(floor(alpha * max(n_h)), floor) using Wilks (2011)
     standard-error precision logic SE(xbar) ~ s / sqrt(n).
  2. Circular linear interpolation for short diurnal gaps (Cerlini et al., 2020,
     *Meteorological Applications*, "Quality control and gap-filling methods applied to
     hourly temperature").
  3. Short centered circular moving-average smoother (Wilks, 2011, *Statistical Methods
     in the Atmospheric Sciences*, 3rd ed.).
  4. Weighted mean-preserving bias correction (WMO-aligned climatological hygiene).
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

from mine_energy.economics import MONTH_ABBR

ALPHA_REL: float = 0.80
SMOOTH_WINDOW_H: int = 3
MIN_OBS_FLOOR: int = 20


def hourly_mean_from_eccc_csv(
    csv_path: Path,
    *,
    require_unflagged: bool = True,
    percentile: Optional[float] = 95.0,
) -> pd.DataFrame:
    """Aggregate an ECCC hourly weather CSV into 24-hour (0..23) mean temperature stats."""
    df = pd.read_csv(csv_path, dtype="unicode")
    col_temp = "Temp (°C)"
    col_flag = "Temp Flag"

    df[col_temp] = pd.to_numeric(df.get(col_temp), errors="coerce")

    dt_col = (
        "Date/Time (LST)"
        if "Date/Time (LST)" in df.columns
        else ("Date/Time" if "Date/Time" in df.columns else None)
    )
    if dt_col:
        dt = pd.to_datetime(df[dt_col], errors="coerce")
    else:
        time_col = "Time (LST)" if "Time (LST)" in df.columns else ("Time" if "Time" in df.columns else None)
        time_str = df[time_col].fillna("00:00").astype(str) if time_col else pd.Series(["00:00"] * len(df))
        dt = pd.to_datetime(
            df["Year"].astype(str)
            + "-"
            + df["Month"].astype(str).str.zfill(2)
            + "-"
            + df["Day"].astype(str).str.zfill(2)
            + " "
            + time_str,
            errors="coerce",
        )

    df["__hour"] = dt.dt.hour
    if require_unflagged and col_flag in df.columns:
        good = df[col_flag].isna() | (df[col_flag].astype(str).str.strip() == "")
        df = df[good]
    df = df.dropna(subset=[col_temp, "__hour"])

    g = df.groupby("__hour")
    out = pd.DataFrame({"hour": list(range(24))})
    out["clock"] = out["hour"].apply(lambda h: f"{int(h):02d}:00")
    out["temp_mean_c"] = out["hour"].map(g[col_temp].mean()).round(3)
    if percentile is not None:
        out[f"temp_p{int(percentile)}_c"] = out["hour"].map(g[col_temp].quantile(percentile / 100.0)).round(3)
    out["n_obs"] = out["hour"].map(g[col_temp].count()).fillna(0).astype(int)
    return out


def compute_reliability_weights(
    n_obs: np.ndarray,
    alpha: float = ALPHA_REL,
    floor: int = MIN_OBS_FLOOR,
) -> tuple[np.ndarray, int]:
    """WMO completeness reliability weights r_h = min(1, n_h / max(alpha*max(n_h), floor))."""
    n_safe = np.nan_to_num(np.asarray(n_obs, dtype=float), nan=0.0)
    n_max = float(np.nanmax(n_safe)) if n_safe.size else 0.0
    n_req = max(int(np.floor(alpha * n_max)), int(floor))
    r = np.clip(n_safe / max(n_req, 1), 0.0, 1.0).astype(float)
    return r, n_req


def circular_linear_interp_24(y_for_interp: np.ndarray) -> np.ndarray:
    """Periodic 24-hour linear interpolation enforcing 23 -> 0 continuity."""
    s = pd.Series(y_for_interp, dtype=float)
    n = len(s)
    if s.notna().sum() == 0:
        return np.zeros(n, dtype=float)
    s_ext = pd.concat([s.iloc[-n:], s, s.iloc[:n]], ignore_index=True)
    s_ext_i = s_ext.interpolate(method="linear", limit_direction="both")
    return s_ext_i.iloc[n : 2 * n].to_numpy(dtype=float)


def circular_moving_average(y: np.ndarray, window: int = SMOOTH_WINDOW_H) -> np.ndarray:
    """Short centered circular moving average smoother."""
    if window <= 1:
        return np.asarray(y, dtype=float).copy()
    if window % 2 == 0:
        raise ValueError("window must be odd")
    k = window // 2
    out = np.empty_like(y, dtype=float)
    for i in range(y.size):
        idx = [(i + j) % y.size for j in range(-k, k + 1)]
        out[i] = float(np.nanmean(y[idx]))
    return out


def weighted_mean_preserve(
    original_obs: np.ndarray,
    weights: np.ndarray,
    curve: np.ndarray,
) -> tuple[np.ndarray, float]:
    """Shift smoothed curve so its mean matches the reliability-weighted observed mean."""
    mask = np.isfinite(original_obs) & (weights > 0.0)
    if not np.any(mask):
        return curve.copy(), 0.0
    mu_obs_w = float(np.sum(weights[mask] * original_obs[mask]) / np.sum(weights[mask]))
    delta = mu_obs_w - float(np.mean(curve))
    return curve + delta, delta


def fill_hourly_temperature_df(
    df: pd.DataFrame,
    *,
    alpha: float = ALPHA_REL,
    floor: int = MIN_OBS_FLOOR,
    smooth_window: int = SMOOTH_WINDOW_H,
) -> pd.DataFrame:
    """Apply WMO reliability weighting, circular interpolation, smoothing, and bias correction."""
    df = df.sort_values("hour").reset_index(drop=True)
    y_obs = df["temp_mean_c"].astype(float).to_numpy()
    n_obs = df["n_obs"].astype(float).to_numpy()

    r, n_req = compute_reliability_weights(n_obs, alpha=alpha, floor=floor)

    y_for_interp = y_obs.copy()
    y_for_interp[n_obs < n_req] = np.nan
    # Fallback: if every hour is below n_req (sparse winter months), interpolate over all finite obs
    if np.isfinite(y_for_interp).sum() < 2:
        y_for_interp = y_obs.copy()
    y_interp = circular_linear_interp_24(y_for_interp)

    y_soft = np.where(np.isfinite(y_obs), r * y_obs + (1.0 - r) * y_interp, y_interp)
    y_smooth = circular_moving_average(y_soft, window=smooth_window)
    y_final, mean_shift = weighted_mean_preserve(y_obs, r, y_smooth)

    out = df[["hour", "temp_mean_c", "n_obs"]].copy()
    out["temp_mean_c"] = y_final
    out["reliability_r"] = r
    out["mean_bias_correction"] = mean_shift
    out["min_obs_required"] = n_req
    out["low_support_flag"] = n_obs < n_req
    return out


def build_site_temperature_profiles(
    raw_monthly_dir: Path,
    out_temp_dir: Path,
    *,
    require_unflagged: bool = True,
) -> pd.DataFrame:
    """Build all 12 {mon}_hourly_mean_filled.csv files and monthly_mean_temp.csv from ECCC CSVs.

    Expects raw monthly ECCC files named `{mon}.csv` (jan.csv .. dec.csv) in `raw_monthly_dir`.
    Returns the 12-row `monthly_mean_temp` DataFrame.
    """
    out_temp_dir.mkdir(parents=True, exist_ok=True)
    month_means: list[tuple[int, float]] = []

    for month_num in range(1, 13):
        mon = MONTH_ABBR[month_num]
        raw_path = raw_monthly_dir / f"{mon}.csv"
        if not raw_path.is_file():
            raise FileNotFoundError(f"Missing monthly weather CSV: {raw_path}")
        hourly = hourly_mean_from_eccc_csv(raw_path, require_unflagged=require_unflagged, percentile=None)
        filled = fill_hourly_temperature_df(hourly)
        filled.to_csv(out_temp_dir / f"{mon}_hourly_mean_filled.csv", index=False)
        month_means.append((month_num, float(filled["temp_mean_c"].mean())))

    summary = pd.DataFrame(month_means, columns=["month", "mean_temp_c"])
    summary.to_csv(out_temp_dir / "monthly_mean_temp.csv", index=False)
    return summary
