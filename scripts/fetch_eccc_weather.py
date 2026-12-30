#!/usr/bin/env python3
"""Fetch ECCC GeoMet hourly climate data and write monthly CSVs for CS1 and CS3.

Queries the ECCC GeoMet OGC API (`climate-hourly` collection) for:
  - CS1 (`cs1_ellesmere`): Climate ID `2401208` (`EUREKA CLIMATE` / `EUREKA A`), year `2024`
  - CS3 (`cs3_fort_smith`): Climate ID `2202201` (`FORT SMITH A`), year `2025`

CS2 (`cs2_mayo`, Climate ID `2100702`, 2024) is intentionally left untouched.
"""

from __future__ import annotations

import argparse
import csv
import io
import urllib.parse
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from mine_energy.config import REPO_ROOT
from mine_energy.economics import MONTH_ABBR

GEOMET_ENDPOINT = "https://api.weather.gc.ca/collections/climate-hourly/items"

ECCC_COLUMNS: list[str] = [
    "Longitude (x)",
    "Latitude (y)",
    "Station Name",
    "Climate ID",
    "Date/Time (LST)",
    "Year",
    "Month",
    "Day",
    "Time (LST)",
    "Flag",
    "Temp (°C)",
    "Temp Flag",
    "Dew Point Temp (°C)",
    "Dew Point Temp Flag",
    "Rel Hum (%)",
    "Rel Hum Flag",
    "Precip. Amount (mm)",
    "Precip. Amount Flag",
    "Wind Dir (10s deg)",
    "Wind Dir Flag",
    "Wind Spd (km/h)",
    "Wind Spd Flag",
    "Visibility (km)",
    "Visibility Flag",
    "Stn Press (kPa)",
    "Stn Press Flag",
    "Hmdx",
    "Hmdx Flag",
    "Wind Chill",
    "Wind Chill Flag",
    "Weather",
]

REQUIRED_VARS: tuple[str, ...] = ("Temp (°C)", "Wind Spd (km/h)", "Stn Press (kPa)")


@dataclass(frozen=True)
class WeatherTarget:
    site_id: str
    climate_id: str
    year: int
    label: str


TARGETS: dict[str, WeatherTarget] = {
    "cs1_ellesmere": WeatherTarget(
        site_id="cs1_ellesmere",
        climate_id="2401208",
        year=2024,
        label="EUREKA CLIMATE",
    ),
    "cs3_fort_smith": WeatherTarget(
        site_id="cs3_fort_smith",
        climate_id="2202201",
        year=2025,
        label="FORT SMITH A",
    ),
}


def fetch_geomet_csv(climate_id: str, year: int, limit: int = 10000) -> pd.DataFrame:
    """Download all hourly records for a station-year from ECCC GeoMet API."""
    frames: list[pd.DataFrame] = []
    offset = 0
    while True:
        params = urllib.parse.urlencode(
            {
                "CLIMATE_IDENTIFIER": climate_id,
                "LOCAL_YEAR": year,
                "limit": limit,
                "offset": offset,
                "f": "csv",
            }
        )
        url = f"{GEOMET_ENDPOINT}?{params}"
        with urllib.request.urlopen(url, timeout=60) as resp:
            raw = resp.read().decode("utf-8")
        if not raw.strip():
            break
        chunk = pd.read_csv(io.StringIO(raw), dtype=str, keep_default_na=False)
        if chunk.empty:
            break
        frames.append(chunk)
        if len(chunk) < limit:
            break
        offset += limit

    if not frames:
        raise RuntimeError(f"No records returned from GeoMet for {climate_id} ({year})")
    return pd.concat(frames, ignore_index=True)


def _format_eccc_year(raw_df: pd.DataFrame, climate_id: str, year: int) -> pd.DataFrame:
    """Map GeoMet columns onto the canonical 31-column ECCC CSV schema across the full calendar year."""
    df = raw_df.copy()
    df["_mo"] = df["LOCAL_MONTH"].astype(int)
    df["_dy"] = df["LOCAL_DAY"].astype(int)
    df["_hr"] = df["LOCAL_HOUR"].astype(int)
    df = df.sort_values(["_mo", "_dy", "_hr"]).drop_duplicates(subset=["_mo", "_dy", "_hr"], keep="first")

    # Station-level defaults for metadata columns on any missing calendar hours
    default_x = next((v for v in df["x"] if v != ""), "")
    default_y = next((v for v in df["y"] if v != ""), "")
    default_name = next((v for v in df["STATION_NAME"] if v != ""), "")

    # Full calendar hourly index for the target year (leap-year aware)
    cal = pd.date_range(f"{year:04d}-01-01 00:00", f"{year:04d}-12-31 23:00", freq="1h")
    cal_df = pd.DataFrame(
        {
            "_mo": cal.month,
            "_dy": cal.day,
            "_hr": cal.hour,
            "Date/Time (LST)": cal.strftime("%Y-%m-%d %H:00"),
            "Year": f"{year:04d}",
            "Month": cal.strftime("%m"),
            "Day": cal.strftime("%d"),
            "Time (LST)": cal.strftime("%H:00"),
        }
    )

    merged = cal_df.merge(df, on=["_mo", "_dy", "_hr"], how="left")

    def _col(name: str, default: str = "") -> pd.Series:
        if name not in merged.columns:
            return pd.Series([default] * len(merged), dtype=str)
        return merged[name].fillna(default).astype(str)

    out = pd.DataFrame(
        {
            "Longitude (x)": _col("x", default_x).replace("", default_x),
            "Latitude (y)": _col("y", default_y).replace("", default_y),
            "Station Name": _col("STATION_NAME", default_name).replace("", default_name),
            "Climate ID": _col("CLIMATE_IDENTIFIER", climate_id).replace("", climate_id),
            "Date/Time (LST)": merged["Date/Time (LST)"],
            "Year": merged["Year"],
            "Month": merged["Month"],
            "Day": merged["Day"],
            "Time (LST)": merged["Time (LST)"],
            "Flag": _col("FLAG", ""),
            "Temp (°C)": _col("TEMP", ""),
            "Temp Flag": _col("TEMP_FLAG", ""),
            "Dew Point Temp (°C)": _col("DEW_POINT_TEMP", ""),
            "Dew Point Temp Flag": _col("DEW_POINT_TEMP_FLAG", ""),
            "Rel Hum (%)": _col("RELATIVE_HUMIDITY", ""),
            "Rel Hum Flag": _col("RELATIVE_HUMIDITY_FLAG", ""),
            "Precip. Amount (mm)": _col("PRECIP_AMOUNT", ""),
            "Precip. Amount Flag": _col("PRECIP_AMOUNT_FLAG", ""),
            "Wind Dir (10s deg)": _col("WIND_DIRECTION", ""),
            "Wind Dir Flag": _col("WIND_DIRECTION_FLAG", ""),
            "Wind Spd (km/h)": _col("WIND_SPEED", ""),
            "Wind Spd Flag": _col("WIND_SPEED_FLAG", ""),
            "Visibility (km)": _col("VISIBILITY", ""),
            "Visibility Flag": _col("VISIBILITY_FLAG", ""),
            "Stn Press (kPa)": _col("STATION_PRESSURE", ""),
            "Stn Press Flag": _col("STATION_PRESSURE_FLAG", ""),
            "Hmdx": _col("HUMIDEX", ""),
            "Hmdx Flag": _col("HUMIDEX_FLAG", ""),
            "Wind Chill": _col("WINDCHILL", ""),
            "Wind Chill Flag": _col("WINDCHILL_FLAG", ""),
            "Weather": _col("WEATHER_ENG_DESC", ""),
        }
    )
    out["_mo"] = merged["_mo"]
    return out


def verify_completeness(formatted_df: pd.DataFrame, target: WeatherTarget, min_overall_pct: float = 99.0) -> dict[str, float]:
    """Verify completeness overall and across all 24 clock hours (0..23)."""
    metrics: dict[str, float] = {}
    hours = formatted_df["Time (LST)"].str.slice(0, 2).astype(int)
    n_total = len(formatted_df)

    for col in REQUIRED_VARS:
        vals = pd.to_numeric(formatted_df[col], errors="coerce")
        overall_pct = 100.0 * float(vals.notna().sum()) / float(n_total)
        per_hour = [100.0 * float(vals[hours == h].notna().mean()) for h in range(24)]
        min_hr_pct = min(per_hour)
        metrics[f"{col} overall_%"] = overall_pct
        metrics[f"{col} min_hour_%"] = min_hr_pct
        if overall_pct < min_overall_pct:
            raise AssertionError(
                f"{target.site_id} ({target.climate_id}, {target.year}) {col} overall completeness "
                f"{overall_pct:.2f}% < {min_overall_pct:.2f}%"
            )
        if min_hr_pct < 95.0:
            raise AssertionError(
                f"{target.site_id} ({target.climate_id}, {target.year}) {col} min clock-hour completeness "
                f"{min_hr_pct:.2f}% < 95.0%"
            )
    return metrics


def write_monthly_csvs(formatted_df: pd.DataFrame, out_dir: Path) -> None:
    """Write jan.csv .. dec.csv in canonical ECCC quoted-CSV format."""
    out_dir.mkdir(parents=True, exist_ok=True)
    for m_num in range(1, 13):
        abbr = MONTH_ABBR[m_num]
        sub = formatted_df[formatted_df["_mo"] == m_num][ECCC_COLUMNS]
        sub.to_csv(out_dir / f"{abbr}.csv", index=False, quoting=csv.QUOTE_ALL)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--site",
        default="all",
        choices=["all", "cs1_ellesmere", "cs3_fort_smith"],
        help="Which target site(s) to fetch (cs2_mayo is never modified).",
    )
    args = parser.parse_args()

    selected = list(TARGETS.values()) if args.site == "all" else [TARGETS[args.site]]
    for target in selected:
        print(f"[{target.site_id}] Fetching GeoMet {target.climate_id} ({target.year})...")
        raw_df = fetch_geomet_csv(target.climate_id, target.year)
        formatted = _format_eccc_year(raw_df, target.climate_id, target.year)
        metrics = verify_completeness(formatted, target)
        out_dir = REPO_ROOT / "sites" / target.site_id / "data" / "wind_months"
        write_monthly_csvs(formatted, out_dir)
        print(f"[{target.site_id}] Wrote 12 monthly CSVs to {out_dir} ({len(formatted)} rows total)")
        for k, v in metrics.items():
            print(f"    {k}: {v:.2f}%")


if __name__ == "__main__":
    main()
