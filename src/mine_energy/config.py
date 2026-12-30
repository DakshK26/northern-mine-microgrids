"""Site configuration dataclasses and canonical repository path resolution."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

# Repository root is two levels above src/mine_energy/config.py
REPO_ROOT: Path = Path(__file__).resolve().parents[2]
SHARED_DATA_DIR: Path = REPO_ROOT / "data"
SITES_DIR: Path = REPO_ROOT / "sites"
SITE_IDS: tuple[str, ...] = ("cs1_ellesmere", "cs2_mayo", "cs3_fort_smith")


@dataclass(frozen=True)
class DemandConfig:
    mine_reference: str
    annual_diesel_litres: float
    diesel_kwh_per_litre: float = 10.6
    generator_efficiency: float = 0.39
    diesel_price_usd_per_litre: float = 1.13
    load_profile_path: str | None = "data/victor_mine_hourly_load.csv"
    peak_demand_kw: float | None = 15970.0
    annual_demand_kwh: float | None = 119_729_980.0


@dataclass(frozen=True)
class WindSiteConfig:
    station_name: str
    climate_id: str
    anemometer_height_m: float = 10.0  # Standard ECCC/WMO anemometer height AGL
    min_ground_clearance_m: float = 15.0  # Minimum blade tip ground clearance


@dataclass(frozen=True)
class SolarSiteConfig:
    data_format: str  # "cweeds" (kJ/m2, YYYYMMDDHH) or "nasa_power" (Wh/m2, MO/ALLSKY_SFC_SW_DWN)
    skiprows: int = 0
    file_glob: str = "*.csv"
    lst_utc_offset_hours: float = -7.0


@dataclass(frozen=True)
class GeothermalSiteConfig:
    depths_m: tuple[float, ...]
    temperatures_c: tuple[float, ...]
    krr_alpha: float
    krr_gamma: float
    krr_n_constraints: int
    surface_temp_c: float  # Mean surface temp for linear extrapolation below 3500 m
    gradient_c_per_km: float
    rock_conductivity_w_mk: float
    fluid_density_kg_m3: float
    sg_reservoir: float
    sg_column: float
    brine_rho_planning_kg_m3: float
    static_lift_m: float | None = None  # None -> dynamic hydrostatic balance (CS1); float -> fixed (CS2/CS3)
    n_wells: int = 2  # Production + injection doublet
    silica_water_activity: float = 1.0


@dataclass(frozen=True)
class SiteConfig:
    site_id: str
    short_code: str  # "CS1", "CS2", "CS3"
    display_name: str
    latitude: float
    longitude: float
    color: str
    demand: DemandConfig
    wind: WindSiteConfig
    solar: SolarSiteConfig
    geothermal: GeothermalSiteConfig
    site_dir: Path = field(repr=False)
    sources: dict[str, str] = field(default_factory=dict, repr=False)
    stage1_dir_override: Path | None = field(default=None, repr=False)
    cur_sim_dir_override: Path | None = field(default=None, repr=False)

    @property
    def data_dir(self) -> Path:
        return self.site_dir / "data"

    @property
    def wind_months_dir(self) -> Path:
        return self.data_dir / "wind_months"

    @property
    def solar_ghi_dir(self) -> Path:
        return self.data_dir / "solar_ghi"

    @property
    def temp_data_dir(self) -> Path:
        return self.data_dir / "temp_data"

    @property
    def outputs_dir(self) -> Path:
        return self.site_dir / "outputs"

    @property
    def stage1_dir(self) -> Path:
        return self.stage1_dir_override if self.stage1_dir_override is not None else (self.outputs_dir / "stage1")

    @property
    def cur_sim_dir(self) -> Path:
        return self.cur_sim_dir_override if self.cur_sim_dir_override is not None else (self.outputs_dir / "cur_sim")


def _resolve_site_dir(site_id: str, sites_root: Path | None = None) -> Path:
    root = sites_root or SITES_DIR
    aliases = {
        "cs1": "cs1_ellesmere",
        "ellesmere": "cs1_ellesmere",
        "cs2": "cs2_mayo",
        "mayo": "cs2_mayo",
        "cs3": "cs3_fort_smith",
        "fort_smith": "cs3_fort_smith",
    }
    canonical = aliases.get(site_id.lower(), site_id)
    site_dir = root / canonical
    if not site_dir.is_dir():
        raise FileNotFoundError(f"Unknown site '{site_id}'. Expected directory: {site_dir}")
    return site_dir


def load_site(site_id: str, sites_root: Path | None = None) -> SiteConfig:
    """Load a SiteConfig from sites/<site_id>/config.json."""
    site_dir = _resolve_site_dir(site_id, sites_root=sites_root)
    cfg_path = site_dir / "config.json"
    raw: dict[str, Any] = json.loads(cfg_path.read_text(encoding="utf-8"))

    geo = raw["geothermal"]
    return SiteConfig(
        site_id=raw["site_id"],
        short_code=raw["short_code"],
        display_name=raw["display_name"],
        latitude=float(raw["latitude"]),
        longitude=float(raw["longitude"]),
        color=raw["color"],
        demand=DemandConfig(**raw["demand"]),
        wind=WindSiteConfig(**raw["wind"]),
        solar=SolarSiteConfig(**raw["solar"]),
        geothermal=GeothermalSiteConfig(
            depths_m=tuple(float(v) for v in geo["depths_m"]),
            temperatures_c=tuple(float(v) for v in geo["temperatures_c"]),
            krr_alpha=float(geo["krr_alpha"]),
            krr_gamma=float(geo["krr_gamma"]),
            krr_n_constraints=int(geo.get("krr_n_constraints", 400)),
            surface_temp_c=float(geo["surface_temp_c"]),
            gradient_c_per_km=float(geo["gradient_c_per_km"]),
            rock_conductivity_w_mk=float(geo["rock_conductivity_w_mk"]),
            fluid_density_kg_m3=float(geo["fluid_density_kg_m3"]),
            sg_reservoir=float(geo["sg_reservoir"]),
            sg_column=float(geo["sg_column"]),
            brine_rho_planning_kg_m3=float(geo["brine_rho_planning_kg_m3"]),
            static_lift_m=None if geo.get("static_lift_m") is None else float(geo["static_lift_m"]),
            n_wells=int(geo.get("n_wells", 2)),
            silica_water_activity=float(geo.get("silica_water_activity", 1.0)),
        ),
        site_dir=site_dir,
        sources={str(k): str(v) for k, v in raw.get("sources", {}).items()},
    )
