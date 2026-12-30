"""First-stage component design. Each technology has its own module, re-exported here.

  - `stage1_wind.py`        : monthly Weibull fits and wind turbine designs
  - `stage1_wind_kernel.py` : compiled batch evaluation of turbine output
  - `stage1_solar.py`       : hourly plane-of-array irradiance, tilt and PV unit yield
  - `stage1_geothermal.py`  : geothermal wells with a binary organic Rankine cycle
"""

from __future__ import annotations

from mine_energy.optimization.stage1_geothermal import (
    GEOTHERMAL_SWING_LIMIT_PCT,
    GeothermalInfeasibleError,
    _GeoOptProblem,
    _seasonal_swing_pct,
    optimize_site_geothermal,
    optimize_available_geothermal,
)
from mine_energy.optimization.stage1_solar import evaluate_site_solar_unit
from mine_energy.optimization.stage1_wind import (
    _TurbineOptProblem,
    _WeibullFitProblem,
    fit_site_weibull,
    optimize_site_turbine,
)

__all__ = [
    "GEOTHERMAL_SWING_LIMIT_PCT",
    "GeothermalInfeasibleError",
    "_GeoOptProblem",
    "_TurbineOptProblem",
    "_WeibullFitProblem",
    "_seasonal_swing_pct",
    "evaluate_site_solar_unit",
    "fit_site_weibull",
    "optimize_available_geothermal",
    "optimize_site_geothermal",
    "optimize_site_turbine",
]
