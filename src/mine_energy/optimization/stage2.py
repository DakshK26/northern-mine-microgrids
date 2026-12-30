"""Stage 2 system-level NSGA-II multi-objective microgrid optimization.

Formulation (`IdealMix`):
  - Decision variables `X` (4): `[n_turbines (int), pv_km2 (float), n_geoplants (int), smr_MW (5 MWe modules)]`
    for one turbine and one plant design. `HardwareMenu` adds the choice of designs from Stage 1 and,
    by default, up to two turbine and two plant types with their own counts. `free_storage`, the default in
    `run_nsga2`, adds battery power (MW) and nameplate duration (h) as the last two variables.
  - Objectives `F` (3, minimized): `[LCOE ($/kWh), Emissions Intensity (g CO2e/kWh), Social Disagreement (%)]`
  - Constraints `G` (3, `<= 0`):
      - `g1`: System LCOE <= baseline diesel LCOE (optional via `enforce_diesel_ceiling`)
      - `g2`: Non-zero clean generation (`1.0 - clean_ann <= 0`)
      - `g3`: Residual diesel backup fraction <= `max_diesel_backup_frac` (optional)

Related modules:
  - `stage2_bundle.py`: `Stage1Bundle` JSON loader, `IntegerColumnsRepair`, `_BestSoFarCallback`
  - `stage2_kernel.py`: Compiled `@njit(parallel=True)` `prange` batch kernel for fast NSGA-II
  - `stage2_io.py`    : MCDM selection (`0.7 / 0.1 / 0.2`), and CSV writers

Primary Sources & Key Modeling Conventions:
  - NSGA-II algorithm & operators (LHS, SBX, PM): Deb et al. (2002), IEEE Trans. Evol. Comput.
  - Chronological 8,760-h rule-based dispatch + residual backup diesel inside MOEA sizing:
    Beck et al. (2016) https://doi.org/10.1016/j.apenergy.2016.04.050;
    Ogunjuyigbe et al. (2016) https://doi.org/10.1016/j.apenergy.2016.03.051;
    Quitoras et al. (2020) https://doi.org/10.1016/j.apenergy.2020.115017;
    Petrelli et al. (2021) https://doi.org/10.1016/j.apenergy.2021.117283
  - LFP BESS, freely sized or by the 6-h residual-peak rule (2024 CPI, Year-16 discounted replacement, 8,000 cycles @ 60% DoD):
    PNNL-33283 https://www.osti.gov/servlets/purl/1975554;
    Pack LCA 90 kg CO2e/kWh: Peiseler et al. (2024) https://doi.org/10.1038/s41467-024-54634-y
    + Glans et al. (2026) https://doi.org/10.1016/j.resconrec.2026.109203
  - SMR thermal efficiency (25%, day-weighted months), discrete 5 MWe modules,
    Table D-2 2018 CAD Median CAPEX/FOM/VOM, WNA 5% LEU fuel, Warner & Heath (2012)
    harmonized median LCA, diesel LCOE (`lifetime`, `discount_rate`), and social
    acceptance polling weights: see `mine_energy.models.{nuclear,diesel,social}`.
"""

from __future__ import annotations

import copy
import csv
import dataclasses
import json
import math
from pathlib import Path
from typing import Any

import numba
import numpy as np
from pymoo.algorithms.moo.nsga2 import NSGA2
from pymoo.core.problem import Problem
from pymoo.operators.crossover.sbx import SBX
from pymoo.operators.mutation.pm import PM
from pymoo.operators.sampling.lhs import LHS
from pymoo.optimize import minimize
from pymoo.termination import get_termination
from pymoo.util.nds.non_dominated_sorting import NonDominatedSorting

from mine_energy.config import SiteConfig
from mine_energy.economics import (
    DEFAULT_DISCOUNT_RATE,
    DEFAULT_LIFETIME_YEARS,
    MONTHS_ORDERED,
    calculate_lcoe,
    crf,
    eq_kw_from_monthly_dict,
    load_hourly_mine_load_kw,
    monthly_mine_consumption,
    monthly_mine_consumption_from_hourly,
)
from mine_energy.models import diesel as diesel_mod
from mine_energy.models import dispatch as dispatch_mod
from mine_energy.models import geothermal_constants as geo_constants
from mine_energy.models import lithium as lithium_mod
from mine_energy.models import nuclear as nuclear_mod
from mine_energy.models import social as social_mod
from mine_energy.optimization.stage2_bundle import (
    IntegerColumnsRepair,
    Stage1Bundle,
    _BestSoFarCallback,
)
from mine_energy.optimization.stage2_io import (
    DEFAULT_MCDM_SELECTOR,
    DEFAULT_MCDM_WEIGHTS,
    save_stage2_csvs,
    save_selected_trace,
    select_nd_index,
)
from mine_energy.optimization.stage2_kernel import evaluate_stage2_batch

__all__ = [
    "DEFAULT_MCDM_SELECTOR",
    "DEFAULT_MCDM_WEIGHTS",
    "IdealMix",
    "IntegerColumnsRepair",
    "Stage1Bundle",
    "run_nsga2",
    "save_stage2_csvs",
    "select_nd_index",
]


# ===========================================================================
# 1. Stage 2 Optimization Problem (`IdealMix`)
# ===========================================================================


class IdealMix(Problem):
    """System sizing for one turbine and one plant design, with three objectives and constraints.

    The battery is `X[4:6]` when present, else `storage` = (MW, h) when given, else the sizing rule.
    """

    def __init__(
        self,
        site: SiteConfig,
        bundle: Stage1Bundle,
        *,
        lifetime: int = DEFAULT_LIFETIME_YEARS,
        discount_rate: float = DEFAULT_DISCOUNT_RATE,
        xl: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.0),
        xu: tuple[float, float, float, float] | None = (100.0, 600.0, 15.0, 40.0),
        capex_multipliers: dict[str, float] | None = None,
        enforce_diesel_ceiling: bool = True,
        diesel_cost_multiple: float = 1.0,
        screen_emissions: bool = False,
        max_diesel_backup_frac: float | None = None,
        batt_duration_h: float | None = None,
        social_weights: dict[str, float] | None = None,
        use_hellmann: bool = False,
        hourly_wind_override: np.ndarray | None = None,
        hourly_dispatch: bool = True,
        hourly_profiles: dispatch_mod.HourlyUnitProfiles | None = None,
        stage1_dir: Path | None = None,
        smr_module_mw: float = nuclear_mod.SMR_MODULE_MW,
        om_multipliers: dict[str, float] | None = None,
        smr_min_frac: float = nuclear_mod.MIN_OUTPUT_FRACTION,
        free_storage: bool = False,
        storage: tuple[float, float] | None = None,
        **kwargs: Any,
    ) -> None:
        kwargs.pop("elementwise_runner", None)
        xu_eff = (100.0, 600.0, 15.0, 40.0) if xu is None else xu
        if free_storage:
            # A given smoothing duration fixes the duration and leaves the power free.
            hours = lithium_mod.FREE_DURATION_H if batt_duration_h is None else (
                (lithium_mod.smoothing_duration_hours(float(batt_duration_h)),) * 2)
            xl, xu_eff = ((*b[:4], p, h) for b, p, h in zip((xl, xu_eff), lithium_mod.FREE_POWER_MW, hours))
        super().__init__(
            n_var=4 + 2 * int(free_storage),
            n_obj=3,
            n_ieq_constr=3 + int(screen_emissions),  # g1: LCOE <= diesel LCOE, g2: clean_ann >= 1 kWh, g3: optional diesel backup frac
            xl=np.array(xl, dtype=float),
            xu=np.array(xu_eff, dtype=float),
            **kwargs,
        )
        self.site = site
        self.bundle = bundle
        self.lifetime = int(lifetime)
        self.discount_rate = float(discount_rate)
        self.capex_multipliers: dict[str, float] = {
            k: float(v) for k, v in (capex_multipliers or {}).items()
        }
        self.om_multipliers: dict[str, float] = {k: float(v) for k, v in (om_multipliers or {}).items()}
        self.smr_min_frac = float(smr_min_frac)
        self.free_storage = bool(free_storage)
        self.storage = storage
        self.screen_emissions = screen_emissions
        self.diesel_cost_multiple = diesel_cost_multiple
        self.enforce_diesel_ceiling = bool(enforce_diesel_ceiling)
        self.max_diesel_backup_frac = None if max_diesel_backup_frac is None else float(max_diesel_backup_frac)
        self.use_hellmann = bool(use_hellmann)
        self.hourly_dispatch = bool(hourly_dispatch)
        self.smr_module_mw = float(smr_module_mw)
        self.social_weights: dict[str, float] = dict(social_mod.ACCEPTANCE)
        if social_weights is not None:
            self.social_weights.update({str(k): float(v) for k, v in social_weights.items()})

        # Load chronological 8,760-h unit profiles when hourly dispatch is active
        if hourly_profiles is not None:
            prof = hourly_profiles
        elif self.hourly_dispatch:
            prof = dispatch_mod.load_hourly_unit_profiles(
                site,
                bundle.geo_net_kw,
                stage1_dir=stage1_dir,
                use_hellmann=self.use_hellmann,
            )
        else:
            prof = None

        if prof is not None and hourly_wind_override is not None:
            w_ovr = np.ascontiguousarray(hourly_wind_override, dtype=np.float64)
            if w_ovr.shape != (dispatch_mod.HOURS_PER_YEAR,):
                raise ValueError(f"hourly_wind_override must have shape ({dispatch_mod.HOURS_PER_YEAR},), got {w_ovr.shape}")
            prof = dispatch_mod.HourlyUnitProfiles(
                wind_kw_per_turbine=w_ovr,
                pv_kw_per_m2=prof.pv_kw_per_m2,
                geo_kw_per_plant=prof.geo_kw_per_plant,
            )
        self.hourly_profiles: dispatch_mod.HourlyUnitProfiles | None = prof

        # Mine electrical demand (variable 8,760-h Victor profile or flat fallback) & baseline diesel
        if site.demand.load_profile_path is not None:
            self.load_kw_hr = np.ascontiguousarray(
                load_hourly_mine_load_kw(site.demand.load_profile_path),
                dtype=np.float64,
            )
            self.annual_demand = float(np.sum(self.load_kw_hr))
            self.peak_demand_kw = float(np.max(self.load_kw_hr))
            self.monthly_demand = np.ascontiguousarray(
                monthly_mine_consumption_from_hourly(self.load_kw_hr),
                dtype=np.float64,
            )
        else:
            demand_gwh_dict = monthly_mine_consumption(
                diesel_used=site.demand.annual_diesel_litres,
                diesel_prod=site.demand.diesel_kwh_per_litre,
                generator_eff=site.demand.generator_efficiency,
            )
            self.monthly_demand = np.ascontiguousarray(
                [demand_gwh_dict[m] * 1e6 for m in MONTHS_ORDERED],
                dtype=np.float64,
            )
            self.annual_demand = float(np.sum(self.monthly_demand))
            flat_kw = self.annual_demand / 8760.0
            self.load_kw_hr = np.full(8760, flat_kw, dtype=np.float64)
            self.peak_demand_kw = float(flat_kw)
        self.p_demand_kw = self.annual_demand / 8760.0

        self.diesel = diesel_mod.DieselGenerator(
            energy_needed=self.annual_demand,
            diesel_conv=site.demand.diesel_kwh_per_litre,
            generator_eff=site.demand.generator_efficiency,
            diesel_price=site.demand.diesel_price_usd_per_litre,
            peak_demand_kw=self.peak_demand_kw,
        )
        diesel_cap_mult = self.capex_multipliers.get("diesel", 1.0)
        self.diesel_capex0 = self.diesel.capex(
            discount_rate=self.discount_rate,
            lifetime=self.lifetime,
            include_overhauls=False,
            capex_multiplier=diesel_cap_mult,
        )
        self.diesel_capex = self.diesel.capex(
            discount_rate=self.discount_rate,
            lifetime=self.lifetime,
            include_overhauls=True,
            capex_multiplier=diesel_cap_mult,
        )
        self.diesel_yearly = self.diesel.yearly()
        self.diesel_lcoe = self.diesel.lcoe(
            discount_rate=self.discount_rate,
            lifetime=self.lifetime,
            capex_multiplier=diesel_cap_mult,
        )
        self.diesel_intensity = self.diesel.emissions_intensity_g_per_kwh(lifetime=self.lifetime)
        self.diesel_wtw_g_per_kwh = float(
            diesel_mod.ECCC_CFR_DIESEL_WTW_G_PER_L
            / (site.demand.diesel_kwh_per_litre * site.demand.generator_efficiency)
        )

        # Precompute unit peak-equivalent kW and invariant scalars for compiled Numba batch kernel
        self._unit_wind_eq_kw = eq_kw_from_monthly_dict(bundle.wind_monthly_dict)
        self._unit_pv_eq_kw = eq_kw_from_monthly_dict(bundle.pv_monthly_dict)
        self._unit_geo_min_kw = float(np.min(bundle.geo_net_kw))
        self._batt_duration_h = (
            lithium_mod.smoothing_duration_hours(float(batt_duration_h))
            if batt_duration_h is not None
            else lithium_mod.smoothing_duration_hours()
        )
        self._smr_intensity = nuclear_mod.calculate_emissions_intensity(lifetime_years=self.lifetime)
        self._crf_val = float(crf(self.discount_rate, self.lifetime))

        self._batt_inst_params = lithium_mod.load_installed_cost_params()
        self._batt_om_params = lithium_mod.load_om_cost_params()
        batt_ref = lithium_mod.BatteryModel(
            duration=self._batt_duration_h,
            rating=1000.0,
            installed_params=self._batt_inst_params,
            om_params=self._batt_om_params,
        )
        batt_life = batt_ref.service_life_years()
        batt_n_packs = int(math.ceil(self.lifetime / batt_life - 1e-12)) if self.lifetime > 0 else 0
        batt_pv_factor = sum((1.0 + self.discount_rate) ** (-k * batt_life) for k in range(batt_n_packs))
        self._batt_life_yr = float(batt_life)
        self._batt_n_packs = int(batt_n_packs)
        self._batt_pv_repl_mult = float(batt_pv_factor * self.capex_multipliers.get("battery", 1.0))
        self._batt_em_g_per_kwh_yr = float(
            (lithium_mod.LFP_PACK_LCA_KG_PER_KWH * batt_n_packs * 1000.0)
            / float(self.lifetime)
        )

        # Butcher et al. (2018) Table D-2 two-part SMR CAPEX & Fixed O&M scalars
        smr_mult = self.capex_multipliers.get("smr", 1.0)
        smr_fixed_mult = self.capex_multipliers.get("smr_fixed", smr_mult)
        fuel_1mw = nuclear_mod.fuel_batch_u_for_target_power(1.0)
        self._smr_ann_per_mw = float(1000.0 * 8760.0 * nuclear_mod.OPERATIONAL_FRACTION)
        self._smr_cap_fixed = float(nuclear_mod.C_DEV_FIXED_USD * smr_fixed_mult)
        self._smr_cap_per_mw = float(1000.0 * nuclear_mod.CAPEX_OVERNIGHT_PER_KW * smr_mult)
        self._smr_om_fixed = float(nuclear_mod.FOM_FIXED_USD_PER_YR)
        self._smr_fuel_usd_per_kg = nuclear_mod.FUEL_COST_PER_KG * self.om_multipliers.get("smr_fuel", 1.0)
        self._smr_om_var_per_mw = float(
            nuclear_mod.calculate_yearly_costs(1000.0, fuel_1mw, fom_fixed_usd_per_yr=0.0,
                                               fuel_cost_per_kg=self._smr_fuel_usd_per_kg)
        )
        self._diesel_var_kwh = float(
            diesel_mod.VARIABLE_COST
            + self.site.demand.diesel_price_usd_per_litre
            / (self.site.demand.diesel_kwh_per_litre * self.site.demand.generator_efficiency)
        )
        self._dummy_hr = np.zeros(1, dtype=np.float64)

    def _evaluate_core(self, x: np.ndarray, trace=None) -> dict[str, Any]:
        """Reference full-detail single-solution evaluator returning costs, breakdowns, and hourly stats."""
        # 1. Decision variables
        n_turbines = int(np.rint(x[0]))
        pv_km2 = float(x[1])
        pv_m2 = pv_km2 * 1e6
        n_geoplants = int(np.rint(x[2]))
        smr_mw = float(x[3])
        if self.smr_module_mw > 0.0:
            smr_mw = float(np.rint(smr_mw / self.smr_module_mw) * self.smr_module_mw)

        # 2. Technology annual/monthly energy, CAPEX, O&M & lifecycle emissions
        b = self.bundle
        m = self.capex_multipliers
        om = self.om_multipliers

        wind_ann = n_turbines * b.wind_annual_kwh
        wind_mo = n_turbines * b.wind_monthly_kwh
        wind_om = n_turbines * b.wind_om_usd * om.get("wind", 1.0)
        wind_cap = n_turbines * b.wind_capex_usd * m.get("wind", 1.0)
        wind_em = b.wind_intensity_g_kwh * wind_ann

        pv_ann = pv_m2 * b.pv_annual_kwh
        pv_mo = pv_m2 * b.pv_monthly_kwh
        pv_om = pv_m2 * b.pv_om_usd * om.get("solar", 1.0)
        pv_cap = pv_m2 * b.pv_capex_usd * m.get("solar", 1.0)
        pv_em = b.pv_intensity_g_kwh * pv_ann

        geo_ann = n_geoplants * b.geo_annual_kwh
        geo_mo = n_geoplants * b.geo_monthly_kwh
        geo_om = n_geoplants * b.geo_om_usd * om.get("geo", 1.0)
        geo_cap = n_geoplants * b.geo_capex_usd * m.get("geo", 1.0)
        geo_em = b.geo_intensity_g_kwh * geo_ann

        fuel_kg = nuclear_mod.fuel_batch_u_for_target_power(smr_mw)
        smr_ann, smr_cap_kw = nuclear_mod.calculate_annual_energy(fuel_kg)
        smr_mo = nuclear_mod.monthly_energy_array(smr_ann)
        smr_var_mult = m.get("smr", 1.0)
        smr_fixed_mult = m.get("smr_fixed", smr_var_mult)
        smr_cap = (
            nuclear_mod.C_DEV_FIXED_USD * smr_fixed_mult + smr_cap_kw * nuclear_mod.CAPEX_OVERNIGHT_PER_KW * smr_var_mult
            if smr_cap_kw > 0.0
            else 0.0
        )
        smr_om = nuclear_mod.calculate_yearly_costs(smr_cap_kw, fuel_kg, fuel_cost_per_kg=self._smr_fuel_usd_per_kg)
        smr_em = self._smr_intensity * smr_ann

        # 3. LFP battery size: decision variables, a stored size, or the residual-peak availability rule
        p_wind = n_turbines * self._unit_wind_eq_kw
        p_solar = pv_m2 * self._unit_pv_eq_kw
        p_geo = n_geoplants * self._unit_geo_min_kw
        p_fixed = nuclear_mod.OPERATIONAL_FRACTION * smr_cap_kw + geo_constants.OPERATIONAL_FRACTION * p_geo
        p_batt, batt_h = max(min(self.peak_demand_kw - p_fixed, p_wind + p_solar), 0.0), self._batt_duration_h
        size = x[4:6] if len(x) == 6 else self.storage
        if size is not None:
            p_batt, batt_h = float(size[0]) * 1000.0, float(size[1])

        if p_batt <= 0.0:
            capex_batt0 = 0.0
            capex_batt = 0.0
            yearly_batt = 0.0
            batt_em = 0.0
        else:
            batt = lithium_mod.BatteryModel(
                duration=batt_h,
                rating=p_batt,
                installed_params=self._batt_inst_params,
                om_params=self._batt_om_params,
            )
            batt_mult = m.get("battery", 1.0)
            capex_batt0 = batt.capex() * batt_mult
            capex_batt = batt.pv_capex_with_replacements(
                project_lifetime_years=self.lifetime,
                discount_rate=self.discount_rate,
            ) * batt_mult
            yearly_batt = batt.yearly_cost() * om.get("battery", 1.0)
            _, total_tco2e, _ = lithium_mod.pack_mfg_emissions(batt, project_years=self.lifetime)
            batt_em = (total_tco2e * 1e6) / float(self.lifetime)

        clean_ann = wind_ann + pv_ann + geo_ann + smr_ann
        total_capex = wind_cap + pv_cap + geo_cap + smr_cap + capex_batt
        total_om = wind_om + pv_om + geo_om + smr_om + yearly_batt
        total_em = wind_em + pv_em + geo_em + smr_em + batt_em

        # 4. Chronological 8,760-h merit-order dispatch with BESS SoC & residual backup diesel pricing
        hourly_summary: dict[str, Any] = {
            "diesel_backup_kwh": 0.0,
            "diesel_backup_pct": 0.0,
            "max_diesel_kw": 0.0,
            "backup_diesel_eq_hrs": 0.0,
            "pre_diesel_lolp_pct": 0.0,
            "diesel_hours": 0,
            "max_consec_deficit_h": 0,
            "curtailed_kwh": 0.0,
            "curtailment_pct": 0.0,
            "batt_discharged_kwh": 0.0,
            "batt_eq_full_cycles": 0.0,
        }
        backup_diesel_capex0 = 0.0
        backup_diesel_capex = 0.0
        backup_diesel_om = 0.0
        backup_diesel_em = 0.0
        backup_diesel_eq_hrs = 0.0
        diesel_kwh = 0.0
        diesel_mult = m.get("diesel", 1.0)
        sw = self.social_weights

        if self.hourly_dispatch and self.hourly_profiles is not None:
            trace = np.empty((8760, 8)) if trace is None else trace
            usable_batt_kwh = p_batt * batt_h * lithium_mod.BatteryModel.secondary_dod
            smr_kw_net = smr_cap_kw * nuclear_mod.OPERATIONAL_FRACTION
            eta_1way = lithium_mod.BatteryModel.charge_discharge_efficiency
            (
                d_kwh,
                d_max_kw,
                curt_kwh,
                d_hrs,
                d_consec,
                b_disch,
                del_w,
                del_s,
                del_g,
                del_n,
            ) = dispatch_mod.simulate_hourly_dispatch(
                n_turbines,
                pv_m2,
                n_geoplants,
                smr_kw_net,
                self.hourly_profiles.wind_kw_per_turbine,
                self.hourly_profiles.pv_kw_per_m2,
                self.hourly_profiles.geo_kw_per_plant,
                self.load_kw_hr,
                usable_batt_kwh,
                p_batt,
                eta_1way,
                trace,
                self.smr_min_frac,
            )
            diesel_kwh = float(d_kwh)
            tot_acc = (
                sw["wind"] * del_w
                + sw["solar"] * del_s
                + sw["geo"] * del_g
                + sw["nuclear"] * del_n
                + sw["diesel"] * diesel_kwh
            )
            if diesel_kwh > 0.0 or d_max_kw > 0.0:
                backup_diesel_eq_hrs = (diesel_kwh / d_max_kw) if d_max_kw > 0.0 else 0.0
                ov_mult = diesel_mod.diesel_pv_capex_multiplier(
                    backup_diesel_eq_hrs,
                    self.lifetime,
                    self.discount_rate,
                    diesel_mod.OVERHAUL_INTERVAL_HOURS,
                    diesel_mod.OVERHAUL_CAPEX_FRACTION,
                )
                backup_diesel_capex0 = float(d_max_kw * diesel_mod.CAPEX_KW * diesel_mult)
                backup_diesel_capex = float(backup_diesel_capex0 * ov_mult)
                litres = diesel_kwh / (self.site.demand.diesel_kwh_per_litre * self.site.demand.generator_efficiency)
                backup_diesel_om = float(
                    d_max_kw * diesel_mod.FIXED_C
                    + diesel_kwh * diesel_mod.VARIABLE_COST
                    + litres * self.site.demand.diesel_price_usd_per_litre
                )
                backup_diesel_mfg = (
                    (diesel_mod.MFG_TOTAL_KG * (d_max_kw / diesel_mod.BASE_GENSET_KW) * 1000.0)
                    / float(self.lifetime)
                    if d_max_kw > 0.0
                    else 0.0
                )
                backup_diesel_em = float(self.diesel_wtw_g_per_kwh * diesel_kwh + backup_diesel_mfg)
                total_capex += backup_diesel_capex
                total_om += backup_diesel_om
                total_em += backup_diesel_em

            social_dis = float(social_mod.disagreement_percent(tot_acc, self.annual_demand))
            hourly_clean_kwh = float(np.sum(trace[:, 1]))
            hourly_summary = dispatch_mod.summarize_hourly_dispatch(
                diesel_kwh=diesel_kwh,
                max_diesel_kw=float(d_max_kw),
                curtailed_kwh=float(curt_kwh),
                diesel_hours=int(d_hrs),
                max_consec_diesel_h=int(d_consec),
                batt_discharged_kwh=float(b_disch),
                annual_demand_kwh=self.annual_demand,
                total_clean_kwh=hourly_clean_kwh,
                usable_batt_kwh=usable_batt_kwh,
                eta_1way=eta_1way,
                load_kw_hr=self.load_kw_hr,
            )
            hourly_summary["backup_diesel_eq_hrs"] = float(backup_diesel_eq_hrs)
            ann_w, ann_s, ann_g, ann_n = float(del_w), float(del_s), float(del_g), float(del_n)
            total_ann = float(del_w + del_s + del_g + del_n + diesel_kwh)
        else:
            tot_acc = (
                sw["wind"] * wind_ann
                + sw["solar"] * pv_ann
                + sw["geo"] * geo_ann
                + sw["nuclear"] * smr_ann
            )
            social_dis = float(social_mod.disagreement_percent(tot_acc, clean_ann))
            ann_w, ann_s, ann_g, ann_n = wind_ann, pv_ann, geo_ann, smr_ann
            total_ann = clean_ann

        # 5. Three system objectives & three inequality constraints
        lcoe = calculate_lcoe(
            total_capex,
            total_om,
            self.annual_demand,
            discount_rate=self.discount_rate,
            lifetime=self.lifetime,
        )
        intensity = total_em / self.annual_demand

        total_mo = wind_mo + pv_mo + geo_mo + smr_mo
        g_lcoe = float(lcoe - self.diesel_lcoe * self.diesel_cost_multiple) if self.enforce_diesel_ceiling else -1.0
        g_clean = float(1.0 - clean_ann)
        g_diesel_frac = (
            float((diesel_kwh / self.annual_demand) - self.max_diesel_backup_frac)
            if self.max_diesel_backup_frac is not None
            else -1.0
        )

        capex0_total = wind_cap + pv_cap + geo_cap + smr_cap + capex_batt0 + backup_diesel_capex0

        return {
            "X": (n_turbines, pv_km2, n_geoplants, smr_mw),
            "F": (lcoe, intensity, social_dis),
            "G": (g_lcoe, g_clean, g_diesel_frac) + ((intensity - self.diesel_intensity,) if self.screen_emissions else ()),
            "annual_kwh": {
                "wind": ann_w,
                "solar": ann_s,
                "geo": ann_g,
                "smr": ann_n,
                "diesel": diesel_kwh,
                "total": total_ann,
            },
            "uncurtailed_kwh": {
                "wind": wind_ann,
                "solar": pv_ann,
                "geo": geo_ann,
                "smr": smr_ann,
                "total": clean_ann,
            },
            "monthly_kwh": {"wind": wind_mo, "solar": pv_mo, "geo": geo_mo, "smr": smr_mo, "total": total_mo},
            "costs": {
                "capex": {
                    "wind": wind_cap,
                    "solar": pv_cap,
                    "geo": geo_cap,
                    "smr": smr_cap,
                    "batt": capex_batt,
                    "backup_diesel": backup_diesel_capex,
                    "total": total_capex,
                    "diesel": self.diesel_capex,
                },
                "capex0": {
                    "wind": wind_cap,
                    "solar": pv_cap,
                    "geo": geo_cap,
                    "smr": smr_cap,
                    "batt": capex_batt0,
                    "backup_diesel": backup_diesel_capex0,
                    "total": capex0_total,
                    "diesel": self.diesel_capex0,
                },
                "diesel_eq_hrs": float(self.diesel.eq_hrs),
                "annual_om": {
                    "wind": wind_om,
                    "solar": pv_om,
                    "geo": geo_om,
                    "smr": smr_om,
                    "batt": yearly_batt,
                    "backup_diesel": backup_diesel_om,
                    "total": total_om,
                    "diesel": self.diesel_yearly,
                },
            },
            "emissions_g_per_year": {
                "wind": wind_em,
                "solar": pv_em,
                "geo": geo_em,
                "smr": smr_em,
                "batt": batt_em,
                "backup_diesel": backup_diesel_em,
                "total": total_em,
            },
            "power_ratings_kw": {
                "wind": p_wind,
                "solar": p_solar,
                "geo": p_geo,
                "smr": smr_cap_kw,
                "batt": p_batt,
                "batt_duration_h": batt_h,
                "batt_energy_mwh": p_batt * batt_h / 1000.0,
                "batt_life_yr": float(self._batt_life_yr),
            },
            "hourly": hourly_summary,
        }

    def _wind_units(self) -> tuple[np.ndarray, ...]:
        """Annual energy, O&M, CAPEX, emissions intensity, sizing power and hourly output per design."""
        b = self.bundle
        hourly = self.hourly_profiles.wind_kw_per_turbine if self._uses_hourly else self._dummy_hr
        return (*(np.array([v], dtype=np.float64) for v in (
            b.wind_annual_kwh, b.wind_om_usd * self.om_multipliers.get("wind", 1.0), b.wind_capex_usd * self.capex_multipliers.get("wind", 1.0),
            b.wind_intensity_g_kwh, self._unit_wind_eq_kw)), np.array(hourly, dtype=np.float64)[None, :])

    def _geo_units(self) -> tuple[np.ndarray, ...]:
        """Same entries as `_wind_units` for the geothermal plant."""
        b = self.bundle
        hourly = self.hourly_profiles.geo_kw_per_plant if self._uses_hourly else self._dummy_hr
        return (*(np.array([v], dtype=np.float64) for v in (
            b.geo_annual_kwh, b.geo_om_usd * self.om_multipliers.get("geo", 1.0), b.geo_capex_usd * self.capex_multipliers.get("geo", 1.0),
            b.geo_intensity_g_kwh, self._unit_geo_min_kw)), np.array(hourly, dtype=np.float64)[None, :])

    @property
    def _uses_hourly(self) -> bool:
        return bool(self.hourly_dispatch and self.hourly_profiles is not None)

    def _evaluate(self, X: np.ndarray, out: dict, *args: Any, **kwargs: Any) -> None:
        """Vectorized batch evaluation executed via compiled Numba prange kernel."""
        self._evaluate_designs(X, out, self._wind_units(), self._geo_units())

    def _evaluate_designs(self, X, out, wind, geo) -> None:
        """Evaluate rows whose design columns index the entries of `wind` and `geo`."""
        X_arr = np.ascontiguousarray(np.atleast_2d(X), dtype=np.float64)
        b = self.bundle
        m = self.capex_multipliers
        sw = self.social_weights
        use_hr = self._uses_hourly
        pv_hr = self.hourly_profiles.pv_kw_per_m2 if use_hr else self._dummy_hr
        wind_ann, wind_om, wind_cap, wind_em, wind_eq_kw, wind_hr = wind
        geo_ann, geo_om, geo_cap, geo_em, geo_min_kw, geo_hr = geo

        F, G = evaluate_stage2_batch(
            X_arr,
            wind_ann,
            wind_om,
            wind_cap,
            wind_em,
            b.pv_annual_kwh,
            b.pv_om_usd * self.om_multipliers.get("solar", 1.0),
            b.pv_capex_usd * m.get("solar", 1.0),
            b.pv_intensity_g_kwh,
            geo_ann,
            geo_om,
            geo_cap,
            geo_em,
            self._smr_ann_per_mw,
            self._smr_cap_fixed,
            self._smr_cap_per_mw,
            self._smr_om_fixed,
            self._smr_om_var_per_mw,
            self._smr_intensity,
            nuclear_mod.OPERATIONAL_FRACTION,
            self.smr_min_frac,
            geo_constants.OPERATIONAL_FRACTION,
            self.smr_module_mw,
            wind_eq_kw,
            self._unit_pv_eq_kw,
            geo_min_kw,
            self.peak_demand_kw,
            self.annual_demand,
            self.load_kw_hr,
            self.free_storage,
            self._batt_duration_h,
            lithium_mod.BatteryModel.secondary_dod,
            lithium_mod.BatteryModel.charge_discharge_efficiency,
            lithium_mod.FIT_MIN_POWER_MW,
            lithium_mod.FIT_MAX_POWER_MW,
            lithium_mod.FIT_MIN_DURATION_H,
            lithium_mod.FIT_MAX_DURATION_H,
            self._batt_inst_params[0],
            self._batt_inst_params[1],
            self._batt_inst_params[2],
            self._batt_inst_params[3],
            self._batt_inst_params[4],
            self._batt_inst_params[5],
            self._batt_om_params[0] * self.om_multipliers.get("battery", 1.0),
            self._batt_om_params[1],
            self._batt_om_params[2],
            lithium_mod.CPI_2023_2024,
            self._batt_pv_repl_mult,
            self._batt_em_g_per_kwh_yr,
            sw["wind"],
            sw["solar"],
            sw["geo"],
            sw["nuclear"],
            sw["diesel"],
            use_hr,
            wind_hr,
            pv_hr,
            geo_hr,
            diesel_mod.CAPEX_KW,
            m.get("diesel", 1.0),
            diesel_mod.FIXED_C,
            self._diesel_var_kwh,
            self.diesel_wtw_g_per_kwh,
            diesel_mod.MFG_TOTAL_KG * 1000.0,
            diesel_mod.BASE_GENSET_KW,
            self.lifetime,
            self.discount_rate,
            diesel_mod.OVERHAUL_INTERVAL_HOURS,
            diesel_mod.OVERHAUL_CAPEX_FRACTION,
            self._crf_val,
            self.diesel_lcoe * self.diesel_cost_multiple,
            self.enforce_diesel_ceiling,
            self.max_diesel_backup_frac is not None,
            0.0 if self.max_diesel_backup_frac is None else self.max_diesel_backup_frac,
        )
        out["F"] = F
        out["G"] = np.column_stack((G, F[:, 1] - self.diesel_intensity)) if self.screen_emissions else G

    def build_extras_from_X(self, x: np.ndarray, trace=None) -> dict[str, Any]:
        """Compute full cost, emissions, energy, and hourly dispatch breakdowns for one design X."""
        return self._evaluate_core(x, trace=trace)


# ===========================================================================
# 2. Stage 2 NSGA-II Runner
# ===========================================================================


class HardwareMenu(Problem):
    """Size portfolios that choose their unit designs from the Stage 1 alternatives.

    X = [n_wind (K), pv_km2, n_geo (K), smr_MW, wind design (K), geo design (K)], where K is
    `types_per_technology`. K = 2 lets a mine install up to two turbine models and two plant types.
    With `free_storage` in the base model, battery MW and hours follow as the last two columns.
    """

    def __init__(self, base: IdealMix, directory: Path, *, vary_wind=True, vary_geo=True,
                 types_per_technology=1, wind_speeds_override=None):
        def read(name):
            return json.loads((directory / name).read_text())
        wind, panel, geo = map(read, ("optimized_turbine.json", "unit_panel.json", "test_geo_ideal.json"))
        self.wind = [wind, *wind.get("alternatives", [])] if vary_wind else [wind]
        self.geo = [geo, *geo.get("alternatives", [])] if vary_geo else [geo]
        from mine_energy.models.geothermal import active_fluids
        allowed = active_fluids()
        if any(g["annual_generation"] > 0 and g.get("ideal_fluid") not in allowed for g in self.geo):
            raise ValueError("Stage 1 folder contains hardware outside the active fluid policy")
        self.base = base
        # None allocates one count per retained design. Padding is only used by
        # the existing batch evaluator and the saved hardware table.
        self.unrestricted = types_per_technology is None
        self.types_per_technology = max(len(self.wind), len(self.geo)) if self.unrestricted else types_per_technology
        self.models = {}
        for wi, w in enumerate(self.wind):
            wind_hr = None
            if base.hourly_dispatch:
                wind_hr = (base.hourly_profiles.wind_kw_per_turbine if wi == 0 else
                           dispatch_mod.build_site_hourly_wind_kw(base.site, directory, design=w, use_hellmann=base.use_hellmann,
                                                                  wind_speeds_override=wind_speeds_override))
            for gi, g in enumerate(self.geo):
                model = copy.copy(base)
                model.bundle = Stage1Bundle.from_payloads(w, panel, g)
                model._unit_wind_eq_kw = eq_kw_from_monthly_dict(model.bundle.wind_monthly_dict)
                model._unit_geo_min_kw = float(np.min(model.bundle.geo_net_kw))
                if base.hourly_dispatch:
                    model.hourly_profiles = dispatch_mod.HourlyUnitProfiles(
                        wind_hr, base.hourly_profiles.pv_kw_per_m2,
                        base.hourly_profiles.geo_kw_per_plant if gi == 0 else
                        dispatch_mod.build_site_hourly_geo_kw(model.bundle.geo_net_kw))
                self.models[wi, gi] = model
        def stack(parts):
            return tuple(map(np.concatenate, zip(*parts)))
        self._wind_table = stack([self.models[wi, 0]._wind_units() for wi in range(len(self.wind))])
        self._geo_table = stack([self.models[0, gi]._geo_units() for gi in range(len(self.geo))])
        k = self.types_per_technology
        if self.unrestricted:
            self.pv_col = len(self.wind)
            self.smr_col = self.pv_col + 1 + len(self.geo)
            def bounds(b):
                return np.r_[[b[0]] * len(self.wind), b[1], [b[2]] * len(self.geo), b[3:]]
            super().__init__(n_var=self.smr_col + 1 + 2 * int(base.free_storage), n_obj=3,
                             n_ieq_constr=base.n_ieq_constr, xl=bounds(base.xl), xu=bounds(base.xu))
            return
        self.pv_col, self.smr_col = k, 2*k + 1
        def columns(limits, last_wind, last_geo):
            return np.r_[[limits[0]] * k, limits[1], [limits[2]] * k, limits[3], [last_wind] * k, [last_geo] * k, limits[4:]]
        super().__init__(n_var=2 + 4 * k + 2 * int(base.free_storage), n_obj=3, n_ieq_constr=base.n_ieq_constr,
                         xl=columns(base.xl, 0, 0), xu=columns(base.xu, len(self.wind) - 1, len(self.geo) - 1))

    def _evaluate(self, X, out, **kwargs):
        if self.unrestricted:
            # Use fixed indices, with zero-count padding for the shorter menu.
            k = self.types_per_technology
            a = np.zeros((len(X), 4*k + 2 + 2*int(self.base.free_storage)))
            a[:, :self.pv_col] = X[:, :self.pv_col]
            a[:, k] = X[:, self.pv_col]
            a[:, k+1:k+1+len(self.geo)] = X[:, self.pv_col+1:self.smr_col]
            a[:, 2*k+1] = X[:, self.smr_col]
            a[:, 2*k+2:2*k+2+len(self.wind)] = np.arange(len(self.wind))
            a[:, 3*k+2:3*k+2+len(self.geo)] = np.arange(len(self.geo))
            a[:, 4*k+2:] = X[:, self.smr_col+1:]
            X = a
        self.base._evaluate_designs(X, out, self._wind_table, self._geo_table)

    def split(self, row):
        """Return ([(design, count), ...] for wind, the same for geothermal, pv_km2, smr_MW)."""
        k = self.types_per_technology
        if self.unrestricted:
            def fleet(counts):
                return [(j, int(n)) for j, n in enumerate(np.rint(counts)) if n > 0]
            return (fleet(row[:self.pv_col]), fleet(row[self.pv_col+1:self.smr_col]),
                    float(row[self.pv_col]), float(row[self.smr_col]))
        counts, design = np.rint(row).astype(int), np.rint(row[2 * k + 2:4 * k + 2]).astype(int)
        wind = [(int(design[i]), int(counts[i])) for i in range(k) if counts[i] > 0]
        geo = [(int(design[k + i]), int(counts[k + 1 + i])) for i in range(k) if counts[k + 1 + i] > 0]
        return wind, geo, float(row[k]), float(row[2 * k + 1])

    def model_for(self, wind, geo):
        """Model whose unit is the average installed unit, so total counts reproduce the mixed fleet."""
        if len(wind) <= 1 and len(geo) <= 1:
            return self.models[wind[0][0] if wind else 0, geo[0][0] if geo else 0]
        model = copy.copy(self.models[0, 0])
        def mean(parts, pick):
            return sum(n * pick(m) for m, n in parts) / sum(n for _, n in parts)
        w = [(self.models[i, 0], n) for i, n in wind] or [(self.models[0, 0], 1)]
        g = [(self.models[0, j], n) for j, n in geo] or [(self.models[0, 0], 1)]
        fields = {name: mean(w, lambda m: getattr(m.bundle, name)) for name in
                  ("wind_annual_kwh", "wind_monthly_kwh", "wind_capex_usd", "wind_om_usd")}
        fields |= {name: mean(g, lambda m: getattr(m.bundle, name)) for name in
                   ("geo_annual_kwh", "geo_monthly_kwh", "geo_net_kw", "geo_capex_usd", "geo_om_usd")}
        fields["wind_monthly_dict"] = dict(zip(MONTHS_ORDERED, map(float, fields["wind_monthly_kwh"])))
        for part, tech in ((w, "wind"), (g, "geo")):
            energy = fields[f"{tech}_annual_kwh"]
            fields[f"{tech}_intensity_g_kwh"] = mean(part, lambda m: getattr(m.bundle, f"{tech}_intensity_g_kwh")
                                                     * getattr(m.bundle, f"{tech}_annual_kwh")) / energy if energy > 0 else 0.0
        model.bundle = dataclasses.replace(model.bundle, **fields)
        model._unit_wind_eq_kw = mean(w, lambda m: m._unit_wind_eq_kw)
        model._unit_geo_min_kw = mean(g, lambda m: m._unit_geo_min_kw)
        if model.hourly_profiles is not None:
            model.hourly_profiles = dispatch_mod.HourlyUnitProfiles(
                np.ascontiguousarray(mean(w, lambda m: m.hourly_profiles.wind_kw_per_turbine)),
                model.hourly_profiles.pv_kw_per_m2,
                np.ascontiguousarray(mean(g, lambda m: m.hourly_profiles.geo_kw_per_plant)))
        return model

    def build_extras_from_X(self, row, trace=None):
        wind, geo, pv_km2, smr_mw = self.split(row)
        x = np.array([sum(n for _, n in wind), pv_km2, sum(n for _, n in geo), smr_mw, *row[self.n_var - 2*int(self.base.free_storage):]], dtype=float)
        details = self.model_for(wind, geo).build_extras_from_X(x, trace=trace)
        hardware = dict(wind_below_fitted_range=any(self.wind[i]["Best Rated Power (kW)"] < 2300 for i, _ in wind))
        # Unused slots stay empty instead of describing equipment that is not installed.
        for slot in range(self.types_per_technology):
            i, n = wind[slot] if slot < len(wind) else (None, 0)
            w = {} if i is None else self.wind[i]
            tag = f"_{slot + 1}"
            hardware |= {"n_wind" + tag: n, "wind_index" + tag: i, "wind_R_m" + tag: w.get("Best Radius (m)"),
                         "wind_Pr_kW" + tag: w.get("Best Rated Power (kW)"), "wind_H_m" + tag: w.get("Hub Height (m)")}
        for slot in range(self.types_per_technology):
            j, n = geo[slot] if slot < len(geo) else (None, 0)
            g = {} if j is None else self.geo[j]
            tag = f"_{slot + 1}"
            hardware |= {"n_geo" + tag: n, "geo_index" + tag: j, "geo_fluid" + tag: g.get("ideal_fluid"),
                         "geo_depth_m" + tag: g.get("ideal_depth"), "geo_mdot_kgs" + tag: g.get("ideal_flow_rate"),
                         "geo_p3_frac" + tag: g.get("ideal_p3_frac"),
                         "geo_peak_net_kW" + tag: max((r["net_kW"] for r in g["monthly_profile"]), default=None) if g else None}
        details["hardware"] = hardware
        return details


def model_for_saved_row(base, stage1_dir, run_dir, index, **menu_options):
    """Model for one saved front row, used with the total unit counts in `pareto_front.csv`.

    The saved battery size is attached to the model.
    """
    sizes = run_dir / "battery_sizes.csv"
    if sizes.exists():
        with sizes.open(newline="") as stream:
            saved = next(r for r in csv.DictReader(stream) if int(r["id"]) == index)
        base = copy.copy(base)
        base.storage = float(saved["batt_MW"]), float(saved["batt_h"])
    path = run_dir / "hardware_designs.csv"
    if not path.exists():
        return base
    with path.open(newline="") as stream:
        row = next(r for r in csv.DictReader(stream) if int(r["id"]) == index)
    menu = HardwareMenu(base, stage1_dir, **menu_options)
    if "wind_index" in row:  # saved runs with one type per technology
        return menu.models[int(row["wind_index"]), int(row["geo_index"])]
    def parts(tech):
        slots = [key[len(f"n_{tech}_"):] for key in row if key.startswith(f"n_{tech}_")]
        return [(int(row[f"{tech}_index_{k}"]), int(row[f"n_{tech}_{k}"])) for k in slots if int(row[f"n_{tech}_{k}"])]
    return menu.model_for(parts("wind"), parts("geo"))


class NoFeasiblePortfolio(RuntimeError):
    """The search returned no feasible point at its evaluation budget."""


def run_nsga2(
    site: SiteConfig,
    *,
    pop_size: int = 300,
    n_gen: int = 12_000,
    seed: int = 1,
    n_processes: int = 1,
    weights: tuple[float, float, float] = DEFAULT_MCDM_WEIGHTS,
    out_dir: Path | None = None,
    stage1_dir: Path | None = None,
    discount_rate: float = DEFAULT_DISCOUNT_RATE,
    lifetime: int = DEFAULT_LIFETIME_YEARS,
    capex_multipliers: dict[str, float] | None = None,
    enforce_diesel_ceiling: bool = True,
    max_diesel_backup_frac: float | None = None,
    batt_duration_h: float | None = None,
    social_weights: dict[str, float] | None = None,
    xu: tuple[float, float, float, float] | None = None,
    use_hellmann: bool = False,
    hourly_wind_override: np.ndarray | None = None,
    hourly_dispatch: bool = True,
    hourly_profiles: dispatch_mod.HourlyUnitProfiles | None = None,
    smr_module_mw: float = nuclear_mod.SMR_MODULE_MW,
    use_menu: bool = True,
    types_per_technology: int | None = 2,
    wind_speeds_override: dict[int, np.ndarray] | None = None,
    om_multipliers: dict[str, float] | None = None,
    smr_min_frac: float = nuclear_mod.MIN_OUTPUT_FRACTION,
    free_storage: bool = True,
    diesel_cost_multiple: float = 1.0,
    checkpoint_dir: Path | None = None,
    started: float | None = None,
    budget_seconds: float | None = None,
    verbose: bool = True,
) -> dict[str, Any]:
    """Run Stage 2 NSGA-II for a site, save CSVs, and return summary metadata."""
    s1_path = site.stage1_dir if stage1_dir is None else stage1_dir
    bundle = Stage1Bundle.from_dir(s1_path)
    target_dir = site.cur_sim_dir if out_dir is None else out_dir

    prev_threads = numba.get_num_threads()
    if n_processes >= 1:
        target_threads = min(int(n_processes), int(numba.config.NUMBA_NUM_THREADS))
        numba.set_num_threads(max(1, target_threads))

    bsf_cb = _BestSoFarCallback(checkpoint_dir, started, budget_seconds)
    if wind_speeds_override is not None:
        if hourly_wind_override is not None:
            raise ValueError("Pass station wind speeds or one turbine's hourly power, not both")
        base_wind = dispatch_mod.build_site_hourly_wind_kw(site, s1_path, use_hellmann=use_hellmann,
                                                           wind_speeds_override=wind_speeds_override)
    else:
        base_wind = hourly_wind_override
    try:
        problem = IdealMix(
            site,
            bundle,
            lifetime=lifetime,
            discount_rate=discount_rate,
            xu=xu,
            capex_multipliers=capex_multipliers,
            enforce_diesel_ceiling=enforce_diesel_ceiling,
            diesel_cost_multiple=diesel_cost_multiple,
            screen_emissions=enforce_diesel_ceiling,
            max_diesel_backup_frac=max_diesel_backup_frac,
            batt_duration_h=batt_duration_h,
            social_weights=social_weights,
            use_hellmann=use_hellmann,
            hourly_wind_override=base_wind,
            hourly_dispatch=hourly_dispatch,
            hourly_profiles=hourly_profiles,
            stage1_dir=s1_path,
            smr_module_mw=smr_module_mw,
            om_multipliers=om_multipliers,
            smr_min_frac=smr_min_frac,
            free_storage=free_storage,
        )
        diesel_reference = dict(lcoe=problem.diesel_lcoe, emissions=problem.diesel_intensity,
                                cost_multiple=diesel_cost_multiple, enforce_ceiling=enforce_diesel_ceiling)
        if bundle.geo_annual_kwh <= 0:
            problem.xu[2] = 0
        if use_menu:
            # A caller-supplied power profile belongs to one particular unit design.
            menu = HardwareMenu(problem, s1_path,
                                vary_wind=hourly_wind_override is None and hourly_profiles is None,
                                vary_geo=hourly_profiles is None, types_per_technology=types_per_technology,
                                wind_speeds_override=wind_speeds_override)
            if len(menu.models) > 1:
                problem = menu
        types = types_per_technology if isinstance(problem, HardwareMenu) else 1
        pv_col, smr_col = (problem.pv_col, problem.smr_col) if isinstance(problem, HardwareMenu) else (1, 3)
        sizes = problem.n_var - 2 * int(free_storage)
        algorithm = NSGA2(
            pop_size=pop_size,
            sampling=LHS(),
            crossover=SBX(prob=0.9, eta=15),
            mutation=PM(eta=20),
            repair=IntegerColumnsRepair(
                int_cols=tuple(c for c in range(sizes) if c not in (pv_col, smr_col)),
                step_cols={smr_col: smr_module_mw} if smr_module_mw > 0.0 else None,
                types_per_technology=types,
                storage_col=sizes if free_storage else None,
            ),
            eliminate_duplicates=True,
        )
        res = minimize(
            problem,
            algorithm,
            get_termination("n_gen", n_gen),
            seed=seed,
            callback=bsf_cb,
            save_history=False,
            verbose=verbose,
        )
    finally:
        numba.set_num_threads(prev_threads)

    if bsf_cb.timed_result is not None:
        res.X, res.F = bsf_cb.timed_result
    if res.X is None or res.F is None or not np.size(res.F):
        if checkpoint_dir is not None:
            return dict(site_id=site.site_id, n_nd=0, best_X=None, best_F=None)
        raise NoFeasiblePortfolio(f"NSGA-II found no feasible solutions for {site.site_id} in {n_gen} generations.")

    # Extract feasible non-dominated front & compute detailed post-hoc breakdowns
    x_all = np.atleast_2d(res.X)
    f_all = np.atleast_2d(res.F)
    nd_idx = NonDominatedSorting().do(f_all, only_non_dominated_front=True)
    x_nd = x_all[nd_idx]
    f_nd = f_all[nd_idx]

    extras_nd = [problem.build_extras_from_X(row) for row in x_nd]
    best_idx = select_nd_index(f_nd, selector=DEFAULT_MCDM_SELECTOR, weights=weights)
    bsf = bsf_cb.to_arrays()

    save_stage2_csvs(target_dir, np.array([ex["X"] for ex in extras_nd], dtype=float), f_nd, extras_nd, best_idx, bsf_history=bsf)
    (target_dir / "diesel_reference.json").write_text(json.dumps(diesel_reference, indent=2) + "\n")
    if isinstance(problem, HardwareMenu):
        rows = [dict(id=i, is_best=int(i == best_idx), **ex["hardware"]) for i, ex in enumerate(extras_nd)]
        with (target_dir / "hardware_designs.csv").open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=rows[0])
            writer.writeheader()
            writer.writerows(rows)
    if hourly_dispatch:
        save_selected_trace(problem, x_nd[best_idx], target_dir)
    return {
        "site_id": site.site_id,
        "n_nd": len(f_nd),
        "best_idx": best_idx,
        "best_X": [float(v) for v in extras_nd[best_idx]["X"]],
        "best_F": f_nd[best_idx].tolist(),
        "best_extras": extras_nd[best_idx],
        "out_dir": str(target_dir),
    }
