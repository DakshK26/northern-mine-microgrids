# Tables and figures

`results/` holds the numbers and figures of the article and its supplement. After the archive of saved runs is unpacked,
`analysis/run_all.sh` rewrites all of them. To rewrite one, run the scripts in its row in the given order with
`uv run python analysis/<script> runs/final_v3`. `compare.py` and `records.py` come first in every case and are not
repeated below.

Files in `results/tables/` have one CSV per table with the values before rounding. `analysis/tables.py` writes them from
the other results, so it follows the scripts named in the row. File names in the second column are relative to `results/`.

## Article

| Exhibit | Data or file | Script |
| --- | --- | --- |
| Figure 1. Framework | None. Schematic drawn by hand | None |
| Figure 2. Pareto fronts | `CS*_two_stage.csv`, `figures/site_fronts.pdf` | `figures.py` |
| Figure 3. Hypervolume gain | `benchmark_pairs.csv`, `figures/benchmark.pdf` | `figures.py` |
| Figure 4. Hourly supply | `systems/CS*/hourly.csv`, `figures/dispatch.pdf` | `figures.py` |
| Figure 5. Subsurface temperature | `scenario_units.csv`, `figures/atlas_geothermal.pdf` | `figures.py` |
| Figure 6. Costs relative to diesel | `presented_cost.csv`, `figures/atlas_finance.pdf` | `figures.py` |
| Figure 7. Weight on diversity | `diversity.csv`, `figures/diversity.pdf` | `figures.py` |
| Table 1. Sizing decisions | Input. `HardwareMenu` in `src/mine_energy/optimization/stage2.py` | None |
| Table 2. Polling inputs | Input. `ACCEPTANCE` in `src/mine_energy/models/social.py` | None |
| Table 3. Site resources | `tables/table_3.csv` | `tables.py` |
| Table 4. Selected systems | `presented.csv`, `tables/table_4.csv` | `tables.py` |
| Table 5. Reference and optimized equipment | `sensitivity.csv`, `tables/table_5.csv` | `uncertainty.py`, `tables.py` |
| Table 6. Wind profile exchange | `wind_timing.csv`, `tables/table_6.csv` | `timing.py`, `tables.py` |
| Table 7. Electricity balance | `systems/CS*/hourly.csv`, `tables/table_7.csv` | `tables.py` |
| Table 8. Costs and reductions | `presented.csv`, `tables/table_8.csv` | `tables.py` |
| Table 9. Stability of the generation mix | `weight_grid.csv`, `mc_draws.csv`, `tables/table_9.csv` | `uncertainty.py`, `tables.py` |
| Table A.1. Dispatch orders | `design_dispatch/CS1_dispatch.csv`, `tables/table_A1.csv` | `design_dispatch.py --test dispatch`, `tables.py` |
| Table B.1. Limit on designs | `design_dispatch/CS*_limits.csv`, `tables/table_B1.csv` | `design_dispatch.py --test fleets`, `tables.py` |

## Supplement

| Exhibit | Data or file | Script |
| --- | --- | --- |
| Figure S1.1. Wind records | `sites/*/data/wind_months`, `figures/combined_wind.pdf` | `figures.py` |
| Figure S2.1. Power coefficient | `data/nrel_turbines`, `data/cp_chebyshev_coeffs.json`, `figures/wind_fit.pdf` | `figures.py` |
| Figure S2.2. Burnup | Formula in `analysis/burnup_figure.py`, `figures/burnup.pdf` | `figures.py`. See the note below |
| Figure S2.3. Geothermal plant | None. Schematic drawn by hand | None |
| Figure S4.1. Convergence | `benchmark/*/convergence.csv` in the archive, `figures/convergence.pdf` | `figures.py` |
| Figure S5.1. Cumulative costs | `systems/CS*/discounted_usd.csv`, `figures/combined_cost.pdf` | `figures.py` |
| Figure S5.2. Monthly supply | `seasonal_dispatch.csv`, `figures/seasonal_dispatch.pdf` | `discussion.py`, `figures.py` |
| Figure S6.1. Wind assumptions | `scenario_units.csv`, `figures/atlas_wind.pdf` | `figures.py` |
| Figure S6.2. PV assumptions | `scenario_units.csv`, `presented_resource.csv`, `figures/atlas_solar.pdf` | `figures.py` |
| Table S1.1. Temperature and brine | Input. `sites/*/config.json` | None |
| Tables S1.2, S1.3, S1.5. Wind and solar resource | `tables/table_S1_2.csv`, `table_S1_3.csv`, `table_S1_5.csv` | `tables.py` |
| Table S1.4. Temperature fit | `resource_fits.csv`, `tables/table_S1_4.csv` | `tables.py` |
| Table S2.1. Chebyshev coefficients | `data/cp_chebyshev_coeffs.json`, `tables/table_S2_1.csv` | `tables.py`. `wind.fit_chebyshev_cp` refits them |
| Tables S2.2, S2.6. Retained turbines and plants | `stage1/` of the selected searches in the archive, `tables/table_S2_2.csv`, `table_S2_6.csv` | `tables.py` |
| Table S2.3. PV systems | `sites/*/outputs/stage1/big_panel.json`, `tables/table_S2_3.csv` | `tables.py` |
| Tables S2.4, S2.5. Reactor and battery | `tables/table_S2_4.csv`, `table_S2_5.csv` | `tables.py` |
| Table S3.1. Battery cost coefficients | `data/lithium_*_model.json`, `tables/table_S3_1.csv` | `tables.py`. See the note below |
| Table S3.2. Diesel generator costs | Input. `src/mine_energy/models/diesel.py` | None |
| Table S3.3. Wind emissions | `tables/table_S3_3.csv` | `tables.py` |
| Table S3.4. Warming potentials | Input. `FLUID_GWP_100` in `models/geothermal_constants.py` | None |
| Table S3.5. Turbine price indices | Input. `PPI_2002_2024` and nearby constants in `models/wind.py` | None |
| Table S3.6. PV costs | Input. `models/solar.py` | None |
| Table S3.7. Reactor costs | Input. `models/nuclear.py` and `SMR_BUTCHER_*` in `analysis/sensitivity.py` | None |
| Table S3.8. Geothermal price adjustments | Input. `models/geothermal_constants.py` | None |
| Table S3.9. Staffing | Input. `labor_costs` in `models/geothermal_costs.py` | None |
| Table S3.10. Fluid prices | Input. `FLUID_USD_PER_KG` in `models/geothermal_constants.py` | None |
| Table S3.11. Geothermal plant costs | `stage1/` of the selected searches in the archive, `tables/table_S3_11.csv` | `tables.py` |
| Table S3.12. Equipment temperature factors | Input. `orc_surface_capex` in `models/geothermal_costs.py` | None |
| Table S3.13. Alternative acceptance | Input. `social_tier2_*` cases in `analysis/sensitivity.py` | None |
| Table S4.1. First-stage bounds | Input. Problem classes in `optimization/stage1_wind.py` and `stage1_geothermal.py`, tilt grid in `stage1_solar.py` | None |
| Table S4.2. Decision vector | Input. `HardwareMenu` in `optimization/stage2.py` | None |
| Tables S4.3, S4.4. Search comparison | `benchmark_pairs.csv` and the benchmark fronts in the archive, `tables/table_S4_3.csv`, `table_S4_4.csv` | `tables.py` |
| Table S5.1. Profile exchange by seed | `wind_timing.csv`, `tables/table_S5_1.csv` | `timing.py`, `tables.py` |
| Table S5.2. Demand shifts and outages | `load_shape.csv`, `unit_outage.csv`, `tables/table_S5_2.csv` | `discussion.py`, `tables.py` |
| Table S6.1. Solar years | `solar_timing.csv`, `tables/table_S6_1.csv` | `timing.py`, `tables.py` |
| Table S6.2. Battery sizing rules | `sensitivity.csv`, `tables/table_S6_2.csv` | `uncertainty.py`, `tables.py` |
| Table S6.3. Mixes by weight | `weight_grid.csv`, `diversity.csv`, `tables/table_S6_3.csv` | `tables.py` |
| Table S6.4. Sampled inputs | Input. `MC_TRIANGULAR_PRIORS` in `analysis/monte_carlo.py` | None |
| Table S6.5. Cases that keep the mix | `sensitivity.csv`, `tables/table_S6_5.csv` | `uncertainty.py`, `tables.py` |

Module paths without a prefix are below `src/mine_energy/`. "Input" marks tables that list constants or settings. They have
no script because nothing is computed.

## Values quoted in the text

| Text | File | Script |
| --- | --- | --- |
| Sections 5.2 to 5.4, S4.2 and S5.1, values absent from the tables | `text_values.csv` | `text_values.py` |
| Section 5.3, cost at matched emissions and disagreement | `matched_cost.csv` | `discussion.py` |
| Discounted payback at other rates (S5.3) | `discount_payback.csv` | `discussion.py` |
| Fixed equipment under the sampled inputs, resource losses and cost parity | `stress_draws.csv`, `stress_resource.csv`, `stress_breakeven.csv` | `stress.py` |
| Fixed equipment with other prices, polling and storage | `presented_cost.csv`, `presented_resource.csv`, `presented_storage.csv` | `records.py` |
| Cost ceilings (S6.2) and working fluids | `ceilings.csv`, `fluids.csv` | `records.py` |
| Rounded and unrounded survey weights | `ranking_precision.csv` | `discussion.py` |
| Selections by seed and late convergence | `presented_by_seed.csv`, `late_convergence.csv` | `records.py` |
| Search diagnostics of S4.2 | `search_checks.csv` | `search_checks.py` |
| Uncertainty samples | `mc_draws.csv`, `mc_bands.csv`, `mc_mixes.csv` | `uncertainty.py` |
| Dispatch with perfect foresight (S5.3) | `design_dispatch/CS1_bound.csv` | `design_dispatch.py --test bound` |
| Appendix B.3, more designs at fixed unit counts | `design_dispatch/CS*_counts.csv`, `CS*_alternatives.csv.gz`, `CS*_fleet_ranking.csv` | `design_dispatch.py --test fleets`, then `rank` |
| Appendix B.3, searches without a limit on designs | `design_dispatch/unrestricted_*.csv` | `unrestricted.py`, see `run_all.sh` |

## Supplementary Data S1 and S2

`supplementary_data/` holds both files as submitted. No script writes them. Their columns are copies of the results below
with other names, and every value was compared with these files. S1 agreed to rounding error in the last digit. S2 agreed
exactly, except for LCOE, emissions and disagreement in part of `fixed_resources.csv`, which come from a separate replay
and agree to a relative difference of 10^-9.

| Data | Source |
| --- | --- |
| S1, `grid` | `weight_grid.csv` |
| S1, `diversity` | `diversity.csv` |
| S1, `survey_rounded` and `survey_unrounded` | `ranking_precision.csv` |
| S2 `scenario_inputs.csv` | `SENSITIVITY_SCENARIOS` in `src/mine_energy/analysis/sensitivity.py` and the cases in `scripts/run_scenarios.py` |
| S2 `scenario_results.csv` | `sensitivity.csv`, `scenario_units.csv` |
| S2 `joint_samples.csv` | `mc_draws.csv`, `stress_draws.csv` |
| S2 `pareto_fronts.csv` | `oat/`, `mc/fronts/` and `premiums/` in the archive |
| S2 `cost_ceilings.csv` | `premiums/` in the archive |
| S2 `fixed_systems.csv` | `presented.csv` |
| S2 `fixed_costs_and_polling.csv` | `presented_cost.csv`, `discount_payback.csv` |
| S2 `fixed_resources.csv` | `presented_resource.csv`, `stress_resource.csv` |
| S2 `cost_parity.csv` | `stress_breakeven.csv` |
| S2 `extended_storage.csv` | `presented_storage.csv` |
| S2 `solar_timing.csv`, `load_shape.csv`, `unit_outage.csv`, `resource_fits.csv` | Files with the same names |
| S2 `weibull_fits.csv` | `sites/*/outputs/stage1/weibull_parameters_summary.csv` |

## Notes

- **Figure S2.2.** `burnup_figure.py` draws the curves at the 36.8 kW/kg stated in the caption. The model does not read this
  figure. It uses the constant burnup in `models/nuclear.py`.
- **Table S3.1.** `scripts/fit_battery_costs.py` refits the installed cost coefficients. With the locked package versions it
  reaches the same root mean square error (USD 4.68/kWh) with coefficients within 1% of those in use.
  `lithium.fit_om_cost_model` refits the O&M coefficients.
- **Figure S4.1.** The archive holds the hypervolume at every recorded generation but not the fronts behind it.
