# Data sources

The MIT License covers the code. The input data belong to their providers. Terms were checked on 29 December 2026. "Not
stated" means that we found no licence for the source; check with the provider before reuse. `config.json` in each site folder and the comments beside the constants in `src/mine_energy/models/` give the source of
every other input.

## Site data

| Files | Content and provider | Source | Licence | Processing |
| --- | --- | --- | --- | --- |
| `sites/cs1_ellesmere/data/wind_months/` | Hourly wind, temperature and pressure for 2024, Eureka A, Climate ID 2401208. Environment and Climate Change Canada (ECCC) | <https://api.weather.gc.ca/collections/climate-hourly/items> | [ECCC data licence](https://climate.weather.gc.ca/prods_servs/attachment1_e.html) | Downloaded and split by month with `scripts/fetch_eccc_weather.py` |
| `sites/cs2_mayo/data/wind_months/` | The same for 2024, Mayo A, Climate ID 2100702. ECCC | <https://climate.weather.gc.ca/historical_data/search_historic_data_stations_e.html?StationID=51426&station=MAYO+A&timeframe=2> | [ECCC data licence](https://climate.weather.gc.ca/prods_servs/attachment1_e.html) | Monthly files as downloaded |
| `sites/cs3_fort_smith/data/wind_months/` | The same for 2025, Fort Smith A, Climate ID 2202201. ECCC | <https://api.weather.gc.ca/collections/climate-hourly/items> | [ECCC data licence](https://climate.weather.gc.ca/prods_servs/attachment1_e.html) | Downloaded and split by month with `scripts/fetch_eccc_weather.py` |
| `sites/*/data/temp_data/` | Mean temperature by hour and month | Derived from `wind_months/` | As above | `scripts/run_temp_prep.py` fills gaps and averages |
| `sites/cs1_ellesmere/data/solar_ghi/` | Hourly global horizontal irradiance for Eureka, 2005 to 2017. Canadian Weather Energy and Engineering Datasets (CWEEDS 2011) | The article cites <https://climate.weather.gc.ca/prods_servs/engineering_e.html>. The page used for these files was not recorded | [ECCC data licence](https://climate.weather.gc.ca/prods_servs/attachment1_e.html) | One file per year with the irradiance columns, in kJ/m2 |
| `sites/cs2_mayo/data/solar_ghi/` | Hourly irradiance (`ALLSKY_SFC_SW_DWN`), 2005 to 2017, UTC. NASA POWER | <https://power.larc.nasa.gov/api/temporal/hourly/point?parameters=ALLSKY_SFC_SW_DWN&community=RE&longitude=-135.86833&latitude=63.61639&format=CSV&time-standard=UTC> | No restrictions on use; cite the [NASA POWER Project](https://power.larc.nasa.gov/) | Header lines removed |
| `sites/cs3_fort_smith/data/solar_ghi/` | The same for 60.02 N, 111.96 W. NASA POWER | <https://power.larc.nasa.gov/api/temporal/hourly/point> | No restrictions on use; cite the [NASA POWER Project](https://power.larc.nasa.gov/) | As downloaded |
| `sites/*/config.json`, `temperatures_c` | Subsurface temperatures at six depths. Grasby, Majorowicz and Ko (2009), Geological Survey of Canada Open File 6167 | <https://emrlibrary.gov.yk.ca/gsc/open_files/6167.pdf> | Not stated | Values read from the maps by the authors |
| `sites/*/config.json`, other geothermal inputs | Temperature gradients, rock and brine properties and water levels | Listed under `sources` in each file | Not stated | Single values from the cited documents |

### Environment and Climate Change Canada data

The weather records, and the Eureka irradiance from CWEEDS, are based on Environment and Climate Change Canada data. You may
redistribute them without charge if you acknowledge the source and pass on the same conditions. Environment and Climate Change
Canada provides the data "as is", without warranty. Using them means accepting its
[licence agreement](https://climate.weather.gc.ca/prods_servs/attachment1_e.html).

## Shared data

| File in `data/` | Content and provider | Source | Licence | Processing |
| --- | --- | --- | --- | --- |
| `victor_mine_hourly_load.csv` | Hourly load of a representative day per month at the Victor Diamond Mine. Romero (2016), PhD thesis, Laurentian University, Appendix A2, Table A2-1 | <https://laurentian.scholaris.ca/items/4df6ec6a-9ec9-4a94-993c-b0d9ab0250a2> | Not stated | Table transcribed by the authors. Electricity converted from MWh to kW |
| `nrel_turbines/*.csv` | Power curves and power coefficients of four onshore reference turbines (2.3, 4, 5.5 and 7 MW). National Renewable Energy Laboratory (NREL), turbine-models | <https://doi.org/10.11578/dc.20210112.1> | BSD 3-Clause, `nrel_turbines/LICENSE.txt` | Wind speed, power and power coefficient columns |
| `cp_chebyshev_coeffs.json` | Coefficients of the power coefficient model | Derived from `nrel_turbines/` | As above | `wind.fit_chebyshev_cp` |
| `LFP_Costs_2023.csv` | Installed and O&M cost of lithium iron phosphate batteries by power and duration. Pacific Northwest National Laboratory (PNNL) | <https://www.pnnl.gov/projects/esgc-cost-performance/lithium-ion-battery> | Not stated | Table transcribed by the authors |
| `lithium_installed_model.json`, `lithium_om_model.json` | Battery cost coefficients (Table S3.1) | Derived from `LFP_Costs_2023.csv` | As above | `scripts/fit_battery_costs.py`, `lithium.fit_om_cost_model` |
| `Geothermal_Well_Costs_2025.csv` | Well cost at seven depths. Akindipe and Witter (2025), NREL/CP-5700-92793 | <https://pangea.stanford.edu/ERE/db/GeoConf/papers/SGW/2025/Akindipe.pdf> | Not stated | Values from the paper, 2024 USD |

## Outputs of the authors

`sites/*/outputs/stage1/` holds the reference first-stage designs (seed 1). They are the inputs of the sensitivity cases
and equal `premiums/*/stage1/` in the archive of saved runs. `results/` and `supplementary_data/`
were also produced by the authors.
