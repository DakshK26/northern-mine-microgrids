# northern-mine-microgrids

Model code, input data and results for

> D. Khanna, K. Kardam, M. Xu. *Renewable energy integration for remote mines in Northern Canada: A data-driven,
> multi-objective evolutionary framework.* Under revision at *Applied Energy*.

The framework designs microgrids that replace diesel at an off-grid mine. The first stage designs wind turbines and
binary geothermal plants for the resource at a site and keeps several alternatives of each. The second stage selects
and sizes wind, solar PV, geothermal, small modular reactors, batteries and diesel backup with NSGA-II, dispatching
every candidate over 8,760 hours. Its objectives are the levelized cost of electricity (LCOE), life-cycle greenhouse
gas emissions and social disagreement.

This repository holds everything except the raw output of the searches. That output is a separate download (32 MB):
<https://github.com/DakshK26/northern-mine-microgrids/releases/download/v1.0.0/mine_microgrid_runs.tar.xz>

## Install

Python 3.11 to 3.13 and [uv](https://docs.astral.sh/uv/) are required, on Linux or macOS. `uv.lock` pins the versions used for the paper.

```bash
git clone https://github.com/DakshK26/northern-mine-microgrids
cd northern-mine-microgrids
uv sync
```

## Quick check

```bash
uv run pytest                        # about 3 minutes
uv run python scripts/run_stage1.py --site cs3 --out-dir /tmp/stage1    # designs components for Fort Smith
```

`results/` already contains the numbers behind every table and figure, so nothing has to be rerun to inspect them.
[docs/EXHIBITS.md](docs/EXHIBITS.md) lists the file for each one.

## Reproduce the tables and figures from the saved runs

Unpack the archive in the root of the repository. It creates `runs/final_v3/` and `runs/unrestricted_v3/`.

```bash
curl -LO https://github.com/DakshK26/northern-mine-microgrids/releases/download/v1.0.0/mine_microgrid_runs.tar.xz
tar -xJf mine_microgrid_runs.tar.xz
analysis/run_all.sh                          # rewrites results/, about 5 minutes on 15 cores
analysis/run_all.sh runs/final_v3 /tmp/new   # or write elsewhere and compare
```

Each script in `analysis/` can also be run alone. Its docstring says what it reads and writes.

## Rerun the optimization

The searches in the paper took thousands of core-hours on a cluster. [docs/WORKFLOW.md](docs/WORKFLOW.md) gives the
order, the commands and the settings. Every script accepts a smaller population and number of generations for a trial
run on a laptop.

## Layout

| Folder | Contents |
| --- | --- |
| `src/mine_energy/` | Component models, hourly dispatch, both optimization stages, scenarios and sampled inputs |
| `scripts/` | Entry points for the optimization experiments and data preparation |
| `analysis/` | Scripts that turn saved runs into `results/` |
| `data/` | Inputs shared by the sites: mine load, turbine curves, battery and drilling costs |
| `sites/<site>/` | Site settings with sources (`config.json`), weather data and reference first-stage designs |
| `results/` | Results behind the article and supplement, with `tables/` and `figures/` |
| `supplementary_data/` | Supplementary Data S1 and S2 as submitted |
| `tests/` | Checks of the models, the searches and the saved results |
| `docs/` | [Exhibits](docs/EXHIBITS.md), [data sources](docs/DATA_SOURCES.md) and [workflow](docs/WORKFLOW.md) |

## Site codes and units

| Code | Folder | Site |
| --- | --- | --- |
| CS1 | `cs1_ellesmere` | Ellesmere Island, Nunavut (Eureka) |
| CS2 | `cs2_mayo` | Mayo, Yukon |
| CS3 | `cs3_fort_smith` | Fort Smith, Northwest Territories |

All sites use the same demand of 119,729,980 kWh per year. Costs are in 2024 USD and LCOE is in USD/kWh unless a column
name contains `cents`. Emissions are in g CO2e/kWh of demand. Social disagreement and supply shares are percentages, and
shares count electricity delivered through the battery after losses. PV area is in km2, rated power in MW unless the
column name says kW, and battery energy is nominal MWh.

## Cite

Cite the article and, if you use the code or data, this repository. [CITATION.cff](CITATION.cff) has the details.

## Licence

The code is under the [MIT License](LICENSE). The input data come from third parties and keep their own terms. See
[docs/DATA_SOURCES.md](docs/DATA_SOURCES.md).
