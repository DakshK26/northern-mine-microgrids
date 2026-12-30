# Workflow

## 1. Inputs

The processed inputs are in the repository. Two scripts recreate the weather inputs if needed:

```bash
uv run python scripts/fetch_eccc_weather.py --help    # hourly records for Eureka and Fort Smith from the ECCC API
uv run python scripts/run_temp_prep.py --site all     # monthly temperature profiles from the hourly records
```

`fetch_eccc_weather.py` overwrites the weather files, and the agency can revise its records.

## 2. Optimization experiments

All experiments write below one folder, `$ROOT`, and must run in this order. The settings are those of the paper: 300
individuals, 12,000 generations and at most 3% of annual demand from diesel. `SITE` is `cs1_ellesmere`, `cs2_mayo` or
`cs3_fort_smith`.

```bash
ROOT=runs/new
SHARED="--root $ROOT --cores 64 --max-diesel-backup-frac 0.03"

# a. Working fluids, for each site. Then one decision for all three sites.
uv run python scripts/run_experiments.py fluids --site $SITE $SHARED
uv run python scripts/run_experiments.py decide --root $ROOT

# b. Benchmark: methods single_design, one_type, two_stage and joint, seeds 1 to 5, for each site
uv run python scripts/run_experiments.py benchmark --site $SITE --method two_stage --seed 1 --regime evaluations $SHARED
uv run python scripts/run_experiments.py benchmark --site $SITE --method two_stage --seed 1 --regime clock --seconds 900 $SHARED
uv run python scripts/run_experiments.py summarize --site $SITE --root $ROOT     # after all 40 runs of a site

# c. Cost ceilings, for each site. This also writes the reference first-stage designs used in d.
uv run python scripts/run_experiments.py premiums --site $SITE $SHARED

# d. Baseline and 110 one-at-a-time cases at three sites: tasks 0 to 332
uv run python scripts/run_scenarios.py --list
uv run python scripts/run_scenarios.py --root $ROOT --task 0 --threads 16

# e. 500 Latin hypercube samples per site, each with its own first-stage designs. Ranges of samples can run in separate jobs.
uv run python scripts/run_monte_carlo.py --root $ROOT --site $SITE --start-idx 0 --end-idx 8 --processes 4 \
    --threads 16 --max-diesel-backup-frac 0.03
```

Repeat b to e with `--unrestricted` in a second folder for the searches of Appendix B.3 that may install every retained
design, after copying `fluid_policy.json` from the first folder into it. Only `two_stage` changes in b.

A quick trial uses, for example, `--population 100 --generations 100 --cores 8`. One such benchmark run took 10 to 25 s on
a laptop with 15 cores. Its fronts are not converged, and the fluid decision can differ from the one in the paper.

Seeds are fixed. Benchmark searches use the seed in the command and scenarios use seed 1. The samples come from seed 42 and
sample *n* is searched with seed 43 + *n*. The 900 s searches depend on the speed of the machine, so a rerun does not
return identical fronts. Repeating the first stage at all three sites on a different processor and operating system
agreed with the archived designs to a relative difference below 2 x 10^-4.

## 3. Results

Each search marks one design with `is_best` in `cost_inputs.csv`, from a ranking on three objectives. The systems in the paper
come instead from the four-criterion ranking in `analysis/records.py`, with weights of 0.55, 0.10, 0.10 and 0.25.

```bash
analysis/run_all.sh $ROOT results-new
```

The script runs, in order, `compare`, `records`, `uncertainty`, `stress`, `discussion`, `timing`, `search_checks`,
`text_values`, `design_dispatch`, `unrestricted`, `tables` and `figures`. It expects `unrestricted_v3/` beside the run folder.
`design_dispatch.py --test fleets` takes about five minutes and the others take seconds.

`summarize` needs the fronts of every recorded generation, which the published archive leaves out because of their size. The
archive therefore contains its output (`convergence.csv`, `endpoints.csv` and `reference.npz`).

## 4. Compute used

The searches ran on the Trillium cluster of SciNet, on nodes with 192 cores. Every benchmark, fluid and cost ceiling run had
64 cores.

| Experiment | Runs | Run time |
| --- | --- | --- |
| Benchmark, 3.6 million evaluations | 60 | median 181 to 187 s for the two-stage methods, 516 s for the joint search |
| Benchmark, clock | 60 | 900 s |
| Uncertainty samples | 1,500 | median 191 s with four samples sharing 64 cores |
| One-at-a-time cases | 333 | not recorded, 16 threads each |
| Fluids and cost ceilings | 6 | not recorded |

The benchmark used about 1,250 core-hours, from the saved run times and 64 cores per run. The total for all experiments was
not recorded.

A Slurm array for one part of the benchmark could look like this. Adapt the resources to the cluster.

```bash
#!/bin/bash
#SBATCH --nodes=1 --ntasks=1 --cpus-per-task=64
#SBATCH --time=00:40:00
#SBATCH --array=1-5
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export NUMBA_NUM_THREADS=$SLURM_CPUS_PER_TASK
export NUMBA_CACHE_DIR=$SLURM_TMPDIR/numba MPLCONFIGDIR=$SLURM_TMPDIR/mpl
.venv/bin/python scripts/run_experiments.py benchmark --root runs/new --site cs2_mayo --method two_stage \
    --regime evaluations --seed $SLURM_ARRAY_TASK_ID --cores $SLURM_CPUS_PER_TASK --max-diesel-backup-frac 0.03
```
