#!/usr/bin/env bash
# Regenerate every results file, table and data figure from the archive of saved runs.
# Usage: analysis/run_all.sh [run archive] [results folder]
# The defaults are runs/final_v3 and results. The unrestricted searches of Appendix B.3 are read from
# unrestricted_v3 beside the run archive. Set NUMBA_NUM_THREADS to limit the threads of design_dispatch.py.
set -euo pipefail
cd "$(dirname "$0")/.."
runs=${1:-runs/final_v3}
out=${2:-results}
unrestricted=$(dirname "$runs")/unrestricted_v3

step() { echo "== $*"; uv run python "$@"; }

for script in compare records uncertainty stress discussion timing search_checks text_values; do
    step "analysis/$script.py" "$runs" "$out"
done
for test in fleets rank dispatch bound; do
    step analysis/design_dispatch.py "$runs" "$out" --test "$test"
done
scratch=$(mktemp -d)
trap 'rm -rf "$scratch"' EXIT
step analysis/compare.py "$unrestricted" "$scratch"
step analysis/records.py "$unrestricted" "$scratch"
step analysis/unrestricted.py "$unrestricted" "$runs" "$scratch" "$out"
step analysis/tables.py "$runs" "$out"
step analysis/figures.py "$runs" "$out"
