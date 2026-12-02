#!/bin/bash
# Run on the rented machine: phase 1 = full 37-level GraphCast and GraphCast_operational, January 2020.
# For each model: fetch the month's analyses (full37 ERA5 ~120 GB, HRES ~45 GB), then the water tests.
# Logs to logs/p1_<model>_<script>.log; results get the _<model> tag (see gc_common).
# Resumable: fetches skip existing files; a test is skipped when its results file exists.
set -u
cd ~/graphcast-interp
source .venv/bin/activate
export XLA_PYTHON_CLIENT_PREALLOCATE=false
M=${MONTH:-2020-01}
for model in ${MODELS:-operational full37}; do
  export GC_MODEL=$model
  python scripts/fetch_era5_month.py $M > logs/p1_${model}_fetch.log 2>&1 || { echo "fetch failed for $model"; continue; }
  run() { out=$1; shift; [ -e results/$out ] && { echo "skip $out"; return; }
          echo "$(date -u +%H:%M) $model $*"; python scripts/"$@" > logs/p1_${model}_${1%.py}.log 2>&1 || echo "FAILED: $model $*"; }
  run water_deficit_${M}_${model}.jsonl water_deficit.py $M
  run grid_skip_test_${M}_${model}.json grid_skip_test.py $M
  run var_swap_test_${M}_${model}.json var_swap_test.py $M
  run qlevel_swap_${M}_${model}.json qlevel_swap.py $M
  run perturb_shapes_${M}_${model}.json perturb_shapes.py $M
  run forecast_impact_${M}_${model}_summary.json forecast_impact.py $M 12
done
echo PHASE1DONE
