#!/usr/bin/env bash
# run_all.sh — Run the whole pipeline in order. Edit config.py (or export WB_* variables) first.
# Usage:  bash run_all.sh            all steps
#         bash run_all.sh 10         from step 10 on
# Workers for the two long parallel steps (04 Ma, 05 DEM); each worker uses one core.
set -euo pipefail
cd "$(dirname "$0")"
FROM=$((10#${1:-0}))                    # 10# so that 08 and 09 are read as decimal
NW_MA=${NW_MA:-4}
NW_DEM=${NW_DEM:-4}
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-1}   # avoid thread oversubscription
mkdir -p logs

step () {   # step <number> <command...>
  local n=$1; shift
  if (( 10#$n >= FROM )); then
    echo "=== step $n: $* ($(date +%H:%M))"
    "$@" > "logs/$n.log" 2>&1 || { echo "step $n failed; see logs/$n*.log"; exit 1; }
    tail -n 3 "logs/$n.log"
  fi
}
workers () {   # workers <script> <n> : run n workers in parallel and wait for all
  local s=$1 n=$2 pids=() k rc=0
  for ((k = 0; k < n; k++)); do python3 "$s" "$k" "$n" > "logs/${s%.py}_$k.log" 2>&1 & pids+=($!); done
  for p in "${pids[@]}"; do wait "$p" || rc=1; done
  return $rc                            # fail the step if any worker failed
}

step 00 python3 00_get_sites.py
step 01 python3 01_get_measurements.py
step 02 python3 02_water_mask.py
step 03 python3 03_maps_5km.py
step 04 workers 04_ma.py "$NW_MA"
step 05 workers 05_dem.py "$NW_DEM"
step 06 python3 06_climate.py
step 07 python3 07_landcover.py
step 08 python3 08_features.py
step 09 python3 09_obs_wells.py
step 10 python3 10_domain.py
step 11 python3 11_synthetic.py
step 12 python3 12_ml_aoa.py
step 13 python3 13_grid30.py
step 14 python3 14_synthetic30.py
step 15 python3 15_real.py
step 16 python3 16_native.py
step 17 python3 17_robust.py
step 18 python3 18_figs_synthetic.py
step 19 python3 19_synthetic_reweight.py
step 20 python3 20_fig_truth_ranking.py WTM2025
step 21 python3 21_fig_reported_vs_true.py cells
step 22 python3 22_fig_depth_measured.py
step 23 python3 23_representation.py
step 24 python3 24_spread_zones.py
step 25 python3 25_fig_rank_ratio.py
step 26 python3 26_fig_depth_cells.py
echo "all done"
