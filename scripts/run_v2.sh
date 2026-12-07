#!/usr/bin/env bash
# Second round of experiments (final report), start to finish.
# Run from the repo root on the GPU machine, inside tmux so it survives a dropped connection:
#
#   bash scripts/run_v2.sh                      # all stages, most important first
#   bash scripts/run_v2.sh select final         # only the stages named
#   GPUS=0,1,2,3 PER_GPU=3 bash scripts/run_v2.sh
#
# Stages:
#   select    learning rate per task size: first Adam, then Muon (needs Adam's rates)
#   final     main comparison at the selected rates, 5 new seeds, cap 200,000 steps
#   controls  Muon on every subset of query/key, value/output and MLP matrices
#   batch     batch size 32 / 128 / 512 at a short- and a long-plateau size
#   highrate  Muon at high rates at (64, 128), 5 seeds
#   split     third arm, not part of the default list: Adam with two learning rates (one for the
#             hidden matrices, one for the rest, as Muon has). Selects the rate of the hidden
#             matrices per task size, then runs 5 new seeds. Needs the results of 'select'.
#   extra     not part of the default list: runs added after looking at the final runs (rates
#             at which the loss stays low; the control at rates where every arm can finish).
#             Does not need any earlier results. See the docstring of scripts/make_grids_v2.py.
#
# 'batch' and 'highrate' do not depend on the other stages, so they can run at the same time
# on a second machine. Every stage can be restarted: finished runs are skipped.
# The script stops if a run fails, so that no rate is selected from incomplete data.
set -euo pipefail

GPUS=${GPUS:-0,1}
PER_GPU=${PER_GPU:-3}
STAGES=${*:-select final controls batch highrate}
MAX_EXTENSIONS=${MAX_EXTENSIONS:-3}

run() {
  echo "=== $(date '+%F %T')  $1"
  python scripts/run_grid.py "$1" --gpus "$GPUS" --per-gpu "$PER_GPU"
}

select_rates() {  # $1 = adamw | muon | adamw_split   $2 = adam | muon | split (grid and output folder)
  python scripts/make_grids_v2.py select --opt "$1"
  run "grids/v2_select_$2.yaml"
  python analysis/select_lr.py "out/v2_select_$2" --opt "$1"
  for _ in $(seq "$MAX_EXTENSIONS"); do
    # sizes whose best rate is the lowest or highest tried get one more rate on that side
    python scripts/make_grids_v2.py select --opt "$1" --extend
    [ -f "grids/v2_select_$2_ext.yaml" ] || break
    run "grids/v2_select_$2_ext.yaml"
    python analysis/select_lr.py "out/v2_select_$2" --opt "$1"
  done
}

for stage in $STAGES; do
  case "$stage" in
    select)
      select_rates adamw adam
      select_rates muon muon
      ;;
    final)
      python scripts/make_grids_v2.py final
      run grids/v2_final.yaml
      ;;
    controls)
      python scripts/make_grids_v2.py controls
      run grids/v2_controls.yaml
      ;;
    batch)
      python scripts/make_grids_v2.py batch
      run grids/v2_batch.yaml
      ;;
    highrate)
      python scripts/make_grids_v2.py highrate
      run grids/v2_highrate.yaml
      ;;
    extra)
      python scripts/make_grids_v2.py extra
      run grids/v2_final_extra.yaml
      run grids/v2_controls_extra.yaml
      ;;
    split)
      select_rates adamw_split split
      python scripts/make_grids_v2.py final_split
      run grids/v2_final_split.yaml
      ;;
    *)
      echo "unknown stage '$stage' (use: select final controls batch highrate split extra)" >&2
      exit 1
      ;;
  esac
done
echo "=== $(date '+%F %T')  finished: $STAGES"
