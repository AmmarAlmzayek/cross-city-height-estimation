#!/usr/bin/env bash
# E1 (in-domain) and E2 (direct transfer) for UNET, run on the GPU server
# from the project root, one job at a time:
#   screen -dmS e1e2 bash -c "bash scripts/run_e1e2.sh > logs/e1e2.log 2>&1"
# Optional env: STEPS (default 5000), SEEDS_E1 (default "0"), SEEDS_E2 (default "0 1"),
# MODEL (unet, dav2, bins or da3, default unet). UNET runs are named e1_*/e2_*, other
# models get a prefix, e.g. dav2_e1_NewYork_s0.
set -euo pipefail
PY=${PY:-~/miniforge3/envs/height/bin/python}  # DA3 runs: PY=~/miniforge3/envs/height-da3/bin/python
STEPS=${STEPS:-5000}
SEEDS_E1=${SEEDS_E1:-0}
SEEDS_E2=${SEEDS_E2:-"0 1"}
TARGETS="NewYork Barcelona Rio SanDiego Brasilia"
S=configs/splits
MODEL=${MODEL:-unet}
case $MODEL in
  unet) PREFIX=""; ARGS="" ;;
  bins) PREFIX="bins_"; ARGS="--model bins" ;;
  dav2) PREFIX="dav2_"; ARGS="--model dav2 --lr 5e-5 --backbone-lr-factor 0.1 --bs 4 --accum 2" ;;
  da3) PREFIX="da3_"; ARGS="--model da3 --lr 5e-5 --backbone-lr-factor 0.1 --bs 4 --accum 2" ;;
  *) echo "unknown MODEL $MODEL"; exit 1 ;;
esac
mkdir -p logs

TEST_ALL=""
for t in $TARGETS; do TEST_ALL="$TEST_ALL $S/${t}_test.txt"; done

for seed in $SEEDS_E2; do
  name=${PREFIX}e2_source_s$seed
  [ -f results/e1e2/$name/tiles.csv ] && { echo "skip $name"; continue; }
  $PY -m src.train --name $name --train $S/source_train.txt --val $S/source_val.txt \
      --seed $seed --steps $STEPS $ARGS
  $PY -m src.eval.score_run --run runs/$name --splits $TEST_ALL
done

for seed in $SEEDS_E1; do
  for t in $TARGETS; do
    name=${PREFIX}e1_${t}_s$seed
    [ -f results/e1e2/$name/tiles.csv ] && { echo "skip $name"; continue; }
    $PY -m src.train --name $name --train $S/${t}_train.txt --seed $seed --steps $STEPS $ARGS
    $PY -m src.eval.score_run --run runs/$name --splits $S/${t}_test.txt
  done
done
echo "all done"
