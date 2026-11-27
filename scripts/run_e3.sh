#!/usr/bin/env bash
# E3 few-shot: fine-tune the E2 source model (seed 0) on n target tiles
# (configs/splits/fewshot/<City>_n<n>_d<d>.txt), score on the target test half.
# Run on the GPU server from the project root:
#   screen -dmS e3 bash -c "bash scripts/run_e3.sh > logs/e3.log 2>&1"
# Recipe fixed in advance (no target validation is used): 1000 steps, warmup 50,
# cosine, effective batch 8, learning rate one third of the model's E1/E2 rate.
# Env: MODELS (default "unet dav2"), STEPS (default 1000).
set -euo pipefail
PY=${PY:-~/miniforge3/envs/height/bin/python}  # DA3 runs: PY=~/miniforge3/envs/height-da3/bin/python
STEPS=${STEPS:-1000}
MODELS=${MODELS:-"unet dav2"}
S=configs/splits
mkdir -p logs
for model in $MODELS; do
  case $model in
    unet) PREFIX=""; ARGS="--lr 1e-4" ;;
    dav2) PREFIX="dav2_"; ARGS="--model dav2 --lr 1.7e-5 --backbone-lr-factor 0.1 --bs 4 --accum 2" ;;
    da3) PREFIX="da3_"; ARGS="--model da3 --lr 1.7e-5 --backbone-lr-factor 0.1 --bs 4 --accum 2" ;;
    *) echo "unknown model $model"; exit 1 ;;
  esac
  init=runs/${PREFIX}e2_source_s0/last.pt
  for t in NewYork Barcelona SanDiego; do
    for n in 10 25; do
      for d in 0 1 2; do
        name=${PREFIX}e3_${t}_n${n}_d${d}
        [ -f results/e3/$name/tiles.csv ] && { echo "skip $name"; continue; }
        $PY -m src.train --name $name --train $S/fewshot/${t}_n${n}_d${d}.txt --init $init \
            --seed $d --steps $STEPS --warmup 50 --workers 4 --log-every 100 $ARGS
        $PY -m src.eval.score_run --run runs/$name --splits $S/${t}_test.txt --out results/e3
      done
    done
  done
done
echo "all done"
