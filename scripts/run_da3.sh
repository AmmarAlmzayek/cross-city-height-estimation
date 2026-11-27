#!/usr/bin/env bash
# Full DA3 set, same experiments and recipe as DAV2, ordered so a decision is
# possible early: E2 seed 0 (transfer numbers), E1 seed 0 (first gammas),
# then seed 1 of both, then E3. Uses the separate height-da3 env.
#   screen -dmS da3 bash -c "bash scripts/run_da3.sh > logs/da3.log 2>&1"
set -euo pipefail
export PY=~/miniforge3/envs/height-da3/bin/python
MODEL=da3 SEEDS_E2=0 SEEDS_E1=0 bash scripts/run_e1e2.sh
MODEL=da3 SEEDS_E2=1 SEEDS_E1=1 bash scripts/run_e1e2.sh
MODELS=da3 bash scripts/run_e3.sh
echo "da3 all done"
