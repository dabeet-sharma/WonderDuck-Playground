#!/usr/bin/env bash
# Train the steering version, starting from the first trained policy.
#
#   experiments/basketball/train_steer.sh PATH/model_4000.pt
#
# Needs an NVIDIA GPU. About 4 hours on an RTX 3080 Ti. Checkpoints go to
# logs/rsl_rl/wonderduck_basketball/<time>_basketball_steer/ every 250 iterations.
set -euo pipefail
start="${1:?give the checkpoint of the first policy, for example model_4000.pt}"
[ -f "$start" ] || { echo "No such file: $start" >&2; exit 1; }
cd "$(dirname "$0")/../.."
uv sync --frozen
MICRODUCK_WARM_START=1 uv run train Mjlab-Basketball-Steer-Flat-Wonderduck \
  --init-checkpoint "$start" --env.scene.num-envs "${NUM_ENVS:-4096}" "${@:2}"
