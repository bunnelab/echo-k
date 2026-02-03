#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"

DATASET="${1:-mnist_14}"
SEED="${2:-42}"
EPISODE_LENGTH="${3:-10}"
TOTAL_TIMESTEPS="${4:-300000}"
ENV_NAME="${5:-base_rl_chg}"

python -m benchmarks.rl.trainer_chg \
  env_name="$ENV_NAME" \
  dataset_name="$DATASET" \
  seed="$SEED" \
  episode_length="$EPISODE_LENGTH" \
  total_timesteps="$TOTAL_TIMESTEPS" \
  "${@:6}"
