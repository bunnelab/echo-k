#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"

DATASET="${1:-}"
ROLLOUT_PATH="${2:-}"
SEED="${3:-42}"
MODE="${4:-debug}"

if [[ -z "$DATASET" || -z "$ROLLOUT_PATH" ]]; then
  echo "Usage: bash benchmarks/scripts/replay_rl.sh <dataset> <rollout_path> [seed] [mode]"
  exit 1
fi

python -m benchmarks.run_strategies \
  method_name=base_rl \
  dataset_name="$DATASET" \
  method_kwargs.rollout_path="$ROLLOUT_PATH" \
  method_kwargs.mode="$MODE" \
  seed_to_run="$SEED" \
  "${@:5}"
