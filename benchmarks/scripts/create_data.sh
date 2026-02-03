#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"

DATASET="${1:-}"
SEED="${2:-}"
MINIBOONE_SOURCE="${3:-${MINIBOONE_SOURCE:-}}"

case "$DATASET" in
  mnist_14|mnist)
    python -m benchmarks.create_data.create_mnist "${SEED:-42}"
    ;;
  fmnist_14|fmnist)
    python -m benchmarks.create_data.create_fmnist "${SEED:-42}"
    ;;
  miniboone)
    OPTIONS=("seed=${SEED:-4903}")
    if [[ -n "$MINIBOONE_SOURCE" ]]; then
      if [[ -f "$MINIBOONE_SOURCE" || "$MINIBOONE_SOURCE" == *.txt ]]; then
        OPTIONS+=("raw_path=$MINIBOONE_SOURCE")
      else
        OPTIONS+=("source_dir=$MINIBOONE_SOURCE")
      fi
    fi
    python -m benchmarks.create_data.create_miniboone "${OPTIONS[@]}" "${@:4}"
    ;;
  *)
    echo "Usage: bash benchmarks/scripts/create_data.sh {mnist_14|mnist|fmnist_14|fmnist|miniboone} [seed] [miniboone_source]"
    exit 1
    ;;
esac
