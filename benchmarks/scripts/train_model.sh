#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"

DATASET="${1:-}"
SEED="${2:-42}"

case "$DATASET" in
  mnist_14|mnist)
    python -m benchmarks.train_models.mnist2 "$SEED"
    ;;
  fmnist_14|fmnist)
    python -m benchmarks.train_models.fmnist "$SEED"
    ;;
  miniboone)
    python -m benchmarks.train_models.miniboone "$SEED"
    ;;
  *)
    echo "Usage: bash benchmarks/scripts/train_model.sh {mnist_14|mnist|fmnist_14|fmnist|miniboone} [seed]"
    exit 1
    ;;
esac
