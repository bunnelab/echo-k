#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"

SEED="${1:-42}"

bash benchmarks/scripts/train_model.sh mnist_14 "$SEED"
bash benchmarks/scripts/train_model.sh fmnist_14 "$SEED"
bash benchmarks/scripts/train_model.sh miniboone "$SEED"
