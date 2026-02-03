#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"

SEED="${1:-42}"
MINIBOONE_SOURCE="${2:-${MINIBOONE_SOURCE:-}}"

bash benchmarks/scripts/create_data.sh mnist_14 "$SEED"
bash benchmarks/scripts/create_data.sh fmnist_14 "$SEED"
# MiniBooNE has its own historical data seed, independent of the image split seed.
bash benchmarks/scripts/create_data.sh miniboone 4903 "$MINIBOONE_SOURCE"
