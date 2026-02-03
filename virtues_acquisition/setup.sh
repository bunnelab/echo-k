#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
git submodule update --init ext/virtues ext/spora-io
python -m pip install -r virtues_acquisition/requirements.txt
python -m pip install -e ext/spora-io -e ext/virtues
if ! python -c 'import flash_attn' >/dev/null 2>&1; then
  echo "VirTues needs FlashAttention built for your CUDA/PyTorch installation."
  echo "Install it with: python -m pip install flash-attn --no-build-isolation"
  exit 1
fi
