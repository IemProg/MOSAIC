#!/bin/bash
# E7 SDE (training-sampler) pool shard: bash scripts/e7_pool_sde.sh <i>  (of 4). Marker results/e7/pool/sde_shard<i>.DONE
set -euo pipefail
R="${MOSAIC_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"
cd "$R/code"
export PYTHONNOUSERSITE=1 HF_HUB_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
"${FLOWGRPO_PYTHON:-${PYTHON_BIN:-python}}" -u scripts/e7_pool_sde.py --shard $1/4
touch $R/results/e7/pool/sde_shard$1.DONE
