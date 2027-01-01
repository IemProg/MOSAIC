#!/bin/bash
# E7 pool DINOv2 embeddings (fix: mosaic.embed takes the bench NAME, not the path). Writes results/e7/pool/POOL_DONE.
set -euo pipefail
R="${MOSAIC_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"
cd "$R/code"
export PYTHONPATH="$R/code" HF_HUB_OFFLINE=1 PYTHONNOUSERSITE=1 TOKENIZERS_PARALLELISM=false
"${MOSAIC_PYTHON:-${PYTHON_BIN:-python}}" -u -m mosaic.embed --family sd35m --members geneval_nokl --bench e7train512 --models dinov2
test -f $R/results/sd35m/geneval_nokl/e7train512/emb_dinov2.npz
touch $R/results/e7/pool/POOL_DONE
echo E7_POOL_DONE
