#!/bin/bash
# E7 SDE pool: GenEval scores + DINOv2 embeddings + sampler-calibration diagnostic (I3). Writes results/e7/pool/SDE_POOL_DONE
set -euo pipefail
R="${MOSAIC_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"
GP="${MOSAIC_PYTHON:-${PYTHON_BIN:-python}}"
GE="${GENEVAL_PYTHON:-python}"
cd "$R/code"
export PYTHONPATH="$R/code" HF_HUB_OFFLINE=1 PYTHONNOUSERSITE=1 TOKENIZERS_PARALLELISM=false
for i in 0 1 2 3; do for t in $(seq 1 90); do [ -f $R/results/e7/pool/sde_shard$i.DONE ] && break; sleep 60; done; done
for i in 0 1 2 3; do [ -f $R/results/e7/pool/sde_shard$i.DONE ] || { echo "sde shard $i missing"; exit 4; }; done
$GE -u -m mosaic.score_geneval --family sd35m --members e7pool_sde10 --bench "$R/results/e7/e7train512.jsonl"
$GP -u -m mosaic.embed --family sd35m --members e7pool_sde10 --bench e7train512 --models dinov2
test -f "$R/results/sd35m/e7pool_sde10/e7train512/emb_dinov2.npz"
$GP -u scripts/e7_pool_diag.py
touch $R/results/e7/pool/SDE_POOL_DONE
echo E7_SDE_POOL_DONE
