#!/bin/bash
# E7 pool post-processing: GenEval scores (official binary, detector; A40/L40S only) + DINOv2 embeddings of the pool.
set -euo pipefail
R="${MOSAIC_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"
cd "$R/code"
export PYTHONPATH="$R/code" HF_HUB_OFFLINE=1 PYTHONNOUSERSITE=1 TOKENIZERS_PARALLELISM=false
for i in $(seq 0 7); do
  for t in $(seq 1 60); do [ -f $R/results/e7/pool/shard$i.DONE ] && break; sleep 60; done
  [ -f $R/results/e7/pool/shard$i.DONE ] || { echo "shard $i not done"; exit 4; }
done
B=$R/results/e7/e7train512.jsonl
"${GENEVAL_PYTHON:-python}" -u -m mosaic.score_geneval --family sd35m --members geneval_nokl --bench $B
"${MOSAIC_PYTHON:-${PYTHON_BIN:-python}}" -u -m mosaic.embed --family sd35m --members geneval_nokl --bench $B --models dinov2
touch $R/results/e7/pool/POOL_DONE
echo E7_POOL_DONE
