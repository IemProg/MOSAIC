#!/bin/bash
# E7 cached tuned pool: geneval_nokl LoRA (deployment sampler: 512 px, 40 steps, CFG 4.5), 16 images x 512 training
# prompts, shard i of 8 (array task id). Writes results/e7/pool/shard<i>.DONE.
set -euo pipefail
R="${MOSAIC_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"
I=${SLURM_ARRAY_TASK_ID:-$1}
cd "$R/code"
export PYTHONPATH="$R/code" HF_HUB_OFFLINE=1 PYTHONNOUSERSITE=1 TOKENIZERS_PARALLELISM=false
"${MOSAIC_PYTHON:-${PYTHON_BIN:-python}}" -u -m mosaic.sample --family sd35m --members geneval_nokl \
  --bench $R/results/e7/e7train512.jsonl --n 16 --batch 16 --shard $I/8
mkdir -p $R/results/e7/pool && touch $R/results/e7/pool/shard$I.DONE
