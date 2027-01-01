#!/bin/bash
# Post-processing of the pilot (memo §7) on ONE GPU: GenEval scoring, embeddings, quality scores.
# OCR scoring runs on CPU (slurm/cpu_job.sbatch mosaic.score_ocr ...). Resume-safe: rerun freely.
set -euo pipefail
R="${MOSAIC_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"
cd "$R/code"
export PYTHONPATH="$PWD" PYTHONNOUSERSITE=1 HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
GE="${GENEVAL_PYTHON:-python}"
GP="${MOSAIC_PYTHON:-${PYTHON_BIN:-python}}"
WHAT=${1:-all}
if [[ $WHAT == all || $WHAT == geneval ]]; then
  $GE -W ignore -m mosaic.score_geneval --family sd35m --members base,geneval_kl,geneval_nokl --bench geneval200
  $GP -W ignore -m mosaic.embed --family sd35m --members base,geneval_kl,geneval_nokl --bench geneval200 --models dinov2,clip
  $GE -W ignore -m mosaic.score_quality --family sd35m --members base,geneval_kl,geneval_nokl --bench geneval200
fi
if [[ $WHAT == all || $WHAT == ocr ]]; then
  $GP -W ignore -m mosaic.embed --family sd35m --members base,text_kl --bench ocr150 --models dinov2,clip
  $GE -W ignore -m mosaic.score_quality --family sd35m --members base,text_kl --bench ocr150
fi
echo PILOT_POST_DONE
