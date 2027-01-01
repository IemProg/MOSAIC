#!/bin/bash
# Generic post-processing on ONE GPU (resume-safe):  bash scripts/post.sh <family> <bench> <members> <geneval|ocr|soft_tifa|vqascore> [tag]
#   GPU part: verifier (GenEval detector / Qwen3-VL) + DINOv2/CLIP embeddings + quality scores.
#   OCR verification is CPU: sbatch slurm/cpu_job.sbatch geneval mosaic.score_ocr --family F --members M --bench B --workers 16
# e.g. sbatch -J post -p gpu slurm/script_gpu.sbatch scripts/post.sh sd35m geneval200 "base;geneval_kl|a=0.5" geneval
set -euo pipefail
R="${MOSAIC_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"
cd "$R/code"
export PYTHONPATH="$PWD" PYTHONNOUSERSITE=1 HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
GE="${GENEVAL_PYTHON:-python}"; GP="${MOSAIC_PYTHON:-${PYTHON_BIN:-python}}"
F=$1; B=$2; M=$3; S=$4; T=${5:-}
TAGARG=${T:+--tag $T}
case $S in
  geneval)            $GE -W ignore -m mosaic.score_geneval --family $F --members "$M" --bench $B $TAGARG;;
  soft_tifa|vqascore) $GP -W ignore -m mosaic.score_vqa --family $F --members "$M" --bench $B --task $S $TAGARG;;
  ocr) ;;
esac
$GP -W ignore -m mosaic.embed --family $F --members "$M" --bench $B --models dinov2,clip $TAGARG
$GE -W ignore -m mosaic.score_quality --family $F --members "$M" --bench $B $TAGARG
echo POST_DONE
