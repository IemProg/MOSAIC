#!/bin/bash
# bash scripts/e7_eval_member.sh <base|corridor> <seed> <epoch>: sample the complement on GenEval150 (n=16), GenEval-score
# it (detector, A40/L40S), Soft-TIFA-score it (WS-M verifier_score, Qwen3-VL-8B), marker results/e7/eval/<member>.DONE
set -euo pipefail
A=$1; S=$2; E=$3; M=e7${A}s${S}ep${E}
R="${MOSAIC_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"
GP="${MOSAIC_PYTHON:-${PYTHON_BIN:-python}}"
GE="${GENEVAL_PYTHON:-python}"
cd "$R/code"
export PYTHONPATH="$R/code" HF_HUB_OFFLINE=1 PYTHONNOUSERSITE=1 TOKENIZERS_PARALLELISM=false
$GP -u scripts/e7_sample.py --anchor $A --seed $S --epoch $E
$GE -u -m mosaic.score_geneval --family sd35m --members $M --bench geneval200
$GP -u -m mosaic.metrics.verifier_score --family sd35m --bench geneval200 --members $M \
  --verifiers softtifa_qwen3vl --bs 24 || echo "softtifa failed (rc=$?)"
mkdir -p $R/results/e7/eval && touch $R/results/e7/eval/$M.DONE
echo E7_EVAL_MEMBER_DONE $M
