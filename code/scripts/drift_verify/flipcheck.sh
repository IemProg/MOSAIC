#!/bin/bash
# Flip-invariance check of the GenEval verifier.  bash scripts/drift_verify/flipcheck.sh {smoke|run}
# Never on H100 (GenEvalScorer refuses sm_90). Never edit this file while a job runs it.
set -uo pipefail
R="${MOSAIC_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)}"
cd "$R"
export PYTHONNOUSERSITE=1 HF_HUB_OFFLINE=1 PYTHONPATH="$R/code"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
"${GENEVAL_PYTHON:-python}" -u "$R/code/scripts/drift_verify/flipcheck.py" "${1:-smoke}"
RC=$?; echo "FLIPCHECK_EXIT rc=$RC"; exit $RC
