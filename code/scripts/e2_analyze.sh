#!/bin/bash
# E2 analysis (CPU): bash scripts/e2_analyze.sh <bench> <L> <geneval|ocr>
set -uo pipefail
R="${MOSAIC_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"
cd "$R/code"
export PYTHONPATH="$PWD" PYTHONNOUSERSITE=1
"${MOSAIC_PYTHON:-${PYTHON_BIN:-python}}" scripts/e2_frontier.py --bench $1 --L $2 --score $3 --n 16 --ks 1,2,4,8,16
echo E2_ANALYZE_DONE
