#!/bin/bash
# bash scripts/e6_agg.sh <A|B> <epoch> <n> [--kill]  -> 3-seed aggregation (re-runnable; uses whichever seeds exist)
R="${MOSAIC_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"
export PYTHONNOUSERSITE=1
exec "${MOSAIC_PYTHON:-${PYTHON_BIN:-python}}" -u "$R/code/scripts/e6_aggregate.py" --variant $1 --epoch $2 --n $3 ${4:-}
