#!/bin/bash
# <= 1 GPU-h smoke test of the ModeCov verifier wrapper on the 20 fixed images (WS-R).
# Run: bash release/tools/gpu_verifier_test.sh (on a 1-GPU host)
# Writes release/repro/verifier_test/{report.json,pytest.log,DONE}.
set -euo pipefail
REL="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
OUT="$REL/repro/verifier_test"
mkdir -p "$OUT"
PY="${PY:-${PYTHON_BIN:-python}}"
export PYTHONNOUSERSITE=1 PYTHONPATH="$REL/src" MODECOV_GPU_REPORT="$OUT/report.json" MODECOV_GPU_TEST=1
unset MOSAIC_ROOT
cd "$REL"
echo "code_sha=$($PY -c 'from modecov.provenance import code_sha; print(code_sha())')" | tee "$OUT/pytest.log"
$PY -m pytest -q -m gpu tests/test_verifier_fixed20.py -p no:cacheprovider 2>&1 | tee -a "$OUT/pytest.log"
touch "$OUT/DONE"
