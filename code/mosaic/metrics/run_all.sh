#!/bin/bash
# CPU analyses of WS M once the verifier / embedding / VLM-attribute jobs have landed. bash code/mosaic/metrics/run_all.sh
set -u
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
MOSAIC_ROOT="${MOSAIC_ROOT:-$(cd "$SCRIPT_DIR/../../.." && pwd)}"
cd "$MOSAIC_ROOT/code"
export PYTHONNOUSERSITE=1
PY="${PYTHON_BIN:-python}"
$PY -m mosaic.metrics.verifier_analysis --B 1000 --H 10 --workers 6 > ../results/metrics/verifier/run.log 2>&1 || echo "verifier_analysis FAILED"
for V in geneval softtifa_qwen3vl; do
  $PY -m mosaic.metrics.diversity --B 1000 --verifier $V > ../results/metrics/diversity/run_$V.log 2>&1 || echo "diversity $V FAILED"
  $PY -m mosaic.metrics.modes_robustness --B 1000 --verifier $V > ../results/metrics/modes_robustness/run_$V.log 2>&1 || echo "modes_robustness $V FAILED"
done
