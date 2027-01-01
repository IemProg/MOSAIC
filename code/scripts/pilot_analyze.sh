#!/bin/bash
# Pilot analysis (CPU) -> results/pilot/<pair>/{summary.json,table.md,passk.png}
set -euo pipefail
R="${MOSAIC_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"
cd "$R/code"
export PYTHONPATH="$PWD" PYTHONNOUSERSITE=1
GP="${MOSAIC_PYTHON:-${PYTHON_BIN:-python}}"
O="$R/results/pilot"
# DINOv2 threshold calibration (base images only, no labels; written once, then frozen)
$GP -m mosaic.modes --calibrate --family sd35m --bench geneval200 --bench ocr150 || echo "FAILED: $GP -m mosaic.modes --calibrate --family sd35m --bench geneval200 --bench ocr150"
$GP -m mosaic.analyze --family sd35m --bench geneval200 --S geneval_kl   --C base --score geneval --out $O/geneval200__geneval_kl || echo "FAILED: $GP -m mosaic.analyze --family sd35m --bench geneval200 --S geneval_kl   --C base --score geneval --out $O/geneval200__geneval_kl"
$GP -m mosaic.analyze --family sd35m --bench geneval200 --S geneval_nokl --C base --score geneval --out $O/geneval200__geneval_nokl || echo "FAILED: $GP -m mosaic.analyze --family sd35m --bench geneval200 --S geneval_nokl --C base --score geneval --out $O/geneval200__geneval_nokl"
$GP -m mosaic.analyze --family sd35m --bench geneval200 --S geneval_nokl --C base --third geneval_kl --score geneval --out $O/geneval200__nokl_kl_base || echo "FAILED: $GP -m mosaic.analyze --family sd35m --bench geneval200 --S geneval_nokl --C base --third geneval_kl --score geneval --out $O/geneval200__nokl_kl_base"
$GP -m mosaic.analyze --family sd35m --bench ocr150     --S text_kl      --C base --score ocr     --out $O/ocr150__text_kl || echo "FAILED: $GP -m mosaic.analyze --family sd35m --bench ocr150     --S text_kl      --C base --score ocr     --out $O/ocr150__text_kl"
$GP scripts/pilot_report.py
echo PILOT_ANALYZE_DONE
