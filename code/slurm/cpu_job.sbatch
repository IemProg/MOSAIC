#!/bin/bash
# #SBATCH --partition=cpu
#SBATCH --cpus-per-task=16
#SBATCH --mem=32G
#SBATCH --time=12:00:00
#SBATCH --output=logs/%x-%j.out
# CPU wrapper (OCR scoring with PaddleOCR CPU, analysis): sbatch -J name slurm/cpu_job.sbatch <env> <module> [args]
set -euo pipefail
ENV=$1; shift
MOD=$1; shift
MOSAIC_ROOT="${MOSAIC_ROOT:-$PWD}"
cd "$MOSAIC_ROOT/code"
export PYTHONPATH="$MOSAIC_ROOT/code"
export HF_HUB_OFFLINE=${HF_HUB_OFFLINE:-1}
export PYTHONNOUSERSITE=1
PYTHON_BIN="${PYTHON_BIN:-}"
if [[ -z "$PYTHON_BIN" ]]; then
    if [[ -n "${CONDA_EXE:-}" ]]; then
        _conda_base="$(dirname "$(dirname "$CONDA_EXE")")"
        [[ -x "$_conda_base/envs/$ENV/bin/python" ]] && PYTHON_BIN="$_conda_base/envs/$ENV/bin/python"
    fi
    PYTHON_BIN="${PYTHON_BIN:-python}"
fi
echo "host=$(hostname) env=$ENV mod=$MOD args=$*"
exec "$PYTHON_BIN" -u -m "$MOD" "$@"
