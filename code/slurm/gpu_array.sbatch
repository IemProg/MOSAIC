#!/bin/bash
# #SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=24:00:00
#SBATCH --output=logs/%x-%A_%a.out
# Array version of gpu_job.sbatch (use with --array=0-(N-1)%2 and mosaic.sample --shard auto/N)
# e.g. sbatch -J smp-ge0 -p gpu slurm/gpu_array.sbatch mosaic mosaic.sample --family sd35m ...
set -euo pipefail
ENV=$1; shift
MOD=$1; shift
MOSAIC_ROOT="${MOSAIC_ROOT:-$PWD}"
cd "$MOSAIC_ROOT/code"
export PYTHONPATH="$MOSAIC_ROOT/code"
export HF_HUB_OFFLINE=${HF_HUB_OFFLINE:-1}
export TOKENIZERS_PARALLELISM=false
export PYTHONNOUSERSITE=1
PYTHON_BIN="${PYTHON_BIN:-}"
if [[ -z "$PYTHON_BIN" ]]; then
    if [[ -n "${CONDA_EXE:-}" ]]; then
        _conda_base="$(dirname "$(dirname "$CONDA_EXE")")"
        [[ -x "$_conda_base/envs/$ENV/bin/python" ]] && PYTHON_BIN="$_conda_base/envs/$ENV/bin/python"
    fi
    PYTHON_BIN="${PYTHON_BIN:-python}"
fi
echo "host=$(hostname) gpu=$(nvidia-smi --query-gpu=name --format=csv,noheader) env=$ENV mod=$MOD args=$*"
exec "$PYTHON_BIN" -u -m "$MOD" "$@"
