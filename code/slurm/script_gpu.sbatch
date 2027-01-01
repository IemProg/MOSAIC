#!/bin/bash
# #SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=24:00:00
#SBATCH --output=logs/%x-%j.out
# sbatch -J name -p gpu slurm/script_gpu.sbatch scripts/pilot_post.sh [args]
set -euo pipefail
MOSAIC_ROOT="${MOSAIC_ROOT:-$PWD}"
SCRIPT=$1; shift
echo "host=$(hostname) gpu=$(nvidia-smi --query-gpu=name --format=csv,noheader) script=$SCRIPT $*"
exec bash "$MOSAIC_ROOT/code/$SCRIPT" "$@"
