#!/bin/bash
# #SBATCH --partition=cpu
#SBATCH --cpus-per-task=16
#SBATCH --mem=32G
#SBATCH --time=12:00:00
#SBATCH --output=logs/%x-%j.out
set -euo pipefail
MOSAIC_ROOT="${MOSAIC_ROOT:-$PWD}"
SCRIPT=$1; shift
echo "host=$(hostname) script=$SCRIPT $*"
exec bash "$MOSAIC_ROOT/code/$SCRIPT" "$@"
