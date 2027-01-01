#!/bin/bash
# bash scripts/e6_eval_seed.sh <A|B> <seed> <kill|full> <epoch>  -> e6_eval2.sh with the seed's prefix and checkpoint dir
V=$1; S=$2; MODE=$3; EP=$4
R="${MOSAIC_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"
DATA="${MOSAIC_DATA:-$R/data_images}"
D="$DATA/flowgrpo_runs"
if [ "$V" = A ]; then
  if [ "$S" = 0 ]; then P=e6ep; C=$D/e6_geneval/checkpoints; else P=e6s${S}ep; C=$D/e6_geneval_s$S/checkpoints; fi
else
  if [ "$S" = 0 ]; then P=e6acc; C=$D/e6acc_geneval/checkpoints; else P=e6accs${S}; C=$D/e6acc_geneval_s$S/checkpoints; fi
fi
E6_PREFIX=$P E6_CKPT_ROOT=$C exec bash "$R/code/scripts/e6_eval2.sh" $MODE $EP
