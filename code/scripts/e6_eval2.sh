#!/bin/bash
# E6 evaluation job v2 (adds E6_PREFIX: e6ep = run A, e6acc = run B with E6_CKPT_ROOT=.../e6acc_geneval/checkpoints) (1 GPU): sample trained checkpoint(s) (+ post-hoc members whose E2 pool is missing), score with the
# GenEval scorer (geneval env), analyse (CPU part, mosaic env).
#   bash scripts/e6_eval.sh kill  150      Nov 1 kill check: epoch 150, alpha in {0.5, 1}, n = 8      (~2 GPU-h)
#   bash scripts/e6_eval.sh full  300      full table: alpha in {.25,.5,.75,1}, n = 16 (k = 4, 8, 16)  (~8 GPU-h)
# Paired seeds image_seed(id, j) = pilot / E2 seeds; 512 px, 40 steps, CFG 4.5 (sd35m defaults); 100 held-out prompts.
# Env: E6_CKPT_ROOT (default the run's checkpoints dir), E6_TAG (bench tag, e.g. smoke), E6_NPROMPTS (debug).
set -euo pipefail
MODE=$1; EP=$2
R="${MOSAIC_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"
DATA="${MOSAIC_DATA:-$R/data_images}"
cd "$R/code"
export PYTHONPATH="$R/code" HF_HUB_OFFLINE=1 PYTHONNOUSERSITE=1 TOKENIZERS_PARALLELISM=false
PFX=${E6_PREFIX:-e6ep}
CK="${E6_CKPT_ROOT:-$DATA/flowgrpo_runs/e6_geneval/checkpoints}"
BENCH=$R/results/e6/geneval150_e6eval100.jsonl
TAGARG=${E6_TAG:+--tag $E6_TAG}
NP=${E6_NPROMPTS:+--n_prompts $E6_NPROMPTS}
if [ "$MODE" = kill ]; then AL=0.5,1.0; N=8; else AL=0.25,0.5,0.75,1.0; N=16; fi
echo "host=$(hostname) mode=$MODE epoch=$EP alphas=$AL n=$N ckpt=$CK tag=${E6_TAG:-}"
# post-hoc members: sampled here only if the E2 pool (geneval200, n=16) lacks them; --reuse_bench imports E2 images
EXTRA=""
for a in ${AL//,/ }; do
  [ "$a" = "1.0" ] && continue
  EXTRA="$EXTRA;geneval_kl|a=$a"
done
EXTRA=${EXTRA#;}
GP="${MOSAIC_PYTHON:-${PYTHON_BIN:-python}}"
GE="${GENEVAL_PYTHON:-python}"
$GP -u scripts/e6_sample.py --prefix $PFX --ckpt_root $CK --epochs $EP --alphas $AL --extra "$EXTRA" -- \
  --bench $BENCH --n $N --batch 8 --reuse_bench geneval200 $TAGARG $NP
M=""
for a in ${AL//,/ }; do
  if [ "$a" = "1.0" ]; then M="$M;$PFX$EP"; else M="$M;$PFX$EP|a=$a;geneval_kl|a=$a"; fi
done
M=${M#;}
$GE -u -m mosaic.score_geneval --family sd35m --members "$M" --bench $BENCH $TAGARG
if [ -z "${E6_NPROMPTS:-}" ]; then
  KILL=""; [ "$MODE" = kill ] && KILL=--kill
  $GP -u scripts/e6_analyze.py --prefix $PFX --epoch $EP --n $N --alphas $AL $KILL ${E6_TAG:+--tag $E6_TAG}
fi
touch $R/results/e6/EVAL_${PFX}_${MODE}_ep${EP}_DONE
echo E6_EVAL_DONE
