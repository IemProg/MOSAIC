#!/bin/bash
# E6 extra seeds (lead 2026-10-26: 3 seeds). bash scripts/e6_ge_seed.sh <A|B> <seed> [epochs=150]
#   A = primary objective (as e6_ge.sh), B = accuracy variant (as e6_ge_acc.sh); seed 0 runs are cv-t-e6a2 / cv-t-e6b2.
#   E6_SEED changes prompt order, initial noise, alpha draws and torch rng; init LoRA, recipe and reward are identical.
#   Checkpoints every 25 epochs + auto-resume; save dir flowgrpo_runs/e6[acc]_geneval_s<seed>.
set -uo pipefail
V=$1; SEED=$2; EPOCHS=${3:-150}
R="${MOSAIC_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"
DATA="${MOSAIC_DATA:-$R/data_images}"
cd "$R/code/third_party/flow_grpo"
export PYTHONNOUSERSITE=1 WANDB_MODE=disabled HF_HUB_OFFLINE=1 FLOWGRPO_GRAD_CKPT=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export FLOWGRPO_LORA_PATH=$(ls -d $HOME/.cache/huggingface/hub/models--jieliu--SD3.5M-FlowGRPO-GenEval/snapshots/* | head -1)
if [ "$V" = A ]; then
  export FLOWGRPO_ALPHA_GRID=0.25,0.5,0.75,1.0 FLOWGRPO_ALPHA_LAMBDA=1.0,0.5,0,0; NAME=e6_geneval_s$SEED
elif [ "$V" = B ]; then
  export FLOWGRPO_ALPHA_GRID=0.5,0.75,1.0 FLOWGRPO_ALPHA_LAMBDA=0.25,0.25,0 FLOWGRPO_ALPHA_PROBS=0.4,0.4,0.2; NAME=e6acc_geneval_s$SEED
else echo "variant must be A or B"; exit 2; fi
export E6_SEED=$SEED FLOWGRPO_MAX_EPOCHS=$EPOCHS E6_SAVE_FREQ=25 E6_AUTO_RESUME=1
export FLOWGRPO_SAVE_DIR="$DATA/flowgrpo_runs/$NAME"
OUT=$R/results/e6/run_$NAME
PORT=$((20100 + ${SLURM_JOB_ID:-0} % 800))
export E6_REWARD_URL=http://127.0.0.1:$PORT
mkdir -p $OUT $FLOWGRPO_SAVE_DIR
echo "host=$(hostname) job=${SLURM_JOB_ID:-} variant=$V seed=$SEED epochs=$EPOCHS save=$FLOWGRPO_SAVE_DIR port=$PORT"
echo "code_sha=$(cat $R/code/scripts/e6_ge_seed.sh $R/code/scripts/e6_geneval_server.py $R/code/mosaic/score_geneval.py $R/code/mosaic/modes.py \
  flow_grpo/mosaic_geneval.py flow_grpo/mosaic_alpha.py scripts/train_sd3_e6.py config/grpo_e6.py config/grpo.py | sha256sum | cut -c1-16) modes_yaml_sha=$(sha256sum $R/configs/modes.yaml | cut -c1-16)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
PYTHONPATH="$R/code" "${GENEVAL_PYTHON:-python}" -u "$R/code/scripts/e6_geneval_server.py" --port $PORT --device cuda \
  > $OUT/server_${SLURM_JOB_ID:-local}.log 2>&1 &
SRV=$!
trap 'kill $SRV 2>/dev/null' EXIT
for i in $(seq 1 120); do
  curl -sf http://127.0.0.1:$PORT/ >/dev/null && break
  kill -0 $SRV 2>/dev/null || { echo "reward server died"; tail -30 $OUT/server_*.log; exit 3; }
  sleep 5
done
curl -sf http://127.0.0.1:$PORT/ >/dev/null || { echo "reward server not ready after 600 s"; exit 3; }
echo "reward server ready (pid $SRV)"
"${FLOWGRPO_ACCELERATE:-accelerate}" launch --config_file scripts/accelerate_configs/multi_gpu.yaml --num_processes=1 \
  --main_process_port $((30300 + ${SLURM_JOB_ID:-0} % 300)) scripts/train_sd3_e6.py --config config/grpo_e6.py:e6_geneval_sd3_1gpu
RC=$?
cp $FLOWGRPO_SAVE_DIR/e6_log.jsonl $OUT/e6_log_${SLURM_JOB_ID:-local}.jsonl 2>/dev/null
echo "E6_EXIT rc=$RC"
exit $RC
