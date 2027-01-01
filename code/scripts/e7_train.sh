#!/bin/bash
# E7 complement adapter (patch #6): bash scripts/e7_train.sh <base|corridor> <seed> <run|smoke> [epochs=100]
#   base     : theta + Gamma            corridor : theta + 0.5 * Delta_noKL (merged, frozen) + Gamma
#   reward   : marginal coverage gain over the cached no-KL tuned pool (DINOv2 modes, tau 0.34), eps 0.1 if covered, 0 if wrong
# GenEval reward server on the same GPU (A40/L40S only: the detector has no sm_90 kernels).
set -uo pipefail
ANCHOR=$1; SEED=$2; MODE=$3; EPOCHS=${4:-100}
R="${MOSAIC_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"
DATA="${MOSAIC_DATA:-$R/data_images}"
cd "$R/code/third_party/flow_grpo"
export PYTHONNOUSERSITE=1 WANDB_MODE=disabled HF_HUB_OFFLINE=1 FLOWGRPO_GRAD_CKPT=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export E7_ANCHOR=$ANCHOR E7_ANCHOR_ALPHA=0.5 E6_SEED=$SEED FLOWGRPO_LORA_PATH=
export E7_DELTA_PATH=$(ls -d $HOME/.cache/huggingface/hub/models--jieliu--SD3.5M-FlowGRPO-GenEval-without-KL/snapshots/* | head -1)
if [ "$MODE" = smoke ]; then
  export FLOWGRPO_MAX_EPOCHS=${E7_SMOKE_EPOCHS:-3} E6_SAVE_FREQ=2
  export FLOWGRPO_SAVE_DIR="$DATA/flowgrpo_runs/e7_${ANCHOR}_smoke_${SLURM_JOB_ID:-local}"
  OUT=$R/results/e7/smoke_$ANCHOR
else
  export FLOWGRPO_MAX_EPOCHS=$EPOCHS E6_SAVE_FREQ=25 E6_AUTO_RESUME=1
  export FLOWGRPO_SAVE_DIR="$DATA/flowgrpo_runs/e7_${ANCHOR}_s$SEED"
  OUT=$R/results/e7/run_${ANCHOR}_s$SEED
fi
PORT=$((21100 + ${SLURM_JOB_ID:-0} % 800))
export E6_REWARD_URL=http://127.0.0.1:$PORT
mkdir -p $OUT $FLOWGRPO_SAVE_DIR
echo "host=$(hostname) job=${SLURM_JOB_ID:-} anchor=$ANCHOR seed=$SEED mode=$MODE epochs=$FLOWGRPO_MAX_EPOCHS save=$FLOWGRPO_SAVE_DIR lr=${E7_LR:-3e-4} beta=${E7_BETA:-0.01}"
echo "code_sha=$(cat $R/code/scripts/e7_train.sh $R/code/scripts/e6_geneval_server.py $R/code/mosaic/score_geneval.py \
  flow_grpo/mosaic_e7.py flow_grpo/mosaic_geneval.py scripts/train_sd3_e7.py config/grpo_e7.py config/grpo_e6.py config/grpo.py | sha256sum | cut -c1-16)"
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
curl -sf http://127.0.0.1:$PORT/ >/dev/null || { echo "reward server not ready"; exit 3; }
echo "reward server ready"
"${FLOWGRPO_ACCELERATE:-accelerate}" launch --config_file scripts/accelerate_configs/multi_gpu.yaml --num_processes=1 \
  --main_process_port $((31300 + ${SLURM_JOB_ID:-0} % 300)) scripts/train_sd3_e7.py --config config/grpo_e7.py:e7_geneval_sd3_1gpu
RC=$?
cp $FLOWGRPO_SAVE_DIR/e7_log.jsonl $OUT/e7_log_${SLURM_JOB_ID:-local}.jsonl 2>/dev/null
echo "E7_EXIT rc=$RC"
exit $RC
