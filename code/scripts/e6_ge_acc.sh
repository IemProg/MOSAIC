#!/bin/bash
# E6 ACCURACY VARIANT (run B, lead 2026-10-26): alpha ~ {0.5:0.4, 0.75:0.4, 1:0.2}, lambda = 0.25,0.25,0; same recipe/init (KL LoRA).
# alpha ~ U{0.25,0.5,0.75,1}, lambda = 1,0.5,0,0, mode-novelty bonus (modes v1 nobg), 1/alpha loss weight.
# The GenEval reward server (code/scripts/e6_geneval_server.py, geneval env) runs on the same GPU inside the job.
#   bash scripts/e6_ge_acc.sh run      300 epochs, checkpoint every 25 epochs, auto-resume from the last checkpoint
#   bash scripts/e6_ge_acc.sh smoke    3 epochs, checkpoint every 2, own save dir; writes results/e6/acc_smoke/ (timing, memory)
# Never edit this file while a job runs it (write e6_ge_v2.sh instead).
set -uo pipefail
MODE=${1:-run}
R="${MOSAIC_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"
DATA="${MOSAIC_DATA:-$R/data_images}"
cd "$R/code/third_party/flow_grpo"
export PYTHONNOUSERSITE=1 WANDB_MODE=disabled HF_HUB_OFFLINE=1 FLOWGRPO_GRAD_CKPT=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export FLOWGRPO_LORA_PATH=$(ls -d $HOME/.cache/huggingface/hub/models--jieliu--SD3.5M-FlowGRPO-GenEval/snapshots/* | head -1)
export FLOWGRPO_ALPHA_GRID=0.5,0.75,1.0 FLOWGRPO_ALPHA_LAMBDA=0.25,0.25,0 FLOWGRPO_ALPHA_PROBS=0.4,0.4,0.2
PORT=$((19100 + ${SLURM_JOB_ID:-0} % 800))
export E6_REWARD_URL=http://127.0.0.1:$PORT
if [ "$MODE" = smoke ]; then
  export FLOWGRPO_MAX_EPOCHS=${E6_SMOKE_EPOCHS:-3} E6_SAVE_FREQ=2
  export FLOWGRPO_SAVE_DIR="$DATA/flowgrpo_runs/e6acc_geneval_smoke_${SLURM_JOB_ID:-local}"
  OUT=$R/results/e6/acc_smoke
else
  export FLOWGRPO_MAX_EPOCHS=${E6_EPOCHS:-300} E6_SAVE_FREQ=25 E6_AUTO_RESUME=1
  export FLOWGRPO_SAVE_DIR="$DATA/flowgrpo_runs/e6acc_geneval"
  OUT=$R/results/e6/acc_run
fi
mkdir -p $OUT $FLOWGRPO_SAVE_DIR
echo "host=$(hostname) job=${SLURM_JOB_ID:-} mode=$MODE lora=$FLOWGRPO_LORA_PATH save=$FLOWGRPO_SAVE_DIR port=$PORT"
echo "code_sha=$(cat $R/code/scripts/e6_ge_acc.sh $R/code/scripts/e6_geneval_server.py $R/code/mosaic/score_geneval.py $R/code/mosaic/modes.py \
  flow_grpo/mosaic_geneval.py flow_grpo/mosaic_alpha.py scripts/train_sd3_e6.py config/grpo_e6.py config/grpo.py | sha256sum | cut -c1-16) modes_yaml_sha=$(sha256sum $R/configs/modes.yaml | cut -c1-16)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

# reward server (geneval env) on the same GPU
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
  --main_process_port $((29900 + ${SLURM_JOB_ID:-0} % 300)) scripts/train_sd3_e6.py --config config/grpo_e6.py:e6_geneval_sd3_1gpu
RC=$?
nvidia-smi --query-gpu=memory.used --format=csv,noheader
cp $FLOWGRPO_SAVE_DIR/e6_log.jsonl $OUT/e6_log_${SLURM_JOB_ID:-local}.jsonl 2>/dev/null
echo "E6_EXIT rc=$RC"
if [ $RC -eq 0 ] && [ "$MODE" = run ] && [ -d $FLOWGRPO_SAVE_DIR/checkpoints/checkpoint-epoch$(printf %04d $FLOWGRPO_MAX_EPOCHS) ]; then
  touch $R/results/e6/TRAIN_ACC_DONE
fi
exit $RC
