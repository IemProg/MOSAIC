#!/bin/bash
# Download model weights into the default HF cache (~/.cache/huggingface/hub).
# Usage: bash download_models.sh [group]   group in {loras, flux, scorers, sd35, extra, all}
set -u
HF="$HOME/.local/bin/uv run --with huggingface_hub hf download"
cd /tmp
G=${1:-all}
dl() { echo "=== $*"; $HF "$@" || echo "FAILED: $1"; }
if [[ $G == loras || $G == all ]]; then
  for r in jieliu/SD3.5M-FlowGRPO-GenEval jieliu/SD3.5M-FlowGRPO-GenEval-without-KL \
           jieliu/SD3.5M-FlowGRPO-Text jieliu/SD3.5M-FlowGRPO-Text-without-KL \
           jieliu/SD3.5M-FlowGRPO-PickScore jieliu/SD3.5M-FlowGRPO-PickScore-without-KL \
           shi-labs/SD3.5M-ind-expert-GenEval shi-labs/FLUX.1-dev-ind-expert-GenEval \
           Tencent-Hunyuan-Multimodal-RL/SD3.5-GenEval2-Single-Reward; do
    dl $r --include "*.json" --include "*.safetensors" --include "README.md"
  done
fi
DIFF_INC=(--include "model_index.json" --include "scheduler/*" --include "text_encoder/*" --include "text_encoder_2/*" --include "text_encoder_3/*" --include "tokenizer/*" --include "tokenizer_2/*" --include "tokenizer_3/*" --include "transformer/*" --include "vae/*")
if [[ $G == flux || $G == all ]]; then dl black-forest-labs/FLUX.1-dev "${DIFF_INC[@]}"; fi
if [[ $G == sd35 || $G == all ]]; then dl stabilityai/stable-diffusion-3.5-medium "${DIFF_INC[@]}" --exclude "*fp16*"; fi
if [[ $G == scorers || $G == all ]]; then
  dl facebook/dinov2-base --include "*.json" --include "*.safetensors"
  dl openai/clip-vit-large-patch14 --include "*.json" --include "*.safetensors" --include "*.txt"
  dl yuvalkirstain/PickScore_v1 --include "*.json" --include "*.safetensors" --include "*.txt"
  dl laion/CLIP-ViT-H-14-laion2B-s32B-b79K --include "*.json" --include "*.safetensors" --include "*.txt"
  dl THUDM/ImageReward --include "*.pt" --include "*.json"
  dl xswu/HPSv2 --include "HPS_v2.1_compressed.pt"
fi
if [[ $G == extra ]]; then
  dl CodeGoat24/FLUX.1-dev-PrefGRPO --include "model_index.json" --include "transformer/*"
  dl rockerBOO/flux.1-dev-SRPO --include "flux.1-dev-SRPO-bf16.safetensors"
  dl rockerBOO/flux.1-dev-SRPO-LoRA --include "flux_SRPO_r16.safetensors"
  dl stabilityai/stable-diffusion-xl-base-1.0 --include "model_index.json" --include "scheduler/*" --include "tokenizer/*" --include "tokenizer_2/*" --include "text_encoder/model.fp16.safetensors" --include "text_encoder/config.json" --include "text_encoder_2/model.fp16.safetensors" --include "text_encoder_2/config.json" --include "unet/config.json" --include "unet/diffusion_pytorch_model.fp16.safetensors" --include "vae/config.json" --include "vae/diffusion_pytorch_model.fp16.safetensors"
  dl madebyollin/sdxl-vae-fp16-fix --include "config.json" --include "diffusion_pytorch_model.safetensors"
  dl mhdang/dpo-sdxl-text2image-v1 --include "unet/*"
fi
