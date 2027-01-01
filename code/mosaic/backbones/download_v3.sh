#!/bin/bash
# WS-B (audit v3) checkpoint downloads into ${MOSAIC_DATA}/models/<org>--<repo>/ (untrusted data:
# weights + configs only, never code; no trust_remote_code). Pinned revisions = configs/models_v3.yaml.
#   bash download_v3.sh small | srpo | mixgrpo | dancegrpo | sd15dpo
set -u
M="${MOSAIC_DATA:-../data_images}/models"
HF="${HF_CLI:-uv run --with huggingface_hub hf download}"
cd /tmp
dl() { local repo=$1 rev=$2; shift 2; local d=$M/${repo/\//--}; mkdir -p "$d"; echo "=== $repo@$rev -> $d";
       $HF "$repo" --revision "$rev" --local-dir "$d" "$@" && echo "OK $repo" || echo "FAILED: $repo"; }
G=${1:-small}
if [[ $G == small ]]; then
  for r in "shi-labs/FLUX.1-dev-ind-expert-PickScore f311d3a612e6ead26fa5d4b2bc5fa23bf4128552" \
           "shi-labs/FLUX.1-dev-ind-expert-OCR 396cfeef70992e74da82137e318bb9c856de8e04" "shi-labs/SD3.5M-ind-expert-PickScore 0bfcee1b2d867b36f3d3151b7813cf051e089601"; do
    set -- $r; dl $1 $2 --include "*.json" --include "*.safetensors" --include "README.md"; done
fi
[[ $G == srpo ]] && dl tencent/SRPO 1fb5c8025b3b7627323571e38c93e2bbba597432 --include "diffusion_pytorch_model.safetensors" --include "README.md" --include "LICENSE.txt"
[[ $G == mixgrpo ]] && dl tulvgengenr/MixGRPO ba3af8d0ba0118225b353b289729b51650135af9 --include "diffusion_pytorch_model.safetensors" --include "README.md" --include "License.txt"
[[ $G == dancegrpo ]] && dl xzyhku/flux_hpsv2.1_dancegrpo 3826246b01583e3f70d74d9881e54b11ea83753f --include "checkpoint-ema-300-0/*" --include "README.md"
[[ $G == sd15dpo ]] && dl mhdang/dpo-sd1.5-text2image-v1 66867e753736784565604ee38829e5039c8b85e7 --include "unet/*" --include "README.md"
