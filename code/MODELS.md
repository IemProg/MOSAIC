# Models (all in the default HF cache ~/.cache/huggingface/hub; downloaded 2026-10-24 with
`code/scripts/download_models.sh <group>`; sizes = snapshot size on disk)

Licenses are from the model cards (HF `cardData.license`); "card" = see the repo card, not machine-readable.

## Generators and reward-tuned members

| family | role | repo | revision | size | license | how it is used |
|---|---|---|---|---|---|---|
| sd35m | base (keeper) | stabilityai/stable-diffusion-3.5-medium | b940f670f0ed | 15 GB (diffusers files, no fp16 duplicates) | stabilityai-ai-community (gated, accepted by user imadma) | `StableDiffusion3Pipeline`, bf16, 512 px, 40 steps, CFG 4.5 |
| sd35m | sharpener `geneval_kl` | jieliu/SD3.5M-FlowGRPO-GenEval | f821fec9af2e | 72 MB | card (MIT, Flow-GRPO) | PEFT LoRA r32/α64, adapter toggled per step |
| sd35m | `geneval_nokl` | jieliu/SD3.5M-FlowGRPO-GenEval-without-KL | 1739c5408274 | 72 MB | card | same |
| sd35m | `text_kl` | jieliu/SD3.5M-FlowGRPO-Text | 1a0e6426ac8b | 72 MB | card | same (also init of the trained corridor E6) |
| sd35m | `text_nokl` | jieliu/SD3.5M-FlowGRPO-Text-without-KL | f1feb6a24cb4 | 72 MB | card | same |
| sd35m | `pickscore_kl` | jieliu/SD3.5M-FlowGRPO-PickScore | 10c56697459b | 72 MB | card | same |
| sd35m | `pickscore_nokl` | jieliu/SD3.5M-FlowGRPO-PickScore-without-KL | e8866884a438 | 72 MB | card | same |
| sd35m | `geneval_shi` | shi-labs/SD3.5M-ind-expert-GenEval (MapReduce-LoRA paper's Flow-GRPO expert) | ac84ba7297fa | 72 MB | card | same |
| sd35m | `geneval2_dppo` | Tencent-Hunyuan-Multimodal-RL/SD3.5-GenEval2-Single-Reward (Flow-DPPO) | 36edacc16cd9 | 36 MB | card | same |
| sd35m | `nft_multi` | worstcoder/SD3.5M-DiffusionNFT-MultiReward | 9cd74949913a | 75 MB | none given | same (extra competitor) |
| flux | base | black-forest-labs/FLUX.1-dev | 3de623fc3c33 | 32 GB (diffusers files) | flux-1-dev-non-commercial | `FluxPipeline`, bf16, 512 px, 28 steps, guidance 3.5 |
| flux | `geneval_shi` | shi-labs/FLUX.1-dev-ind-expert-GenEval (Flow-GRPO LoRA, base_model FLUX.1-dev) | 4a2c2002ccd9 | 340 MB | card | PEFT LoRA r64/α128 (double+single blocks), verified to load with zero missing keys |
| flux | `srpo_lora` | rockerBOO/flux.1-dev-SRPO-LoRA (r16 extraction of tencent/SRPO) | 42e1e86a5b5e | 288 MB | other (SRPO license) | kohya-format LoRA via `load_lora_weights` (approximation of SRPO) |
| flux | full `prefgrpo` | CodeGoat24/FLUX.1-dev-PrefGRPO (transformer only) | 256aa567a04b | 23 GB | MIT | replaces the base transformer (one 24 GB transformer resident) -> endpoint / sample split only |
| flux | full `srpo` | rockerBOO/flux.1-dev-SRPO (`flux.1-dev-SRPO-bf16.safetensors`, bf16 of tencent/SRPO) | 7adc0b0d6cc5 | 23 GB | other (tencent SRPO) | same, `from_single_file` |
| sdxl | base | stabilityai/stable-diffusion-xl-base-1.0 (fp16 diffusers files) + madebyollin/sdxl-vae-fp16-fix | 462165984030 / 207b116dae70 | 6.5 GB + 0.3 GB | openrail++ / MIT | `StableDiffusionXLPipeline` fp16 |
| sdxl | full `dpo` | mhdang/dpo-sdxl-text2image-v1 (Diffusion-DPO UNet) | 7dfa0df6c53e | 9.6 GB (fp32) | openrail++ | second UNet resident -> all corridors work |

Not downloaded (found on HF, possible later): tencent/SRPO (fp32, 47.6 GB; bf16 copy above), xzyhku/flux_hpsv2.1_dancegrpo
(DanceGRPO FLUX, fp32 47.6 GB, no card), tulvgengenr/MixGRPO (FLUX, fp32 47.6 GB), zghhui/Janus-Pro-7B-GCPO-Geneval +
deepseek-ai/Janus-Pro-7B (AR pair), wookiekim/SD3.5M-SOLACE-on-FlowGRPO-* (SD3.5-M LoRAs), CostaliyA/SD3.5M-FlowGRPO-*.
No public DiverseGRPO / Max@K / DFR / GARDO / perceptual-entropy checkpoint was found on HF (search 2026-10-24).

## Scorers

| role | repo / file | revision | size | license | env |
|---|---|---|---|---|---|
| GenEval detector | Mask2Former swin-s COCO (openmmlab `mask2former_swin-s-p4-w7-224_lsj_8x2_50e_coco_20220504_001756-743b7d99.pth`) | — | 276 MB | Apache-2.0 | geneval |
| GenEval colour | open_clip ViT-L-14 `openai` (downloaded by open_clip on first use) | — | 0.9 GB | MIT | geneval |
| OCR | PaddleOCR 2.9.1 defaults: en_PP-OCRv3_det, en_PP-OCRv4_rec, ch_ppocr_mobile_v2.0_cls (from WSMD/PaddleOCR-ModelBackup) | — | 14 MB | Apache-2.0 | geneval (CPU) |
| embeddings | facebook/dinov2-base | f9e44c814b77 | 331 MB | Apache-2.0 | mosaic |
| embeddings | openai/clip-vit-large-patch14 | 32bd64288804 | 1.6 GB | MIT | mosaic |
| preference | yuvalkirstain/PickScore_v1 (+ processor laion/CLIP-ViT-H-14-laion2B-s32B-b79K) | a4e4367c6dfa / 1c2b8495b281 | 2.5 GB + 7.4 GB | MIT | geneval |
| preference | THUDM/ImageReward (ImageReward.pt, med_config.json) | 5736be03b265 | 1.7 GB | Apache-2.0 | geneval |
| preference | xswu/HPSv2 (HPS_v2.1_compressed.pt) | 697403c78157 | 1.9 GB | Apache-2.0 | geneval |
| VQA (GenEval2 Soft-TIFA, background mode) | Qwen/Qwen2.5-VL-7B-Instruct | — | — | Apache-2.0 | NOT yet downloaded |
