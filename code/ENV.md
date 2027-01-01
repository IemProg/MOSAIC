# Environments (built 2026-10-24, driver 610.57.04 / CUDA UMD 13.3)

Always export `PYTHONNOUSERSITE=1` (packages in `~/.local/lib/python3.x` otherwise leak into the envs;
the sbatch wrappers in `slurm/` do this). Full `pip freeze` per env: `ENV_<env>.lock.txt`.

| env | python | role | key versions |
|---|---|---|---|
| `mosaic` | 3.11.17 | sampling (SD3.5-M, FLUX.1-dev, SDXL), embeddings, analysis, tests | torch 2.8.0+cu128, torchvision 0.23.0, diffusers 0.42.0, transformers 5.20.2, peft 0.21.2, accelerate 1.15.0, safetensors 0.8.0, sentencepiece 0.2.2, protobuf 7.36.2, open_clip_torch 3.3.0, timm 1.0.30, numpy 2.4.6, scipy 1.17.1, scikit-learn 1.9.1, pandas 3.1.0, matplotlib 3.11.2, pytest 9.1.1 |
| `geneval` | 3.10.16 | GenEval scorer (reward-server recipe), OCR scorer (PaddleOCR on CPU, as Flow-GRPO), quality scorers (PickScore, ImageReward, HPSv2.1) | torch 2.1.2+cu121, torchvision 0.16.2, mmcv-full 1.7.2 (openmmlab cu121/torch2.1 wheel), mmdet 2.28.2 (github 2.x, `mmcv_maximum_version='2.3.0'`, installed non-editable from `$MOSAIC_DATA/ext/mmdetection`), mmengine 0.10.7, open_clip_torch 2.31.0, clip-benchmark 1.6.1, numpy 1.26.0, opencv-python 4.11.0.86, paddlepaddle 2.6.2 (CPU), paddleocr 2.9.1, python-Levenshtein 0.27.4, transformers 4.46.3, huggingface_hub 0.36.2, image-reward 1.5 (--no-deps) + openai-clip 1.0.1, fairscale 0.4.13, hpsv2 1.2.0 (--no-deps; only the checkpoint is used) |
| `flowgrpo` | 3.10.16 | Flow-GRPO trainer (third_party/flow_grpo, trained corridor E6) | torch 2.6.0+cu124, diffusers 0.33.1, transformers 4.40.0, peft 0.10.0, accelerate 1.4.0, paddleocr 2.9.1 + paddlepaddle 2.6.2 (OCR reward), wandb 0.18.7 (run with WANDB_MODE=disabled), ml_collections 1.1.0 |

Main `mosaic` environment setup:
```
conda create -n mosaic python=3.11
pip install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cu128
pip install diffusers transformers peft accelerate sentencepiece protobuf open_clip_torch timm pandas matplotlib \
    scipy scikit-learn python-Levenshtein pytest pyyaml tqdm "setuptools<70"
```
Notes for `geneval` env: pin `transformers<4.47`, `huggingface_hub<0.37`, `accelerate<1.2`, `diffusers<0.32`,
and install `mmdet` with `pip install . --no-build-isolation` (no PEP 660 editable support).

PaddleOCR models: if the Baidu CDN (`paddleocr.bj.bcebos.com`) is unavailable, the PaddleOCR 2.9.1
default English models can be fetched from the HF mirror `WSMD/PaddleOCR-ModelBackup` (original tars, only
`inference.pdmodel`/`inference.pdiparams` extracted; the pickled `.pdiparams.info` files were NOT extracted) into
`~/.paddleocr/whl/{det/en/en_PP-OCRv3_det_infer, rec/en/en_PP-OCRv4_rec_infer, cls/ch_ppocr_mobile_v2.0_cls_infer}`;
sha256 in `$MOSAIC_DATA/untrusted/paddleocr_models/SHA256SUMS`.

Mask2Former weights: `$MOSAIC_DATA/weights/mask2former/mask2former_swin-s-p4-w7-224_lsj_8x2_50e_coco.pth`
(openmmlab download URL from the reward-server README, 275,630,991 bytes).
