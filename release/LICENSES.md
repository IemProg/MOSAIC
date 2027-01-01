# Licences and what can be redistributed

Status: licence review by WS-R on 2026-10-26, done from the licence texts on the model and dataset cards and in the
downloaded repositories. **This is not legal advice.** The lead or the authors should confirm the items marked
"verify" before the camera-ready public release. The anonymous supplementary bundle contains no generated images
apart from 20 SD3.5-M test fixtures (see the end of this file).

## 1. What we release

| artefact | licence we apply | can be released? | notes |
|---|---|---|---|
| Code (`src/modecov`, `tools`, `tests`) | MIT (`LICENSE`) | **yes** | Includes a vendored copy of the authors' research code (estimators, mode protocol, audit statistics, verifier entry points). We wrote all of it. |
| Frozen protocol files (`protocol/configs/*.yaml,json`, `protocol/results/audit/PROTOCOL.md`) | MIT | **yes** | We wrote them. |
| Per-image scores, mode labels, `summary.json`, leaderboard | CC BY 4.0 | **yes** | Facts derived from model outputs. They carry no base-model licence terms. |
| Prompt sets | mixed, see §2 | **yes, with per-source licences** | diversity_v3 contains 20 GenEval2 prompts under **CC BY-NC 4.0**. |
| Generated images | per generating model, see §3 | **yes for every audited model, with conditions**; only fixtures go in the supp | Size: about 58k images (2-3 GB at 512 px; more for the 1024 px FLUX pools). Public release at camera-ready (HF dataset). |
| Model weights (bases, reward-tuned checkpoints) | not ours | **no** | We link to `repo@revision` (leaderboard). Several LoRA cards state no licence, which means all rights are reserved, so we never mirror them. |

## 2. Prompt sets

| set (file) | n | source (commit) | upstream licence | our redistribution |
|---|---|---|---|---|
| geneval150 (`geneval150_e2.jsonl`; metadata rows of `geneval200.jsonl`) | 150 | GenEval `prompts/evaluation_metadata.jsonl` (djghosh13/geneval@af4902f) | MIT | yes, keep the MIT notice |
| ocr150 (`ocr150.jsonl`) | 150 | Flow-GRPO `dataset/ocr/test.txt` (yifan123/flow_grpo@879042c) | MIT | yes, keep the MIT notice |
| diversity_v3 (`diversity_v3.jsonl`), 100 rows `source=PartiPrompts` | 100 | nateraw/parti-prompts@944b156 (Google PartiPrompts) | Apache-2.0 | yes. Our `vqa_list` atoms, `subject` and `colour_open` fields are MIT |
| diversity_v3, 30 rows `source=DrawBench` | 30 | sayakpaul/drawbench@ad794cb (Imagen DrawBench) | Apache-2.0 (HF card, checked 2026-10-26) | yes |
| diversity_v3, 20 rows `source=GenEval2` | 20 | facebookresearch/GenEval2@a6e82d2 | **CC BY-NC 4.0** | yes, non-commercial, with attribution. These rows are flagged by `source`, and a commercial user can drop them (`diversity_v3` minus GenEval2 = 130 prompts) |
| diversity_v3_100 | 100 | subset of diversity_v3 (index mod 3 != 2) | as above (13 GenEval2 rows are CC BY-NC) | yes |

The whole diversity_v3 file is distributed under the most restrictive term that applies to any of its rows (CC BY-NC
4.0 for the GenEval2 rows). Each row has `source` and `source_id`, so a user can split it.

## 3. Generated images, per model licence

| pair(s) | generating model licence | redistribution of outputs | conditions we must meet |
|---|---|---|---|
| SD3.5-M base; `sd35-*` Flow-GRPO LoRAs (jieliu/*), DiffusionNFT LoRA (worstcoder/*), Flow-DPPO LoRA (Tencent-Hunyuan-Multimodal-RL/*) | Stability AI Community License (base). The LoRA cards state no licence (Flow-GRPO code is MIT). | **yes**. Under the Community License, Stability claims no ownership of outputs, and research or non-commercial use (and commercial use under USD 1M revenue) is permitted. | Ship the Stability AI Community License and its Acceptable Use Policy with the images. The LoRAs have no licence, so their weights stay all-rights-reserved; the outputs follow the base terms (low risk, **verify** with the LoRA authors for camera-ready). |
| FLUX.1-dev base; `flux-*` LoRAs (shi-labs/*), Pref-GRPO (CodeGoat24, MIT + FLUX), SRPO (tencent/SRPO) | FLUX.1 [dev] Non-Commercial License. SRPO's LICENSE.txt reproduces these FLUX.1 [dev] terms for the weights; we found no territory clause in it. | **yes**. §2(d): "We claim no ownership rights in and to the Outputs ... You may use Output for any purpose (including for commercial purposes)". | (i) §2(e): Output must be filtered or **reviewed for unlawful or infringing content before distribution**. Our prompts are benign, but we will add an automatic NSFW filter pass and a skim of contact sheets before the public release. (ii) **AI-generated disclosure**: the dataset card states it, and every image carries a metadata tag. (iii) Pass on the restriction that the outputs may not be used to train, fine-tune or distil a model competitive with FLUX.1 [dev]. |
| SDXL base 1.0; Diffusion-DPO SDXL (mhdang/dpo-sdxl-text2image-v1) | CreativeML Open RAIL++-M | **yes**. The licensor claims no rights in outputs. | Pass on the use-based restrictions (Attachment A) to downstream users. Ship the licence text. |
| (dropped, not released) MixGRPO, DanceGRPO | Tencent "other" / no licence | not applicable | We neither sampled nor release anything from these. |

Summary: **code, protocol, prompts (per-source licences), per-image scores and mode labels, summaries and the
leaderboard can all be released now.** Images of every audited pair can be released at camera-ready under the
generating model's output terms, once the FLUX content-review and AI-disclosure conditions are met and the attached
licence texts are shipped. The weights are never redistributed.

## 4. Third-party models used by the evaluator (downloaded by the user at run time, not redistributed)

| model | role | licence |
|---|---|---|
| Qwen/Qwen3-VL-8B-Instruct | held-out verifier (Soft-TIFA), VLM-attribute modes | Apache-2.0 |
| Salesforce/blip2-flan-t5-xl | secondary verifier (VQAScore) | MIT |
| facebook/dinov2-base | DINOv2 modes | Apache-2.0 |
| GenEval detector (mmdetection Mask2Former) / PaddleOCR | training-reward verifiers (GenEval / OCR pairs; precomputed scores only) | Apache-2.0 / Apache-2.0 |

## 5. Supplementary bundle (anonymous review)

The bundle (`supp_bundle/`) contains code, protocol, prompts, per-image verdicts and mode labels for the audited
pairs, summaries, the leaderboard, and 20 SD3.5-M GenEval fixture images (10 base, 10 Flow-GRPO no-KL; Stability AI
Community License, outputs; AI-generated). It contains no FLUX or SDXL images, so the FLUX review condition does not
arise for the supp.
