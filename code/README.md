# MOSAIC: Research Code & Samplers

Code for **MOSAIC** (*"Correct, but All the Same: Reward-Tuned Image Models Lose Variety They Don't Have to Lose"*):
auditing variety debt across reward-tuned text-to-image models, running paired-seed corridor/knob/rewrite menus,
and calibrating 1×-compute inference grids.

* **Environments:** [ENV.md](ENV.md) (always set `export PYTHONNOUSERSITE=1` when using Conda envs).
* **Models & weights:** [MODELS.md](MODELS.md).
* **Prompt sets:** [../data/prompts/SOURCES.md](../data/prompts/SOURCES.md).
* **Frozen mode protocol:** [../configs/modes.yaml](../configs/modes.yaml).

## Package Layout

| Path | Role |
| :--- | :--- |
| `mosaic/cli.py` | Top-level `mosaic` CLI (`audit`, `calibrate`, `sample`, `score`) |
| `mosaic/paths.py` | Portable path resolution (`MOSAIC_ROOT`, `MOSAIC_DATA`) |
| `mosaic/members.py` | `Family` (shared pipeline per backbone with resident PEFT adapters), `MemberSpec` grammar, `Controller` |
| `mosaic/seeding.py` | Paired seeds (`seed = (sha256(prompt_id) mod 2^31)*1000 + j`), CPU latents, per-image SDE/CADS noise streams |
| `mosaic/sample.py` | Sharded, resume-safe GPU sampling → JPEGs under `$MOSAIC_DATA/images/...`, index JSONL under `results/...` |
| `mosaic/score_geneval.py` | GenEval object-detector verifier + scene signature + detections (`geneval` env, GPU) |
| `mosaic/score_ocr.py` | Flow-GRPO OCR verifier (PaddleOCR CPU) + normalized OCR key + line boxes (`geneval` env, CPU) |
| `mosaic/score_quality.py` | PickScore, ImageReward, HPSv2.1 (`geneval` env, GPU) |
| `mosaic/score_vqa.py` | Qwen3-VL-8B Soft-TIFA and VQAScore judges (`mosaic` env, GPU) |
| `mosaic/embed.py` | DINOv2 / CLIP image embeddings (`mosaic` env, GPU) |
| `mosaic/passk.py` | Unbiased `pass@k`, 2- and $m$-member portfolios, held-out split, cross-fitted oracle, bootstrap |
| `mosaic/coverage.py` | Unbiased correct-mode coverage $\text{Cov}_k$ (single setting and portfolio), clustering, Vendi score |
| `mosaic/modes.py` | Mode protocol v1 (GenEval layout × open colour; OCR placement × case × DINOv2), threshold calibration, SHA-256 |
| `mosaic/schedule.py` | Label-free novelty schedulers (Good-Turing missing mass, union novelty, alternation) |
| `mosaic/analyze.py` | Pairwise `(S, C)` evaluation → `summary.json`, `table.md`, `passk.png` |
| `mosaic/backbones/` | Multi-backbone registry (SD3.5-M, FLUX.1-dev, SDXL), audit runner, prompt-rewrite generators, VLM attributes |
| `mosaic/compose/` | Multi-setting composition rule, joint/coupled sampling baselines (CMG, APG, OSCAR) |
| `mosaic/highacc/` | High-accuracy preview selection and online rejection/filtering checks |
| `mosaic/metrics/` | Held-out verifier robustness, DreamSim/DINOv2 clustering, provenance verification |
| `scripts/` | Analysis, calibration, debt, quality-Pareto, and plotting drivers |
| `slurm/` | Generic SLURM batch templates (`gpu_job.sbatch`, `cpu_job.sbatch`, `gpu_array.sbatch`) |
| `tests/` | CPU unit tests (estimators, member switching on tiny SD3, PEFT loader, seeding, modes, schedulers, `mosaic` CLI) |
| `third_party/flow_grpo/` | Flow-GRPO training baseline patches (`PATCHES.md`) |

## Member Specification Grammar

```text
base                          frozen base model (adapters off)
<sharp>                       reward-tuned LoRA or full checkpoint (e.g., geneval_kl, geneval_nokl, text_kl)
<sharp>|a=0.75                weights corridor: LoRA scale alpha (a > 1 extrapolates)
vmix:<sharp>|a=0.5            scores corridor: v = v_B + a (v_L - v_B)  (2x NFE)
tsw:<sharp>|tau=0.4           time corridor: base for first 40% of steps, tuned after (ImageReFL)
tsw:<sharp>|tau=0.4,rev=1     reversed switch: tuned first, base after (P-GRAFT)
```

Optional comma-separated inference modifiers after `|`: `cfg=`, `eta=` (Flow-GRPO SDE noise), `temp=` (initial noise),
`cads=` (`cads_t1`, `cads_t2`, `cads_psi`), `ig=lo-hi` (interval guidance in progress $u$), `pg=` (latent particle guidance).
Use `;` to separate multiple member specs when any spec contains commas. See `mosaic/members.py:FAMILIES` and
`mosaic/backbones/registry.py` for registered backbones and checkpoints.

## Running

```bash
# From the repository root (after `pip install -e .` or setting PYTHONPATH=code):
export PYTHONPATH=$PWD/code PYTHONNOUSERSITE=1

# Unit tests (CPU)
pytest -q code/tests

# MOSAIC CLI (CPU): audit variety debt and calibrate grid shares
mosaic audit --tuned path/to/tuned.jsonl --base path/to/base.jsonl --ks 1,2,4,8,16
mosaic calibrate --menu-dir path/to/menu/ --tuned tuned --base base --k 8 --target-drop 0.02

# Sharded GPU sampling (resume-safe; multiple members share one loaded pipeline)
python -m mosaic.sample --family sd35m --members base,geneval_kl --bench geneval200 --n 16 --batch 8 --shard 0/2
# Or via SLURM (adjust -p to your cluster's GPU partition):
sbatch -J smp -p <gpu_partition> code/slurm/gpu_job.sbatch mosaic mosaic.sample \
       --family sd35m --members base,geneval_kl --bench geneval200 --n 16 --batch 8 --shard 0/2

# Scoring & embeddings
python -m mosaic.score_geneval --family sd35m --members base,geneval_kl --bench geneval200
python -m mosaic.score_ocr     --family sd35m --members base,text_kl --bench ocr150 --workers 16
python -m mosaic.score_quality --family sd35m --members base,geneval_kl --bench geneval200
python -m mosaic.score_vqa     --family sd35m --members base,geneval_kl --bench diversity_v3 --task soft_tifa
python -m mosaic.embed         --family sd35m --members base,geneval_kl --bench geneval200

# Mode calibration (once per benchmark, base images only) & MOSAIC calibration analysis (CPU)
python -m mosaic.modes --calibrate --family sd35m --bench geneval200
python code/scripts/analysis_debt.py --B 1000
python code/scripts/analysis_final.py --L geneval_nokl
```

## Timings (Single A40, bf16, steady state)

| Family | Resolution | Steps | Batch | Base (s/img) | LoRA unmerged (s/img) | Peak VRAM (GB) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| SD3.5-M | 512 | 40 | 4 | 3.47 | 3.91 | 17.3 |
| SD3.5-M | 512 | 40 | 16 | 3.29 | 3.70 | 23.4 |
| SD3.5-M | 1024 | 40 | 4 | 13.7 | 15.0 | 23.3 |
| FLUX.1-dev | 512 | 28 | 4 | 9.1 | 10.1 | 33.8 |
| FLUX.1-dev | 512 | 40 | 4 | 13.1 | 14.4 | 33.8 |
| FLUX.1-dev | 1024 | 40 | 4 | 41.6 | — | 39.5 |

`vmix` members cost 2× NFE (two forward passes per step). Scoring: GenEval ~0.2–0.4 s/img (GPU), OCR ~1 s/img/CPU core.

## Conventions

* **Paired seeds:** a member's images depend only on `(prompt_id, j, member_spec, res, steps)` (particle guidance couples a batch by design).
* **Storage layout:** small metadata/scores live under `$MOSAIC_ROOT/results/<family>/<member_tag>/<bench>[__tag]/`; images and model weights live under `$MOSAIC_DATA/{images,weights,models}/`.
* **Frozen mode protocol:** coverage numbers use [../configs/modes.yaml](../configs/modes.yaml) (SHA-256 recorded in every `summary.json`).
