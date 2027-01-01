<div align="center">

# Correct, but All the Same:<br>Reward-Tuned Image Models Lose Variety They Don't Have to Lose

**[Imad Eddine Marouf](https://iemprog.github.io/)**

Télécom Paris, Institut Polytechnique de Paris

[![Project Page](https://img.shields.io/badge/Project%20Page-MOSAIC-2E86C1?style=flat-square)](https://iemprog.github.io/MOSAIC/)
[![Paper PDF](https://img.shields.io/badge/Paper-PDF-b31b1b?style=flat-square)](docs/assets/MOSAIC.pdf)
[![License: MIT](https://img.shields.io/badge/License-MIT-2A9D8F?style=flat-square)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=flat-square)](pyproject.toml)

<p align="center">
  <a href="#overview">Overview</a> &nbsp;&middot;&nbsp;
  <a href="#visual-results">Visual Results</a> &nbsp;&middot;&nbsp;
  <a href="#headline-benchmarks">Headline Benchmarks</a> &nbsp;&middot;&nbsp;
  <a href="#installation">Installation</a> &nbsp;&middot;&nbsp;
  <a href="#quick-start">Quick Start</a> &nbsp;&middot;&nbsp;
  <a href="#reproducing-paper-results">Reproducibility</a> &nbsp;&middot;&nbsp;
  <a href="#repository-structure">Structure</a> &nbsp;&middot;&nbsp;
  <a href="#citation">Citation</a>
</p>

<p align="center">
  <img src="docs/assets/img/teaser.png" alt="MOSAIC Teaser: Reward tuning loses variety; MOSAIC repays most of it." width="98%">
</p>

<p align="center">
  <sub><b>Reward tuning loses variety; MOSAIC repays most of it.</b> <i>Left:</i> all boats are correct, yet the tuned model repeats two layouts while MOSAIC draws seven (1024 px renders, same settings/seeds). <i>Right:</i> on the 124 restricted prompts, the tuned model owes 39% <i>variety debt</i>; MOSAIC selects rewrites at LoRA 0.5 (LoRA 0.75 on all 150 prompts) and repays 93% at 1&times; compute.</sub>
</p>

</div>

---

## Overview

Text-to-image users generate **grids of options** ($k$ images per prompt) that should be both **correct** and **different**. Reward fine-tuning (Flow-GRPO, Flow-DPPO, Diffusion-DPO, DiffusionNFT, SRPO) raises per-image accuracy, yet correct images silently collapse onto repetitive layouts and appearances—a loss that accuracy and `pass@k` fail to detect.

* **Correct Variety ($\mathrm{Cov}_k$) & Variety Debt across 12 Public Models:** We define **correct variety** $\mathrm{Cov}_k$ (the unbiased expected number of distinct correct modes in a $k$-image grid) and **variety debt** (the equal-accuracy shortfall relative to a model drawing correct images like the base). Across **12 public reward-tuned models** (SD3.5-M, FLUX.1-dev, SDXL), **5/12** lose distinct correct images at $k=8$ (**4/12** Holm-corrected; **6/12** at $k \le 16$) vs. **0/12** `pass@8` after Holm, with variety debt reaching **39%** (and **14–20%** even under KL-regularized Flow-GRPO due to GRPO's per-prompt std-normalization KL decay).
* **Causal Prompt-Order Layout Collapse:** On two-object prompts, three independently tuned SD3.5-M models place the first-named object on the left in **46–65%** of correct images (base: **12%**). Reversing prompt order (*A and B* &rarr; *B and A*) flips left-to-right placement by **85–93%** across all four tuned models vs. **19–24%** on base models.
* **MOSAIC (Training-Free, 1× Compute):** **MOSAIC** (*Mixing Operating Settings Across Image Cells*) calibrates grid shares $s^\star$ over an architecture-adapted menu ($|\mathcal{J}| = 15\text{--}23$, or a **compact 7–8-setting menu** matching 6/6 models within $\pm 0.02\,\mathrm{Cov}_8$ at 1.9–3.0× lower calibration cost). On accuracy-only targets across 6 models, MOSAIC gains **+9% to +76%** over tuned models (**93%** of no-KL debt repaid, beating **8×** tuned best-of-$N$ at **1×** inference compute).
* **Quality-Constrained Multi-Setting Mixing:** Under $\ge 75\%$ preference-gain retention, every single rewrite setting fails the quality floor, and MOSAIC's disjoint-seed multi-setting mixes significantly beat every feasible single setting: **+1.25 ± 0.21** on FLUX.1-dev PickScore (`4T + 4 RW@0.75`) and **+0.26 ± 0.12** (PickScore) / **+0.29 ± 0.13** (HPSv2.1) on SDXL Diffusion-DPO (`6T + 2 Base`).

---

## Visual Results

<p align="center">
  <img src="docs/assets/img/qual_multimodel.jpg" alt="Multi-model qualitative results on SD3.5-M and FLUX.1-dev" width="98%">
</p>

<p align="center">
  <sub><b>MOSAIC breaks layout and counting collapse on SD3.5-M and automatically adapts to Particle Guidance on FLUX.1-dev</b> (<i>k</i> = 8 grids). <i>Rows 1–2</i> (SD3.5-M no-KL): MOSAIC (<code>RW@0.75</code>) recovers varied two-object layouts (2 &rarr; 5 distinct, 8/8 correct) and counting variety (4 &rarr; 7 distinct, 8/8 correct). <i>Row 3</i> (FLUX.1-dev GenEval): plain rewrites lose accuracy (7/8, 5 distinct), so MOSAIC switches to Particle Guidance (<code>PG &times;8</code>: 8/8 correct, 8 distinct).</sub>
</p>

<details>
<summary><b>Preference-Tuned Multi-Setting Mixing (FLUX.1-dev PickScore, SD3.5-M PickScore KL, SDXL DPO)</b></summary>
<br>
<p align="center">
  <img src="docs/assets/img/qual_pref.jpg" alt="Quality-constrained multi-setting mixing across FLUX.1-dev PickScore, SD3.5-M PickScore KL, and SDXL Diffusion-DPO" width="98%">
</p>
<p align="center">
  <sub><b>Quality-constrained multi-setting mixing recovers visual variety across all three preference-tuned backbones while preserving PickScore (&ge; 75% gap) and Soft-TIFA correctness</b> (<i>k</i> = 8, open prompts). Plain rewrites drop PickScore on FLUX.1-dev (26.2 &rarr; 24.7) or lose Soft-TIFA correctness on SD3.5-M (3/8) and SDXL DPO (3/8), whereas MOSAIC's disjoint-seed mixes (<code>4T + 4 RW@0.75</code>, <code>6T + 2 RW@0.5</code>, <code>6T + 2 Base</code>) keep 8/8 correctness, high PickScore, and 1.2–2.3&times; more distinct modes than the tuned model.</sub>
</p>
</details>

---

## Headline Benchmarks

### 1. Accuracy-Targeted MOSAIC across 6 Models ($k = 8$, Held-Out, 1× Compute)

| Reward-Tuned Model | Modal MOSAIC Choice | Tuned $\mathrm{Cov}_8$ | **MOSAIC $\mathrm{Cov}_8$ / Acc.** | Gain vs. Tuned | $\Delta$ vs. Best Ref. |
| :--- | :--- | :---: | :---: | :---: | :---: |
| SD3.5-M GenEval (no KL) | `rewr.@0.75 ×8` | 2.93 | **4.49 / 93.7%** | **+53%** (93% debt repaid) | +0.07 ± 0.16 |
| SD3.5-M GenEval (KL) | `plain rewr. ×8` | 3.87 | **4.79 / 90.3%** | **+24%** (99% debt repaid) | +0.15 ± 0.17 |
| FLUX.1-dev GenEval | `PG ×8` | 3.61 | **4.11 / 86.8%** | **+14%** | +0.21 ± 0.19 |
| FLUX.1-dev PickScore | `rewr.@0.75 ×8` | 2.97 | **5.21 / 85.4%** | **+76%** | +0.31 ± 0.45 |
| SD3.5-M PickScore (KL) | `5 Base + 3 Tuned` | 3.11 | **4.50 / 84.5%** | **+45%** | +0.42 ± 0.40 |
| SDXL Diffusion-DPO | `6 Tuned + 2 Base` | 3.92 | **4.26 / 79.7%** | **+9%** | +0.02 ± 0.15 |

### 2. Joint Soft-TIFA + $\ge 75\%$ Preference-Gain Retention ($k = 8$, Held-Out)

| Preference-Tuned Model | Modal Mix ($\ge 75\%$ Gap) | Tuned $\mathrm{Cov}_8$ | **MOSAIC $\mathrm{Cov}_8$ ($\Delta$ vs. Tuned)** | **$\Delta$ vs. Best Feasible Single** | Soft-TIFA / Pref. |
| :--- | :--- | :---: | :---: | :---: | :---: |
| FLUX.1-dev PickScore | `4 Tuned + 4 RW@0.75` | 2.97 | **4.42** (+1.45) | **+1.25 ± 0.21** | 86.3% / 23.69 Pick |
| SD3.5-M PickScore (KL) | `6 Tuned + 2 RW@0.5` | 3.11 | **4.17** (+1.06) | +0.47 ± 0.29 *(**+0.75 ± 0.36** at $\ge$50%)* | 84.5% / 23.18 Pick |
| SDXL Diffusion-DPO | `6 Tuned + 2 Base` | 3.92 | **4.23** (+0.31) / **4.24** (+0.32) | **+0.26 ± 0.12** (Pick) / **+0.29 ± 0.13** (HPS) | 80.2% / 22.39 Pick · 28.19 HPS |

<sub>Values from paper Tables 4 and S6 (50 prompt halvings; bold $\Delta$ indicates 95% paired bootstrap CI excludes 0).</sub>

---

## Installation

### 1. Core CPU Package (Auditing, Variety Debt, MOSAIC Calibration)

```bash
git clone https://github.com/IemProg/MOSAIC.git
cd MOSAIC
pip install -e .          # installs the `mosaic` library and `mosaic` CLI
pip install -e ".[dev]"   # optional analysis & pytest tools
```

### 2. Full GPU Sampling & Evaluation Environment

For generating images (SD3.5-M, FLUX.1-dev, SDXL), extracting DINOv2/CLIP embeddings, and running VLM judges (Qwen3-VL-8B Soft-TIFA):

```bash
conda create -n mosaic python=3.11 -y
conda activate mosaic
pip install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cu128
pip install -e ".[gpu,dev]"
```

Exact locked environments (including the separate `geneval` Mask2Former + PaddleOCR scorer environment and `flowgrpo` trainer environment) are documented in [code/ENV.md](code/ENV.md).

### Environment Configuration

By default, all code resolves paths relative to the repository root (`MOSAIC_ROOT`) and stores generated images and model weights under `<repo>/data_images` (or a sibling `<repo>_data` directory if present). Override with environment variables when needed:

```bash
export MOSAIC_ROOT=/path/to/MOSAIC
export MOSAIC_DATA=/path/to/mosaic_data
```

---

## Quick Start

### 1. Audit Variety Debt (`mosaic audit`)

Given per-image verdict/mode JSONL files (rows `{"id": "...", "j": 0, "correct": true, "mode": "..."}`):

```bash
mosaic audit \
  --tuned path/to/tuned_scores.jsonl \
  --base  path/to/base_scores.jsonl \
  --ks 1,2,4,8,16 \
  --bootstrap 500 \
  --out audit_report.json
```

This reports unbiased `pass@k`, unbiased correct-mode $\mathrm{Cov}_k$, paired bootstrap 95% CIs, `collapse_k` / `pass_loss_k`, and exact **variety debt** (Eq. 3) on restricted and all prompts.

### 2. Calibrate a MOSAIC Grid Recipe (`mosaic calibrate`)

Given a directory of `<setting>.jsonl` calibration tables (one file per menu setting; optional `pickscore`/`hpsv21`/`quality` field for preference retention):

```bash
# Accuracy-targeted calibration (tuned - 2 pts, +1 pt calibration safety margin)
mosaic calibrate \
  --menu-dir path/to/menu_scores/ \
  --tuned tuned --base base \
  --k 8 --target-drop 0.02 --margin 0.01 \
  --eval-halvings 50 \
  --out mosaic_recipe.json

# Quality-constrained calibration (>= 75% PickScore gain retention)
mosaic calibrate \
  --menu-dir path/to/menu_scores/ \
  --tuned tuned --base base \
  --k 8 --target-drop 0.02 --quality-retention 0.75 \
  --out mosaic_recipe_quality.json
```

### 3. Python API

```python
import numpy as np
from mosaic import coverage as cv
from mosaic import passk as pk
from mosaic.cli import audit_models, calibrate_menu, load_verdict_jsonl

# Unbiased pass@k and Cov_k on one prompt
n = 16
counts = np.array([12, 2])               # 12 in mode A, 2 in mode B, 2 incorrect
print("pass@4:", pk.pass_at_k(n, counts.sum(), 4))     # 1.000
print("Cov_4 :", cv.coverage_at_k(n, counts, 4))       # 1.454

# Calibrate a MOSAIC recipe programmatically
pools = {name: load_verdict_jsonl(f"menu/{name}.jsonl") for name in ("tuned", "base", "rw075")}
recipe = calibrate_menu(pools, tuned="tuned", base="base", k=8, target_drop=0.02)
print(recipe["recipe"]["shares"])
```

### 4. Sampling & Scoring a Menu (GPU)

```bash
# Sample paired-seed image pools across multiple settings sharing one loaded pipeline
mosaic sample --family sd35m --members "base;geneval_nokl;geneval_nokl|a=0.75;geneval_nokl|pg=0.05" \
              --bench geneval200 --n 16 --batch 8

# Score with GenEval, OCR, Soft-TIFA (Qwen3-VL), or preference models
mosaic score geneval -- --family sd35m --members base,geneval_nokl --bench geneval200
mosaic score vqa     -- --family sd35m --members base,geneval_nokl --bench diversity_v3 --task soft_tifa
mosaic score quality -- --family sd35m --members base,geneval_nokl --bench diversity_v3
```

See [code/README.md](code/README.md) for the full member specification grammar (`a=`, `vmix:`, `tsw:`, `pg=`, `ig=`, `cads=`, `eta=`, `cfg=`), timings, and SLURM wrappers.

---

## Reproducing Paper Results

* **Unit tests (CPU):**
  ```bash
  PYTHONPATH=code PYTHONNOUSERSITE=1 pytest -q code/tests
  PYTHONPATH=release/src PYTHONNOUSERSITE=1 pytest -q release/tests -m "not gpu"
  ```
* **Standalone ModeCov benchmark package:** [release/](release/) (`modecov` CLI, frozen mode protocol SHA-256 verification, leaderboard generator, and zero-tolerance audit reproduction via `release/tools/reproduce_from_bundle.py`).
* **Main analysis & calibration scripts:** [code/scripts/](code/scripts/) (`analysis_debt.py`, `analysis_portfolio.py`, `analysis_final.py`, `rev_quality_pareto.py`, `rev_calib_efficiency.py`, `rev_layout_audit.py`) and [scripts/](scripts/) (`tier2_task1_audit.py` – `tier2_task7_pref_layout.py`, `round2_polish_stats.py`).

---

## Repository Structure

| Path | Description |
| :--- | :--- |
| `code/mosaic/` | Core Python package: estimators (`passk.py`, `coverage.py`), frozen mode protocol (`modes.py`), MOSAIC CLI (`cli.py`), model/corridor samplers (`members.py`, `sample.py`, `backbones/`), verifiers & scorers (`score_*.py`, `metrics/`), and online selection (`compose/`, `highacc/`) |
| `code/tests/` | CPU unit tests (unbiased estimators, mode clustering, member switching, schedulers, `mosaic` CLI) |
| `code/scripts/`, `code/slurm/` | Experiment analysis pipelines, prompt-rewrite generators, and generic SLURM job templates |
| `scripts/` | Cross-table audit, base-support recall, compact-menu ablation, calibration margin sweep, and IIA codebook checks |
| `release/` | Standalone `modecov` benchmark package, frozen protocol hashes, and leaderboard builder |
| `configs/` | Frozen mode protocol (`modes.yaml`, `modes_calibrated.json`) and model manifests |
| `data/prompts/` | Benchmark prompt sets (GenEval, GenEval2, OCR, Diversity-v3, two-object swap probes) |
| `docs/` | Static GitHub Pages project website (`https://iemprog.github.io/MOSAIC/`) and camera-ready PDF |

---

## Citation

If you find this work or codebase useful, please cite:

```bibtex
@article{marouf2026mosaic,
  title={Correct, but All the Same: Reward-Tuned Image Models Lose Variety They Don't Have to Lose},
  author={Marouf, Imad Eddine},
  year={2026},
  url={https://iemprog.github.io/MOSAIC/}
}
```

## License

This repository's code is released under the [MIT License](LICENSE). Prompt sets and third-party model weights remain subject to their respective upstream licenses (see [release/LICENSES.md](release/LICENSES.md) and [code/MODELS.md](code/MODELS.md)).
