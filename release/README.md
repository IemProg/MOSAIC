# ModeCov: correct-mode coverage@k for reward-tuned text-to-image models

Reward fine-tuning (Flow-GRPO, DPO, DiffusionNFT, SRPO, ...) makes a text-to-image model **more often correct**.
It can also leave the model with **fewer correct ways** to draw a prompt. pass@k cannot see this, because it only
asks whether *some* image among k is correct. ModeCov measures it with a frozen, verifier-gated protocol:

* **coverage@k**: the expected number of distinct *correct modes* (layouts, styles, colours, settings, ...) among k
  images. It uses an unbiased estimator, the coverage analogue of the pass@k estimator of Chen et al. (2021).
* **collapse k**: the smallest k at which the tuned model's coverage is significantly *below* its base model's
  (95% paired prompt-bootstrap CI below 0). pass-loss k is the same test for pass@k.
* **grid accuracy**: the expected fraction of correct images in a k-image grid, reported next to coverage so that
  diversity cannot be bought with wrong images.

Correctness comes from a **held-out verifier**, i.e. one the audited model was not trained on: Soft-TIFA with
Qwen3-VL-8B-Instruct, every prompt atom P > 0.5. On a blind cross-family VLM sanity check of 50 images (automated
check, not human annotators), Soft-TIFA agrees on 92% (Cohen's kappa 0.62), against 84% (kappa 0.24) for the
GenEval detector. Mode definitions are frozen in
`protocol/configs/modes.yaml` (v1, sha256 `d28dd168…`). Statistics are frozen in
`protocol/results/audit/PROTOCOL.md`.

> Standalone ModeCov evaluation benchmark released alongside **MOSAIC**: *"Correct, but All the Same: Reward-Tuned Image Models Lose Variety They Don't Have to Lose"* (Imad Eddine Marouf). Project page: https://iemprog.github.io/MOSAIC/

## Install

```bash
pip install -e .            # CPU: estimators, statistics, leaderboard (numpy, scipy, pyyaml)
pip install -e ".[gpu]"     # + verifier (Qwen3-VL-8B, BLIP-2) and DINOv2 featurizer (torch, transformers)
```

## Quick start

```bash
# images: DIR/<prompt_id>/<j>.png, the same n (paper: 16) images per prompt; base model in BASE/ with paired seeds
modecov eval --images DIR --prompts geneval150 --verifier softtifa --reference BASE --out result.json
modecov eval --images DIR --prompts diversity_v3 --verifier softtifa          # single model, VLM-attribute modes
modecov scores --scores S.jsonl --reference-scores C.jsonl                     # CPU, precomputed verdicts
modecov prompts                                                                # list frozen prompt sets
modecov protocol --check                                                       # verify sha256 of protocol files
modecov leaderboard --summaries DIR_WITH_PAIR_SUMMARIES --out leaderboard/
```

```python
from modecov import evaluate, evaluate_verdicts
res = evaluate(images_by_prompt, prompts="geneval150", verifier="softtifa", modes="auto", reference=base_images)
res["coverage"][8]   # {'S':..., 'C':..., 'diff':..., 'diff_ci': [lo, hi], 'mosaic_heldout_gain':..., 'grid_acc_S':...}
res["collapse_k"], res["pass_loss_k"]

# CPU-only, from your own verdicts and mode keys (any hashable; None/incorrect images are in no mode):
res = evaluate_verdicts(correct_S, keys_S, reference=dict(correct=correct_C, keys=keys_C), B=1000, H=10)
```

Without `reference`, `evaluate` returns pass@k, coverage@k and accuracy of one model with bootstrap CIs. Coverage
numbers are comparable only between models that were evaluated **together**, because modes are pooled over the
models compared on a prompt. The leaderboard therefore reports each tuned model against its own base.

## Prompt sets (`protocol/data/prompts`, sha256 in `protocol/SHA256SUMS`)

| name | n | content | default verifier / modes |
|---|---|---|---|
| `geneval150` | 150 | GenEval prompts (6 tags) | Soft-TIFA, atoms built from GenEval metadata / DINOv2 clusters (tau 0.34) |
| `diversity_v3` | 150 | under-specified prompts (PartiPrompts 100, DrawBench 30, GenEval2 20) with Soft-TIFA atoms | Soft-TIFA on `vqa_list` / VLM attributes (style, setting, framing, light, open colour) |
| `diversity_v3_100` | 100 | subset for 1024 px models | as above |
| `ocr150` | 150 | Flow-GRPO text-rendering prompts | OCR criterion (precomputed only; needs PaddleOCR) / placement x case x DINOv2 |

Provenance, selection rules and licences: `DATASHEET.md`, `LICENSES.md`.

## Leaderboard

`leaderboard/LEADERBOARD.md` (markdown) and `leaderboard/leaderboard.tex` (LaTeX, supplementary) list every audited
reward-tuned model with pass@k, coverage@k, collapse k and grid accuracy under the held-out verifier. Both are
generated from the audit `summary.json` files only, and new pairs appear when their summaries land.

## Reproducibility

* `tools/reproduce_from_bundle.py`: recomputes every audit number from the released per-image verdicts and mode
  labels (`data/<pair>/{S,C}.jsonl.gz`) and checks it against `data/<pair>/summary.json` **with tolerance 0**.
  It needs only a CPU and no images.
* `tools/reproduce_audit.py` (authors' tree): re-runs the audit from the saved score files and embeddings through
  (a) the vendored audit code and (b) the public API, and checks both against the summaries with tolerance 0.
  Report: `repro/REPRO_REPORT.md`.
* `tests/`: estimators against brute-force enumeration of all k-subsets and a Monte-Carlo unbiasedness check
  (CPU); vendored code identical to the research code; protocol hashes; CLI; verifier and featurizer wrapper on 20
  fixed images (GPU, `tools/gpu_verifier_test.sh`).
* `src/modecov/_core/` is a byte-identical copy of the research code, except 4 documented substitutions (2 default
  paths, 2 docstrings), listed in `src/modecov/MANIFEST.json`. The package does not re-implement the scoring logic.
  It calls the original entry points.

## Layout

```
pyproject.toml  LICENSE (MIT)  README.md  DATASHEET.md  LICENSES.md
src/modecov/   api.py (evaluate, evaluate_verdicts)  pipeline.py  cli.py  leaderboard.py  prompts.py  provenance.py
               _core/ (vendored research code)  protocol/ (frozen configs, PROTOCOL.md, prompt sets, SHA256SUMS)
               MANIFEST.json
tools/         reproduce_from_bundle.py   (+ authors'-tree-only tools in the full repository: reproduce_audit.py,
               export_verdicts.py, sync_core.py, make_fixtures.py, gpu_verifier_test.sh, make_supp_bundle.py, anon_check.py)
tests/         test_estimators_bruteforce.py  test_core_identical.py  test_cli.py  test_verifier_fixed20.py  fixtures/
leaderboard/   LEADERBOARD.md  leaderboard.tex  leaderboard.json
data/          (bundle) per-pair per-image verdicts + mode labels + summary.json
```

## Citation

```bibtex
@article{marouf2026mosaic,
  title={Correct, but All the Same: Reward-Tuned Image Models Lose Variety They Don't Have to Lose},
  author={Marouf, Imad Eddine},
  year={2026},
  url={https://iemprog.github.io/MOSAIC/}
}
```
