# Datasheet: ModeCov prompt sets, image pools and per-image annotations

This datasheet follows Gebru et al., "Datasheets for Datasets". It ends with a short model card for the evaluator.

## Motivation
- **Purpose.** Measure whether reward fine-tuning of text-to-image models reduces the number of *correct* ways a
  model renders a prompt (correct-mode coverage@k), separately from whether it can render it at all (pass@k).
- **Creators / funding.** Anonymous for review.

## Composition
- **Prompt sets** (`src/modecov/protocol/data/prompts`):
  - `geneval150`: 150 GenEval prompts. They are the rows of `geneval200` with index mod 8 < 6. `geneval200` is a
    stratified draw from official GenEval: 25 single_object and 35 each of two_object, counting, colors, position
    and color_attr, made with `random.Random(0).sample` per tag.
  - `diversity_v3`: 150 prompts that leave attributes open, so a model can be correct in many ways. They come from
    PartiPrompts (100), DrawBench (30) and GenEval2 (20). Each prompt has Soft-TIFA atoms (`vqa_list`, 2.15 per
    prompt on average) that state only what the prompt specifies, plus `subject` and `colour_open` (117/150 leave
    the subject's colour open). Each row records `source`, `source_id` and the source category.
  - `diversity_v3_100`: rows of diversity_v3 with index mod 3 != 2.
  - `ocr150`: the 150 Flow-GRPO OCR test prompts with the longest targets.
- **Image pools** (public at camera-ready): for each audited pair (reward-tuned model S, base model C), n = 16
  images per prompt and member. Seeds are paired: `seed = (sha256(prompt_id) mod 2^31) * 1000 + j`. Sampler
  settings follow each tuned model's recommended evaluation setting (`PROTOCOL.md`). That is about 4,800 images per
  pair, and 12 pairs are planned.
- **Per-image annotations** (`data/<pair>/{S,C}.jsonl.gz`, released now): the verdict of the primary verifier, the
  held-out verdict (GenEval pairs), and the integer pooled mode label under every frozen mode definition.
- **Personal or sensitive data.** None. Selection excluded prompts that name real persons, trademarks or famous
  artworks (Salvador Dali, Darth Vader, Burger King, Mona Lisa, Super Mario, iOS app screenshot). The images are
  synthetic.

## Collection process
- **Prompt selection** is rule-based, with no manual cherry-picking. Within each filtered source pool, prompts are
  ranked by `sha256('div_v3|' + source_id)` and the smallest ones are kept. The filters are: Parti challenge in
  {Basic, Simple Detail}, 7 categories, 2-9 words; DrawBench 6 categories, <= 14 words; GenEval2 atom_count <= 3 and
  counts in {one, two, three}, disjoint from the GenEval2 prompts used elsewhere in the paper. Builder:
  `build_div_v3.py` in the authors' research code; the raw source files are checked against SHA256SUMS.
- **Timeline.** The prompt sets and the mode protocol v1 were frozen on 2026-10-24/25, *before* any coverage number
  of the audit was computed. Later changes go to new versioned files.
- **Annotation.** Automatic, by the frozen verifiers and featurizers: Qwen3-VL-8B-Instruct Soft-TIFA (first-token
  probability summed over accepted spellings), DINOv2-base CLS clustering (agglomerative, average linkage,
  cosine distance cut at tau = 0.34, calibrated once on base-model images to 8 clusters per prompt without
  verifier labels), and Qwen3-VL closed attribute questions. A blind human hand-check of 50 seeded images agreed
  with Soft-TIFA on 46/50 (kappa 0.62). A pre-registered human counting / 2AFC study is reported in the paper.

## Preprocessing
None beyond JPEG storage (quality 92 at the native resolution). Images that fail the verifier are in no mode.

## Uses
- **Intended use.** Auditing the diversity of correct outputs of generative models, especially after
  reward-tuning / RLHF / DPO, and evaluating methods that restore it (mixing with the base model, guidance,
  sampling knobs). Always report coverage@k together with grid accuracy and pass@k.
- **Out-of-scope uses.** Ranking models by "creativity" in general. The modes are a frozen operationalisation
  (layout, colour, style, setting, framing, light, DINOv2 clusters), not a complete account of visual variety.
  Training generative models on the FLUX-generated images is not allowed (FLUX.1 [dev] licence, see LICENSES.md).
- **Known limitations.** (1) Coverage is relative: modes are pooled over the models compared on a prompt, so
  absolute coverage values from different comparisons are not comparable. (2) DINOv2 clusters at one threshold can
  over-split, and attribute modes depend on the VLM. The paper reports rank stability across >= 3 mode definitions.
  (3) The verifier has errors: 2 false accepts and 2 false rejects in the 50-image check. The GenEval detector
  over-credits GenEval-tuned models and under-credits the base, which is why the held-out verifier is primary. (4) OCR pairs have no held-out verifier yet.

## Distribution
Code under MIT. Prompt sets under the per-source licences (GenEval2 rows CC BY-NC 4.0). Annotations under CC BY
4.0. Images under each generating model's output terms. Details in `LICENSES.md`. Supplementary version: anonymous
bundle. Public version: code repository plus a dataset repository at camera-ready.

## Maintenance
Versioned protocol: a change creates `modes_v2.yaml` / `PROTOCOL_v2.md`, never an edit. The sha256 of every frozen
file is checked by `modecov protocol --check` and recorded in every result. New pairs are added to the leaderboard by
dropping their `summary.json` next to the existing ones.

---

## Model card: the ModeCov evaluator

| field | value |
|---|---|
| Verifier (primary, held-out) | Qwen/Qwen3-VL-8B-Instruct, bf16. Soft-TIFA: P(first answer token) summed over accepted spellings, per atom. Correct = all atoms > 0.5 |
| Verifier (secondary) | VQAScore with Qwen3-VL-8B (P(Yes) >= 0.7) and with BLIP-2 FlanT5-XL (P(yes) >= 0.5); thresholds pre-registered |
| Featurizers | facebook/dinov2-base CLS (L2-normalised, fp16); Qwen3-VL attribute questions (5 closed questions) |
| Estimators | unbiased pass@k / coverage@k / portfolio coverage (U-statistics over k-subsets); paired prompt bootstrap B = 1000; MOSAIC held-out split over H = 10 halvings |
| Validation | estimators equal brute-force subset averages (tests); audit numbers reproduced bit-for-bit from released verdicts; verifier hand-check kappa 0.62 |
| Compute | one GPU with >= 24 GB for the 8B VLM verifier; statistics run on a CPU |
| Failure modes | VLM verifiers can accept deformed objects and miss small text; mode counts depend on the definition; comparisons must use paired seeds and equal n |
