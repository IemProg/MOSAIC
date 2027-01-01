# Prompt sources (built 2026-10-24 by code/scripts — see the inline python in STATUS / regenerate with code/scripts/build_prompts.py)

| file | n | source (commit) | notes |
|---|---|---|---|
| geneval.jsonl | 553 | github.com/djghosh13/geneval `prompts/evaluation_metadata.jsonl` (af4902f) | official GenEval; `tag`, `include`, `exclude` used by the detector check; id = geneval_%04d (line order) |
| geneval200.jsonl | 200 | subset of geneval.jsonl | memo §7 stratification 25 single_object / 35 each of two_object, counting, colors, position, color_attr; `random.Random(0).sample` per tag |
| ocr.jsonl | 1018 | github.com/yifan123/flow_grpo `dataset/ocr/test.txt` (879042c) | Flow-GRPO text-rendering test set; `target` = text between the first pair of double quotes |
| ocr150.jsonl | 150 | subset of ocr.jsonl | the 150 longest targets (chars without spaces), ties by id (memo §7: longest first = headroom) |
| geneval2.jsonl | 800 | github.com/facebookresearch/GenEval2 `geneval2_data.jsonl` (a6e82d2) | GenEval 2 (arXiv 2512.16853); `vqa_list` for Soft-TIFA |
| drawbench_flowgrpo.jsonl | 1000 | flow_grpo `dataset/drawbench/test.txt` | Flow-GRPO's "drawbench" test file (PickScore eval prompts; NOT the original 200-prompt DrawBench) |
| smoke4.jsonl | 4 | geneval.jsonl | one single_object, counting, position, color_attr prompt for smoke tests |

Upstream clones (untrusted, read-only): ${MOSAIC_DATA}/ext/{flow_grpo,geneval,GenEval2,reward-server,mmdetection}.
T2I-CompBench: not yet added (not needed for the pilot).

## E1/E2 subsets (added 2026-10-24)
| file | n | rule |
|---|---|---|
| geneval300.jsonl | 300 | superset of geneval200: 40 single_object, 52 each of the other five tags; the geneval200 prompts plus `random.Random(1)` draws (FLUX set, PLAN §3.2) |
| ocr400.jsonl | 400 | 400 longest OCR targets (superset of ocr150) |
| geneval2_400.jsonl / geneval2_200.jsonl | 400 / 200 | GenEval2 prompts with the smallest sha256(id) (nested: the 200 are inside the 400) |
| diversity200.jsonl | 200 | proxy for "underspecified" prompts: the 200 shortest Flow-GRPO drawbench-split prompts (word count, ties by sha256(id)); to be reviewed by the plan agent |
| teaser_ocr60.jsonl | 60 | teaser mining (E10): OCR prompts with 2-3 word, 6-16 letter, letters-only targets; 60 smallest sha256("teaser"+id) |
| teaser_ge60.jsonl | 60 | teaser mining: 15 each of color_attr, counting, position, two_object, NOT in geneval200; smallest sha256("teaser"+id) |
| teaser_pick.jsonl | 1+ | prompts locked for the teaser (re-rendered at 1024 px with 8 fresh seeds: the 512 px seeds do NOT reproduce at 1024 px because the latent shape changes) |
| knobcal12.jsonl | 12 | knob calibration (particle guidance / temperature): first 3 per tag of teaser_ge60 |
| geneval_xfer150.jsonl | 150 | GenEval prompts disjoint from geneval150_e2 and teaser_ge60 (transfer set, 2026-11-16): geneval300 minus geneval150_e2 minus teaser_ge60 (135), plus 15 same-tag replacements for the teaser overlaps drawn from geneval.jsonl \ geneval300 \ teaser_ge60 with `random.Random(1116)` |
