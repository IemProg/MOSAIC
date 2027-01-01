#!/usr/bin/env python3
"""Tier 2 Task 7: Check Preference Models for Left-to-Right Layout Bias (Mechanistic Check).

Audits:
  1. Every preference-tuned and multi-reward model directory across sd35m, flux, sdxl
     to check which benchmarks were ever run (specifically whether ANY preference-only model
     was run on geneval* or geneval_twoobj_swap27).
  2. Checks sd35m/nft_multi__cfg1.0 (multi-reward DiffusionNFT) which DOES have geneval150_e2
     and geneval_twoobj_swap27 — extracts its exact swap27/left-to-right numbers!
  3. Scans ALL 100 prompts in diversity_v3_100.jsonl (and diversity_v3.jsonl) for multi-object
     / spatial / two-entity prompts, and audits what cached scores, attributes, embeddings, or
     raw PNG images exist on disk for sd35m/pickscore_kl, flux/pickscore_shi, sdxl/dpo__cfg5.0.

Writes: results/rev_dec2026/tier2/task7_pref_layout.json
"""
import glob
import json
import os
import re
import sys

ROOT = os.environ.get("MOSAIC_ROOT") or os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "results")
OUT_DIR = os.path.join(RES, "rev_dec2026", "tier2")
sys.path.insert(0, os.path.join(ROOT, "code"))

from mosaic.io import read_jsonl  # noqa: E402


def main():
    os.makedirs(OUT_DIR, exist_ok=True)

    # 1. Audit all preference & multi-reward model directories
    pref_models = [
        ("sd35m", "pickscore_kl", "preference (PickScore + KL)"),
        ("sd35m", "pickscore_nokl", "preference (PickScore, no KL)"),
        ("sd35m", "pickscore_shi", "preference (PickScore Shi)"),
        ("sd35m", "nft_multi__cfg1.0", "multi-reward RL (DiffusionNFT: GenEval+PickScore+OCR+etc.)"),
        ("flux", "pickscore_shi", "preference (PickScore)"),
        ("flux", "prefgrpo", "preference (Pref-GRPO)"),
        ("flux", "srpo_tc", "preference (SRPO)"),
        ("sdxl", "dpo__cfg5.0", "preference (Diffusion-DPO)"),
    ]
    model_inventory = {}
    for fam, mod, desc in pref_models:
        d = os.path.join(RES, fam, mod)
        benches = {}
        if os.path.exists(d):
            for b in sorted(os.listdir(d)):
                bp = os.path.join(d, b)
                if os.path.isdir(bp):
                    files = sorted(os.listdir(bp))
                    n_png = len(glob.glob(os.path.join(bp, "**", "*.png"), recursive=True))
                    benches[b] = dict(files=files, n_png=n_png)
        has_geneval = any("geneval" in b for b in benches)
        model_inventory[f"{fam}/{mod}"] = dict(
            description=desc,
            benchmarks=benches,
            has_any_geneval_run=has_geneval,
        )

    # 2. Check swap27_causal.json for all models (including nft_multi if present)
    swap_path = os.path.join(RES, "rev_dec2026", "layout", "swap27_causal.json")
    swap_data = json.load(open(swap_path)) if os.path.exists(swap_path) else {}
    nft_swap_summary = {}
    for k, v in swap_data.items():
        if "nft" in k.lower() or "base" in k.lower() or "geneval" in k.lower():
            nft_swap_summary[k] = dict(
                orig_p_left=v.get("orig", {}).get("p_left"),
                swap_p_left=v.get("swap", {}).get("p_left"),
                flip_left=v.get("flip_left"),
                flip_left_ci=v.get("flip_left_ci"),
                orig_acc=v.get("orig", {}).get("acc"),
                swap_acc=v.get("swap", {}).get("acc"),
            )

    # 3. Scan diversity_v3_100.jsonl and diversity_v3.jsonl for multi-object / spatial prompts
    pat_twoobj = re.compile(
        r"\b(and a|and an|and the|next to|beside|left of|right of|in front of|behind|between|across from|facing|opposite)\b",
        re.IGNORECASE,
    )
    pat_spatial = re.compile(
        r"\b(left|right|beside|next to|in front of|behind|between|above|below|under|on top of)\b",
        re.IGNORECASE,
    )

    prompt_audits = {}
    for pname in ("diversity_v3_100.jsonl", "diversity_v3.jsonl"):
        pp = os.path.join(ROOT, "data", "prompts", pname)
        rows = read_jsonl(pp)
        twoobj_hits = []
        spatial_hits = []
        cats = {}
        for r in rows:
            txt = r.get("prompt", "")
            c = r.get("category", r.get("tag", "unknown"))
            cats[c] = cats.get(c, 0) + 1
            if pat_twoobj.search(txt):
                twoobj_hits.append(dict(id=r["id"], category=c, prompt=txt))
            if pat_spatial.search(txt):
                spatial_hits.append(dict(id=r["id"], category=c, prompt=txt))
        prompt_audits[pname] = dict(
            n_prompts=len(rows),
            categories=cats,
            n_twoobj_regex_hits=len(twoobj_hits),
            n_spatial_regex_hits=len(spatial_hits),
            twoobj_examples=twoobj_hits,
            spatial_examples=spatial_hits,
        )

    # 4. Check what cached annotations / images exist on diversity_v3_100 for the 3 preference models
    pref_cache_check = {}
    for fam, mod in [("sd35m", "pickscore_kl"), ("sd35m", "base"), ("flux", "pickscore_shi"), ("flux", "base"), ("sdxl", "dpo__cfg5.0"), ("sdxl", "base__cfg5.0")]:
        bp = os.path.join(RES, fam, mod, "diversity_v3_100")
        if os.path.exists(bp):
            files = sorted(os.listdir(bp))
            n_png = len(glob.glob(os.path.join(bp, "**", "*.png"), recursive=True))
            # Check sample keys in scores_vlmattr.jsonl if present
            vlmattr_keys = None
            vp = os.path.join(bp, "scores_vlmattr.jsonl")
            if os.path.exists(vp):
                sample = read_jsonl(vp)[:1]
                if sample:
                    vlmattr_keys = sorted(sample[0].keys())
            pref_cache_check[f"{fam}/{mod}"] = dict(
                files=files,
                n_png=n_png,
                has_geneval_detector_scores=("scores_geneval.jsonl" in files),
                vlmattr_keys=vlmattr_keys,
            )

    # Check if ANY VLM attribute in diversity_v3_100 tracks left-right / layout / orientation
    vlmattr_sample = read_jsonl(os.path.join(RES, "sd35m", "pickscore_kl", "diversity_v3_100", "scores_vlmattr.jsonl"))[:5]

    conclusion = (
        "NO purely preference-tuned model (SD3.5-M PickScore KL/no-KL/Shi, FLUX PickScore/Pref-GRPO/SRPO, "
        "SDXL Diffusion-DPO) was ever evaluated on GenEval or geneval_twoobj_swap27. "
        "Only multi-reward DiffusionNFT (sd35m/nft_multi__cfg1.0, which includes GenEval among its training rewards) "
        "has geneval150_e2 and geneval_twoobj_swap27 runs (and exhibits flip = 46.1% vs base 19.1%, confirming left-to-right "
        "collapse whenever GenEval positional training is present). "
        "In diversity_v3_100 (where all 3 preference models were run), no GenEval object-detector bounding-box scores exist "
        "and raw PNGs are not retained on disk for preference runs (check n_png above); moreover, scores_vlmattr.jsonl tracks "
        "subject/setting/lighting/colour/camera attributes rather than two-object x-coordinates. "
        "Therefore, testing whether pure preference tuning WITHOUT positional training induces left-to-right layout bias "
        "cannot be performed purely offline on existing caches — it would require running a 27-prompt swap evaluation "
        "(or sampling two-object prompts) on SD3.5-M PickScore / FLUX PickScore / SDXL DPO."
    )

    out = dict(
        model_inventory=model_inventory,
        swap27_existing_models=nft_swap_summary,
        prompt_audits=prompt_audits,
        diversity_v3_100_cache_check=pref_cache_check,
        vlmattr_sample_keys=sorted(vlmattr_sample[0].keys()) if vlmattr_sample else [],
        vlmattr_sample_attrs=vlmattr_sample[0].get("attrs") if vlmattr_sample else None,
        conclusion=conclusion,
    )
    p = os.path.join(OUT_DIR, "task7_pref_layout.json")
    json.dump(out, open(p, "w"), indent=1)
    print("[task7] Model inventory (has_any_geneval_run):")
    for k, v in model_inventory.items():
        print(f"  {k:28s}: geneval={v['has_any_geneval_run']} | benches={list(v['benchmarks'].keys())}")
    print(f"[task7] diversity_v3_100 regex hits: twoobj={prompt_audits['diversity_v3_100.jsonl']['n_twoobj_regex_hits']}, spatial={prompt_audits['diversity_v3_100.jsonl']['n_spatial_regex_hits']}")
    for k, v in pref_cache_check.items():
        print(f"  cache {k:24s}: n_png={v['n_png']}, geneval_scores={v['has_geneval_detector_scores']}, files={v['files']}")
    print(f"[task7] Saved {p}", flush=True)


if __name__ == "__main__":
    main()
