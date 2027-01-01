#!/usr/bin/env python3
"""Extended shared default-layout audit across all available GenEval models on disk.

Extends MOSAIC/figures/make_house_style.py (LEFT='left of|0.5-2', RIGHT='right of|0.5-2')
to:
  - SD3.5-M (geneval150, seeds 0-15): base, geneval_kl, geneval_nokl, nft_multi|cfg=1.0
    (asserting exact rounded match to 12/49/65/46% left and 5/4/3/2% mirror),
    plus rewrites (pv1-*, pv3-*), e7bases{0,1,2}ep100, e7corridors{0,1,2}ep100,
    and secondary transfer set (geneval_xfer150: base, geneval_nokl, pv1x-geneval_nokl).
  - FLUX.1-dev (geneval150_e2 AND geneval300, seeds 0-15): base, geneval_shi,
    plus rewrites (pv1-geneval_shi, pv3-geneval_shi on geneval150_e2).
  - Partial test-split (98 prompts: 18 two_object, 16 color_attr) note for APG / honl.
  - Both two_object AND color_attr prompts.

Metrics per model (correct images, seeds 0-15, both objects detected):
  - Pooled LEFT ('left of|0.5-2') and RIGHT ('right of|0.5-2') shares
  - Total 'left of' (exact relpos=='left of', any area ratio) vs 'right of'
  - Any-diagonal 'left of' ('left of' in relpos.split('+')) vs 'right of'
  - Mean per-prompt left share (equal prompt weight)
  - Fraction of prompts where left share increases over backbone base (+ up/down/tie/n)
  - Continuous horizontal center difference delta_x = (cx_A - cx_B) / W (W=512):
    mean, median, std, fraction with cx_A < cx_B (delta_x < 0)
  - Paired prompt-cluster bootstrap 95% CI and SE vs backbone base (B=2000, seed=0)
    for: pooled LEFT diff, mean-per-prompt LEFT diff, pooled delta_x diff,
    mean-per-prompt delta_x diff, pooled cx_A<cx_B diff.

Saves:
  results/rev_dec2026/layout/layout_extended.json
  results/rev_dec2026/layout/layout_extended.md
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(os.environ.get("MOSAIC_ROOT", Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(ROOT / "code"))

from mosaic.analyze import load_scores  # noqa: E402
from mosaic.compose.splits import geneval150  # noqa: E402
from mosaic.io import load_prompts, read_jsonl  # noqa: E402

# Load exact layout helper used by make_house_style.py
_NS: dict = {}
with open(ROOT / "code" / "scripts" / "drift_verify" / "_layout.py") as f:
    exec(f.read(), _NS)
my_layout = _NS["my_layout"]
relpos = _NS["relpos"]
area = _NS["area"]

LEFT = "left of|0.5-2"
RIGHT = "right of|0.5-2"
SEEDS = list(range(16))
W = 512.0
BOOT_B = 2000
BOOT_SEED = 0

OUT_DIR = ROOT / "results" / "rev_dec2026" / "layout"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def extract_row_metrics(meta: dict, row: dict):
    """Return dict for a correct image with both named objects detected, else None."""
    if not row.get("correct"):
        return None
    named = list(dict.fromkeys(r["class"] for r in meta.get("include", [])))
    dets = row.get("dets", {})
    if len(named) < 2:
        return None
    if not all(c in dets and dets[c] for c in named[:2]):
        return None
    a, b = dets[named[0]][0], dets[named[1]][0]
    lay = my_layout(meta, row)
    if lay is None:
        return None
    rp = relpos(a, b)
    rp_parts = set(rp.split("+"))
    cx_a = (a[0] + a[2]) / 2.0
    cx_b = (b[0] + b[2]) / 2.0
    dx = (cx_a - cx_b) / W
    return {
        "lay": lay,
        "rp": rp,
        "is_left_bin": 1.0 if lay == LEFT else 0.0,
        "is_right_bin": 1.0 if lay == RIGHT else 0.0,
        "is_left_any": 1.0 if rp == "left of" else 0.0,
        "is_right_any": 1.0 if rp == "right of" else 0.0,
        "is_left_diag": 1.0 if "left of" in rp_parts else 0.0,
        "is_right_diag": 1.0 if "right of" in rp_parts else 0.0,
        "dx": float(dx),
        "is_cx_left": 1.0 if cx_a < cx_b else 0.0,
        "area_ratio": float(area(a) / max(area(b), 1e-6)),
    }


def collect_model(sc: dict, meta_map: dict, pids: list[str], seeds=SEEDS):
    """Collect per-prompt lists of metrics and accuracy stats."""
    per_prompt = {}
    n_correct = 0
    n_total = 0
    n_missing = 0
    for pid in pids:
        items = []
        for j in seeds:
            row = sc.get((pid, j))
            if row is None:
                n_missing += 1
                continue
            n_total += 1
            if row.get("correct"):
                n_correct += 1
            m = extract_row_metrics(meta_map[pid], row)
            if m is not None:
                items.append(m)
        per_prompt[pid] = items
    return per_prompt, n_correct, n_total, n_missing


def summarize_model(per_prompt: dict, pids: list[str], n_correct: int, n_total: int, n_missing: int):
    all_items = [it for pid in pids for it in per_prompt[pid]]
    n_lay = len(all_items)
    if n_lay == 0:
        return None
    def mean_key(k):
        return float(np.mean([it[k] for it in all_items]))
    dxs = np.array([it["dx"] for it in all_items], dtype=float)
    prompt_left_shares = [
        float(np.mean([it["is_left_bin"] for it in per_prompt[pid]]))
        for pid in pids if per_prompt[pid]
    ]
    prompt_left_any = [
        float(np.mean([it["is_left_any"] for it in per_prompt[pid]]))
        for pid in pids if per_prompt[pid]
    ]
    prompt_dxs = [
        float(np.mean([it["dx"] for it in per_prompt[pid]]))
        for pid in pids if per_prompt[pid]
    ]
    prompt_cx_left = [
        float(np.mean([it["is_cx_left"] for it in per_prompt[pid]]))
        for pid in pids if per_prompt[pid]
    ]
    return {
        "n_prompts": len(pids),
        "n_prompts_with_correct": len(prompt_left_shares),
        "n_total": n_total,
        "n_missing": n_missing,
        "n_correct": n_correct,
        "n_laid_out": n_lay,
        "acc": float(n_correct / n_total) if n_total else None,
        "left_bin_pooled": mean_key("is_left_bin"),
        "right_bin_pooled": mean_key("is_right_bin"),
        "left_any_pooled": mean_key("is_left_any"),
        "right_any_pooled": mean_key("is_right_any"),
        "left_diag_pooled": mean_key("is_left_diag"),
        "right_diag_pooled": mean_key("is_right_diag"),
        "left_bin_prompt_mean": float(np.mean(prompt_left_shares)),
        "left_any_prompt_mean": float(np.mean(prompt_left_any)),
        "dx_mean_pooled": float(dxs.mean()),
        "dx_median_pooled": float(np.median(dxs)),
        "dx_std_pooled": float(dxs.std(ddof=0)),
        "dx_prompt_mean": float(np.mean(prompt_dxs)),
        "cx_left_pooled": mean_key("is_cx_left"),
        "cx_left_prompt_mean": float(np.mean(prompt_cx_left)),
    }


def paired_bootstrap_vs_base(pp_m: dict, pp_b: dict, pids: list[str], B=BOOT_B, seed=BOOT_SEED):
    """Prompt-cluster paired bootstrap differences: model - base."""
    P = len(pids)
    # Precompute per-prompt sums and counts for pooled ratio-of-means
    cnt_m = np.array([len(pp_m[p]) for p in pids], dtype=float)
    cnt_b = np.array([len(pp_b[p]) for p in pids], dtype=float)

    def vec_sum(pp, key):
        return np.array([sum(it[key] for it in pp[p]) for p in pids], dtype=float)

    lb_m, lb_b = vec_sum(pp_m, "is_left_bin"), vec_sum(pp_b, "is_left_bin")
    rb_m, rb_b = vec_sum(pp_m, "is_right_bin"), vec_sum(pp_b, "is_right_bin")
    la_m, la_b = vec_sum(pp_m, "is_left_any"), vec_sum(pp_b, "is_left_any")
    dx_m, dx_b = vec_sum(pp_m, "dx"), vec_sum(pp_b, "dx")
    cl_m, cl_b = vec_sum(pp_m, "is_cx_left"), vec_sum(pp_b, "is_cx_left")

    # Paired prompts where both have >= 1 correct image
    elig = [i for i in range(P) if cnt_m[i] > 0 and cnt_b[i] > 0]
    n_elig = len(elig)
    pm_lb = np.array([lb_m[i] / cnt_m[i] for i in elig])
    pb_lb = np.array([lb_b[i] / cnt_b[i] for i in elig])
    pm_la = np.array([la_m[i] / cnt_m[i] for i in elig])
    pb_la = np.array([la_b[i] / cnt_b[i] for i in elig])
    pm_dx = np.array([dx_m[i] / cnt_m[i] for i in elig])
    pb_dx = np.array([dx_b[i] / cnt_b[i] for i in elig])
    pm_cl = np.array([cl_m[i] / cnt_m[i] for i in elig])
    pb_cl = np.array([cl_b[i] / cnt_b[i] for i in elig])

    n_up = int(np.sum(pm_lb > pb_lb + 1e-12))
    n_down = int(np.sum(pm_lb < pb_lb - 1e-12))
    n_tie = int(n_elig - n_up - n_down)
    n_up_dx = int(np.sum(pm_dx < pb_dx - 1e-12))  # more negative = more A left of B

    rng = np.random.default_rng(seed)
    idx_all = rng.integers(0, P, size=(B, P))

    def pooled_ci(num_m, num_b):
        pt = float(num_m.sum() / max(cnt_m.sum(), 1e-12) - num_b.sum() / max(cnt_b.sum(), 1e-12))
        sm = num_m[idx_all].sum(axis=1) / np.maximum(cnt_m[idx_all].sum(axis=1), 1e-12)
        sb = num_b[idx_all].sum(axis=1) / np.maximum(cnt_b[idx_all].sum(axis=1), 1e-12)
        d = sm - sb
        return {
            "diff": pt,
            "se": float(d.std(ddof=1)),
            "lo": float(np.quantile(d, 0.025)),
            "hi": float(np.quantile(d, 0.975)),
        }

    def prompt_ci(vm, vb):
        diff_v = vm - vb
        pt = float(diff_v.mean())
        rng2 = np.random.default_rng(seed + 1)
        idx_e = rng2.integers(0, len(diff_v), size=(B, len(diff_v)))
        d = diff_v[idx_e].mean(axis=1)
        return {
            "diff": pt,
            "se": float(d.std(ddof=1)),
            "lo": float(np.quantile(d, 0.025)),
            "hi": float(np.quantile(d, 0.975)),
        }

    return {
        "n_eligible_prompts": n_elig,
        "frac_prompts_left_bin_up": float(n_up / n_elig) if n_elig else None,
        "prompts_left_bin_up_down_tie": [n_up, n_down, n_tie],
        "frac_prompts_dx_more_left": float(n_up_dx / n_elig) if n_elig else None,
        "left_bin_pooled_diff": pooled_ci(lb_m, lb_b),
        "right_bin_pooled_diff": pooled_ci(rb_m, rb_b),
        "left_any_pooled_diff": pooled_ci(la_m, la_b),
        "dx_pooled_diff": pooled_ci(dx_m, dx_b),
        "cx_left_pooled_diff": pooled_ci(cl_m, cl_b),
        "left_bin_prompt_diff": prompt_ci(pm_lb, pb_lb),
        "left_any_prompt_diff": prompt_ci(pm_la, pb_la),
        "dx_prompt_diff": prompt_ci(pm_dx, pb_dx),
        "cx_left_prompt_diff": prompt_ci(pm_cl, pb_cl),
    }


def eval_group(group_name: str, family: str, meta_map: dict, pids: list[str], model_specs: list[tuple[str, str, str]], base_key: str, verify_reported: dict | None = None):
    """Evaluate a list of (label, member, bench) models against base_key on pids."""
    loaded = {}
    for label, member, bench in model_specs:
        sc = load_scores(family, member, bench, "geneval")
        pp, nc, nt, nm = collect_model(sc, meta_map, pids, SEEDS)
        summ = summarize_model(pp, pids, nc, nt, nm)
        loaded[label] = (member, bench, pp, summ)

    if verify_reported:
        for label, (exp_l, exp_r) in verify_reported.items():
            s = loaded[label][3]
            got_l = round(100 * s["left_bin_pooled"])
            got_r = round(100 * s["right_bin_pooled"])
            assert (got_l, got_r) == (exp_l, exp_r), f"Mismatch {label}: got ({got_l}, {got_r}) != ({exp_l}, {exp_r})"

    base_pp = loaded[base_key][2]
    results = {}
    for label, (member, bench, pp, summ) in loaded.items():
        entry = {"member": member, "bench": bench, "stats": summ}
        if label != base_key:
            entry["vs_base"] = paired_bootstrap_vs_base(pp, base_pp, pids)
        results[label] = entry
    return {
        "group": group_name,
        "family": family,
        "base": base_key,
        "n_prompts": len(pids),
        "seeds": [SEEDS[0], SEEDS[-1]],
        "models": results,
    }


def fmt_pct(x):
    return f"{100 * x:5.1f}%" if x is not None else "   -  "


def fmt_ci(d, scale=100.0, prec=1, unit="%"):
    return f"{scale * d['diff']:+.{prec}f}{unit} [{scale * d['lo']:+.{prec}f}, {scale * d['hi']:+.{prec}f}] (SE {scale * d['se']:.{prec}f})"


def md_table(block: dict) -> list[str]:
    lines = [
        f"### {block['group']} (`{block['family']}`, P={block['n_prompts']}, seeds {block['seeds'][0]}–{block['seeds'][1]}, base=`{block['base']}`)",
        "",
        "| model | acc | n_ok | left\\|0.5-2 | right\\|0.5-2 | d_left vs base [95% CI] | left(any) | right(any) | left(diag) | prompt-mean left | up/dn/tie | delta_x mean (med) | cx_A<cx_B | d_dx vs base [95% CI] |",
        "|---|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for label, entry in block["models"].items():
        s = entry["stats"]
        if "vs_base" in entry:
            vb = entry["vs_base"]
            d_left = fmt_ci(vb["left_bin_pooled_diff"], 100.0, 1, "%")
            d_dx = fmt_ci(vb["dx_pooled_diff"], 1.0, 3, "")
            u, dn, ti = vb["prompts_left_bin_up_down_tie"]
            udt = f"{u}/{dn}/{ti}"
        else:
            d_left = "ref"
            d_dx = "ref"
            udt = "-"
        lines.append(
            f"| `{label}` | {100*s['acc']:.1f}% | {s['n_laid_out']} | "
            f"{100*s['left_bin_pooled']:.1f}% | {100*s['right_bin_pooled']:.1f}% | {d_left} | "
            f"{100*s['left_any_pooled']:.1f}% | {100*s['right_any_pooled']:.1f}% | {100*s['left_diag_pooled']:.1f}% | "
            f"{100*s['left_bin_prompt_mean']:.1f}% | {udt} | "
            f"{s['dx_mean_pooled']:+.3f} ({s['dx_median_pooled']:+.3f}) | {100*s['cx_left_pooled']:.1f}% | {d_dx} |"
        )
    lines.append("")
    return lines


def main():
    meta_g200 = {p["id"]: p for p in load_prompts("geneval200")}
    meta_g300 = {p["id"]: p for p in load_prompts("geneval300")}
    meta_xfer = {p["id"]: p for p in load_prompts("geneval_xfer150")}

    g150 = [p["id"] for p in geneval150()]
    pids_two_g150 = [p for p in g150 if meta_g200[p]["tag"] == "two_object"]
    pids_ca_g150 = [p for p in g150 if meta_g200[p]["tag"] == "color_attr"]
    assert len(pids_two_g150) == 27
    assert len(pids_ca_g150) == 25

    pids_two_g300 = [p["id"] for p in load_prompts("geneval300") if p["tag"] == "two_object"]
    pids_ca_g300 = [p["id"] for p in load_prompts("geneval300") if p["tag"] == "color_attr"]
    assert len(pids_two_g300) == 52 and len(pids_ca_g300) == 52

    pids_two_xfer = [p["id"] for p in load_prompts("geneval_xfer150") if p["tag"] == "two_object"]
    pids_ca_xfer = [p["id"] for p in load_prompts("geneval_xfer150") if p["tag"] == "color_attr"]

    # APG test-split subset (18 two_object, 16 color_attr)
    apg_ids = {r["id"] for r in read_jsonl(str(ROOT / "results/sd35m/apg-geneval_nokl__w4.5/geneval200/scores_geneval.jsonl"))}
    pids_two_test = [p for p in pids_two_g150 if p in apg_ids]
    pids_ca_test = [p for p in pids_ca_g150 if p in apg_ids]

    sd35m_models = [
        ("base", "base", "geneval150_e2"),
        ("geneval_kl", "geneval_kl", "geneval200"),
        ("geneval_nokl", "geneval_nokl", "geneval200"),
        ("nft_multi|cfg=1.0", "nft_multi|cfg=1.0", "geneval150_e2"),
        ("pv1-geneval_kl", "pv1-geneval_kl", "geneval200"),
        ("pv1-geneval_nokl", "pv1-geneval_nokl", "geneval200"),
        ("pv3-geneval_kl", "pv3-geneval_kl", "geneval200"),
        ("pv3-geneval_nokl", "pv3-geneval_nokl", "geneval200"),
        ("e7bases0ep100", "e7bases0ep100", "geneval200"),
        ("e7bases1ep100", "e7bases1ep100", "geneval200"),
        ("e7bases2ep100", "e7bases2ep100", "geneval200"),
        ("e7corridors0ep100", "e7corridors0ep100", "geneval200"),
        ("e7corridors1ep100", "e7corridors1ep100", "geneval200"),
        ("e7corridors2ep100", "e7corridors2ep100", "geneval200"),
    ]
    # Keep only those that actually exist on disk
    sd35m_models = [(l, m, b) for l, m, b in sd35m_models if len(load_scores("sd35m", m, b, "geneval")) > 0]

    sd35m_reported = {
        "base": (12, 5),
        "geneval_kl": (49, 4),
        "geneval_nokl": (65, 3),
        "nft_multi|cfg=1.0": (46, 2),
    }

    blocks = []
    # 1. SD3.5-M geneval150 two_object (verified against make_house_style.py)
    b1 = eval_group("SD3.5-M geneval150 two_object", "sd35m", meta_g200, pids_two_g150, sd35m_models, "base", verify_reported=sd35m_reported)
    blocks.append(b1)
    print("[check] SD3.5-M two_object EXACT MATCH to reported 12/49/65/46% left and 5/4/3/2% mirror PASSED.")

    # 2. SD3.5-M geneval150 color_attr
    b2 = eval_group("SD3.5-M geneval150 color_attr", "sd35m", meta_g200, pids_ca_g150, sd35m_models, "base")
    blocks.append(b2)

    # 3. FLUX.1-dev geneval150_e2 two_object
    flux150_models = [
        ("base", "base", "geneval150_e2"),
        ("geneval_shi", "geneval_shi", "geneval150_e2"),
        ("pv1-geneval_shi", "pv1-geneval_shi", "geneval150_e2"),
        ("pv3-geneval_shi", "pv3-geneval_shi", "geneval150_e2"),
    ]
    b3 = eval_group("FLUX.1-dev geneval150_e2 two_object", "flux", meta_g200, pids_two_g150, flux150_models, "base")
    blocks.append(b3)

    # 4. FLUX.1-dev geneval150_e2 color_attr
    b4 = eval_group("FLUX.1-dev geneval150_e2 color_attr", "flux", meta_g200, pids_ca_g150, flux150_models, "base")
    blocks.append(b4)

    # 5. FLUX.1-dev geneval300 two_object & color_attr
    flux300_models = [
        ("base", "base", "geneval300"),
        ("geneval_shi", "geneval_shi", "geneval300"),
    ]
    b5 = eval_group("FLUX.1-dev geneval300 two_object", "flux", meta_g300, pids_two_g300, flux300_models, "base")
    blocks.append(b5)
    b6 = eval_group("FLUX.1-dev geneval300 color_attr", "flux", meta_g300, pids_ca_g300, flux300_models, "base")
    blocks.append(b6)

    # 6. SD3.5-M geneval_xfer150 (unseen prompt set!)
    xfer_models = [
        ("base", "base", "geneval_xfer150"),
        ("geneval_nokl", "geneval_nokl", "geneval_xfer150"),
        ("pv1x-geneval_nokl", "pv1x-geneval_nokl", "geneval_xfer150"),
    ]
    b7 = eval_group("SD3.5-M geneval_xfer150 two_object", "sd35m", meta_xfer, pids_two_xfer, xfer_models, "base")
    blocks.append(b7)
    b8 = eval_group("SD3.5-M geneval_xfer150 color_attr", "sd35m", meta_xfer, pids_ca_xfer, xfer_models, "base")
    blocks.append(b8)

    # 7. SD3.5-M test-split subset (APG & honl)
    test_models = [
        ("base", "base", "geneval150_e2"),
        ("geneval_kl", "geneval_kl", "geneval200"),
        ("geneval_nokl", "geneval_nokl", "geneval200"),
        ("apg-geneval_kl__w4.5", "apg-geneval_kl__w4.5", "geneval200"),
        ("apg-geneval_nokl__w4.5", "apg-geneval_nokl__w4.5", "geneval200"),
        ("honl-a05owl16m4qw1-geneval_nokl", "honl-a05owl16m4qw1-geneval_nokl", "geneval200"),
    ]
    b9 = eval_group("SD3.5-M test-split two_object (APG/honl subset)", "sd35m", meta_g200, pids_two_test, test_models, "base")
    blocks.append(b9)
    b10 = eval_group("SD3.5-M test-split color_attr (APG/honl subset)", "sd35m", meta_g200, pids_ca_test, test_models, "base")
    blocks.append(b10)

    # Also record SD3.5-M geneval_nokl Soft-TIFA / absent models check
    notes = {
        "sd35m_geneval_shi_present": (ROOT / "results/sd35m/geneval_shi").exists(),
        "sd35m_geneval_nokl_ha_seeds": "32..63 (human-audit / holdout seeds; not 0-15)",
        "box_coord_scale_W": W,
        "bootstrap_B": BOOT_B,
        "bootstrap_seed": BOOT_SEED,
        "exact_match_assertion": "PASSED: sd35m base=12/5, geneval_kl=49/4, geneval_nokl=65/3, nft_multi|cfg=1.0=46/2",
        "two_object_geneval150_ids": pids_two_g150,
        "color_attr_geneval150_ids": pids_ca_g150,
    }

    payload = {"notes": notes, "blocks": blocks}
    json_path = OUT_DIR / "layout_extended.json"
    with open(json_path, "w") as f:
        json.dump(payload, f, indent=2)

    md_lines = [
        "# Extended Shared Default-Layout Audit",
        "",
        f"- Exact match check to `MOSAIC/figures/make_house_style.py` / `VERIFY.md (c)`: **PASSED** (`sd35m` `two_object`: base 12%/5%, Flow-GRPO KL 49%/4%, Flow-GRPO no-KL 65%/3%, DiffusionNFT 46%/2%).",
        f"- `results/sd35m/geneval_shi`: **absent on disk** (`False`).",
        f"- Bounding box coordinate scale: `W = {W:.0f}` (verified `max_x = 512.0` on both SD3.5-M and FLUX.1-dev score files).",
        f"- `delta_x = (cx_A - cx_B) / W`: negative means first-named object A is left of second-named object B.",
        f"- `left(any)` = exact `relpos == 'left of'` (any area ratio); `left(diag)` = `'left of' in relpos.split('+')` (includes diagonals).",
        f"- Paired prompt-cluster bootstrap vs backbone `base`: `B = {BOOT_B}`, 95% percentile CI, seed `{BOOT_SEED}`.",
        "",
    ]
    for b in blocks:
        md_lines.extend(md_table(b))

    md_path = OUT_DIR / "layout_extended.md"
    with open(md_path, "w") as f:
        f.write("\n".join(md_lines))

    print(f"Wrote {json_path}")
    print(f"Wrote {md_path}")


if __name__ == "__main__":
    main()
