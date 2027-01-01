"""Causal Prompt-Order Swap analysis on geneval_twoobj_swap27 (Priority 1).

Compares paired orig ("a photo of a A and a B") vs swapped ("a photo of a B and a A") generations
across the same 27 two_object prompts and seeds j=0..15 for:
  - sd35m: base, geneval_kl, geneval_nokl, nft_multi|cfg=1.0
  - flux : base, geneval_shi

For each image where both classes A and B are detected (top-1 confidence bbox per class):
  - x_A, x_B = horizontal centers (x1 + x2) / 2 in pixels (also normalized by res=512)
  - delta_x = (x_A - x_B) / res  (negative => A is left of B; positive => A is right of B)
  - left_of = 1 if x_A < x_B else 0

Causal effect:
  - flip_left_rate = P_orig(A left of B) - P_swap(A left of B)
  - shift_dx       = E_swap[delta_x] - E_orig[delta_x]
  (Both are > 0 when prompt order causally places the first-mentioned object to the left.)

Writes <out_dir>/swap27_causal.json and <out_dir>/swap27_causal.md.
"""
from __future__ import annotations

import argparse
import json
import os
import numpy as np

ROOT = os.environ.get("MOSAIC_ROOT", os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
RESULTS = os.path.join(ROOT, "results")
PROMPTS = os.path.join(ROOT, "data", "prompts", "geneval_twoobj_swap27.jsonl")

MEMBERS = [
    ("sd35m", "base", "geneval200"),
    ("sd35m", "geneval_kl", "geneval200"),
    ("sd35m", "geneval_nokl", "geneval200"),
    ("sd35m", "nft_multi__cfg1.0", "geneval150_e2"),
    ("flux", "base", "geneval150_e2"),
    ("flux", "geneval_shi", "geneval150_e2"),
]


def load_jsonl(path):
    rows = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def top_center_x(dets, cls_name, res=512.0):
    objs = dets.get(cls_name)
    if not objs:
        return None
    best = max(objs, key=lambda b: b[4])
    return 0.5 * (float(best[0]) + float(best[2])) / res


def extract_stats(score_map, swaps, js, res=512.0):
    by_prompt = []
    all_dx, all_left, all_corr, all_both = [], [], [], []
    for sw in swaps:
        cls_a = sw["include"][1]["class"]  # original first object A
        cls_b = sw["include"][0]["class"]  # original second object B
        p_dx, p_left, p_corr, p_both = [], [], [], 0
        for j in js:
            r = score_map.get((sw["id"], j))
            if r is None:
                continue
            all_corr.append(1.0 if r.get("correct") else 0.0)
            p_corr.append(1.0 if r.get("correct") else 0.0)
            dets = r.get("dets") or {}
            xa = top_center_x(dets, cls_a, res=res)
            xb = top_center_x(dets, cls_b, res=res)
            if xa is not None and xb is not None:
                dx = xa - xb
                lf = 1.0 if xa < xb else 0.0
                p_dx.append(dx)
                p_left.append(lf)
                all_dx.append(dx)
                all_left.append(lf)
                p_both += 1
        all_both.append(p_both)
        by_prompt.append({
            "id": sw["id"],
            "cls_a": cls_a,
            "cls_b": cls_b,
            "n_corr": len(p_corr),
            "acc": float(np.mean(p_corr)) if p_corr else None,
            "n_both": p_both,
            "left_a_rate": float(np.mean(p_left)) if p_left else None,
            "mean_dx": float(np.mean(p_dx)) if p_dx else None,
        })
    return {
        "n_images": len(all_corr),
        "n_both": len(all_dx),
        "both_rate": float(len(all_dx) / len(all_corr)) if all_corr else None,
        "acc": float(np.mean(all_corr)) if all_corr else None,
        "left_a_rate": float(np.mean(all_left)) if all_left else None,
        "mean_dx": float(np.mean(all_dx)) if all_dx else None,
        "se_dx": float(np.std(all_dx, ddof=1) / np.sqrt(len(all_dx))) if len(all_dx) > 1 else None,
        "by_prompt": by_prompt,
    }


def boot_prompt_diff(orig_bp, swap_bp, key, n_boot=2000, seed=1221):
    rng = np.random.default_rng(seed)
    pairs = []
    for o, s in zip(orig_bp, swap_bp):
        if o[key] is not None and s[key] is not None:
            pairs.append((o[key], s[key]))
    if not pairs:
        return None, None, None, 0
    arr = np.array(pairs, dtype=np.float64)
    diffs = arr[:, 1] - arr[:, 0]  # swap - orig
    est = float(diffs.mean())
    idx = rng.integers(0, len(diffs), size=(n_boot, len(diffs)))
    bmeans = diffs[idx].mean(axis=1)
    lo, hi = np.percentile(bmeans, [2.5, 97.5])
    return est, float(lo), float(hi), len(pairs)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out_dir", default=os.path.join(RESULTS, "rev_dec2026", "layout"))
    ap.add_argument("--n_seeds", type=int, default=16)
    ap.add_argument("--res", type=float, default=512.0)
    args = ap.parse_args()

    swaps = load_jsonl(PROMPTS)
    orig_entries = [dict(sw, id=sw["orig_id"]) for sw in swaps]
    js = list(range(args.n_seeds))

    report = {"n_prompts": len(swaps), "n_seeds": args.n_seeds, "res": args.res, "members": {}}
    md_lines = [
        "# Causal Prompt-Order Swap Analysis (`geneval_twoobj_swap27`)",
        "",
        f"Prompts: {len(swaps)} paired `two_object` prompts, seeds `j=0..{args.n_seeds - 1}`, resolution {int(args.res)}.",
        "Convention: `A` = first object in `orig` prompt, `B` = second object in `orig` prompt (`swap` reverses to `B and A`).",
        "`delta_x = (x_A - x_B) / res` (`< 0` means A is left of B). Positive `shift_dx = E_swap - E_orig` and positive",
        "`flip_left = P_orig(A < B) - P_swap(A < B)` indicate causal prompt-order-to-layout alignment.",
        "",
        "| Family | Member | Status | Acc (orig / swap) | Both det (orig / swap) | P_orig(A left) | P_swap(A left) | Flip (orig-swap) [95% CI] | dx_orig | dx_swap | Shift (swap-orig) [95% CI] |",
        "|---|---|---|---|---|---|---|---|---|---|---|",
    ]

    for fam, mem, orig_bench in MEMBERS:
        mkey = f"{fam}/{mem}"
        orig_p = os.path.join(RESULTS, fam, mem, orig_bench, "scores_geneval.jsonl")
        swap_p = os.path.join(RESULTS, fam, mem, "geneval_twoobj_swap27", "scores_geneval.jsonl")
        if not (os.path.exists(orig_p) and os.path.exists(swap_p)):
            report["members"][mkey] = {"status": "missing", "orig_exists": os.path.exists(orig_p), "swap_exists": os.path.exists(swap_p)}
            md_lines.append(f"| {fam} | `{mem}` | missing | - | - | - | - | - | - | - | - |")
            continue

        orig_map = {(r["id"], r["j"]): r for r in load_jsonl(orig_p)}
        swap_map = {(r["id"], r["j"]): r for r in load_jsonl(swap_p)}
        st_orig = extract_stats(orig_map, orig_entries, js, res=args.res)
        st_swap = extract_stats(swap_map, swaps, js, res=args.res)

        d_left, l_lo, l_hi, n_pl = boot_prompt_diff(st_orig["by_prompt"], st_swap["by_prompt"], "left_a_rate")
        flip = (-d_left) if d_left is not None else None
        flip_ci = ([-l_hi, -l_lo] if d_left is not None else None)
        d_dx, dx_lo, dx_hi, n_pd = boot_prompt_diff(st_orig["by_prompt"], st_swap["by_prompt"], "mean_dx")

        report["members"][mkey] = {
            "status": "ok",
            "orig_bench": orig_bench,
            "orig": {k: v for k, v in st_orig.items() if k != "by_prompt"},
            "swap": {k: v for k, v in st_swap.items() if k != "by_prompt"},
            "paired_prompts_left": n_pl,
            "flip_left_orig_minus_swap": flip,
            "flip_left_ci95": flip_ci,
            "shift_dx_swap_minus_orig": d_dx,
            "shift_dx_ci95": [dx_lo, dx_hi] if d_dx is not None else None,
            "by_prompt_orig": st_orig["by_prompt"],
            "by_prompt_swap": st_swap["by_prompt"],
        }

        def fmt(v, nd=3):
            return f"{v:.{nd}f}" if v is not None else "-"

        flip_s = f"{fmt(flip)} [{fmt(flip_ci[0])}, {fmt(flip_ci[1])}]" if flip_ci else "-"
        dx_s = f"{fmt(d_dx)} [{fmt(dx_lo)}, {fmt(dx_hi)}]" if d_dx is not None else "-"
        md_lines.append(
            f"| {fam} | `{mem}` | ok | {fmt(st_orig['acc'])} / {fmt(st_swap['acc'])} "
            f"| {st_orig['n_both']}/{st_orig['n_images']} / {st_swap['n_both']}/{st_swap['n_images']} "
            f"| {fmt(st_orig['left_a_rate'])} | {fmt(st_swap['left_a_rate'])} | {flip_s} "
            f"| {fmt(st_orig['mean_dx'])} | {fmt(st_swap['mean_dx'])} | {dx_s} |"
        )

    os.makedirs(args.out_dir, exist_ok=True)
    jp = os.path.join(args.out_dir, "swap27_causal.json")
    mp = os.path.join(args.out_dir, "swap27_causal.md")
    with open(jp, "w") as f:
        json.dump(report, f, indent=2)
    with open(mp, "w") as f:
        f.write("\n".join(md_lines) + "\n")
    print(f"Wrote {jp} and {mp}")


if __name__ == "__main__":
    main()
