"""Fresh Independent-Seed Mixed-Grid Validation (Priority 2).

Validates the paired-seed product estimator against true independent-seed mixed grids
using disjoint seeds j=16..23 saved under diversity_v3_100__indep (zero overlap with j=0..15):
  - SD3.5-M: 5 base + 3 pickscore_kl
  - SDXL   : 6 dpo|cfg=5.0 + 2 base|cfg=5.0

For each model family and prompt, computes (with prompt-level bootstrap 95% CIs):
  1. True independent-seed mixed grid (every image in the k=8 grid uses a distinct seed in 16..23),
     averaged across all C(8, n_tuned) assignments of the 8 fresh seeds.
  2. Cross-seed-disjoint mixed grid: base from j=0..15, tuned from j=16..23 (averaged over 50 random draws).
  3. Paired-seed product estimator on locked j=0..15:
       E[pass@8] = 1 - prod_m (1 - p_m)
       E[Cov_8]  = sum_mode (1 - prod_m (1 - p_{m,mode}))
     where p_m and p_{m,mode} are estimated from each member's marginal pool (j=0..15).
  4. Paired-seed (shared-seed j=0..7) direct grid draw for comparison.

Writes <out_dir>/mixed_indep_validation.json and <out_dir>/mixed_indep_validation.md.
"""
from __future__ import annotations

import argparse
import itertools
import json
import os
import numpy as np

ROOT = os.environ.get("MOSAIC_ROOT", os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
RESULTS = os.path.join(ROOT, "results")
ATTR_DIMS = ["style", "setting", "framing", "light", "colour"]

CONFIGS = [
    {
        "name": "sd35m_5base_3pkl",
        "family": "sd35m",
        "base": "base",
        "tuned": "pickscore_kl",
        "n_base": 5,
        "n_tuned": 3,
    },
    {
        "name": "sdxl_2base_6dpo",
        "family": "sdxl",
        "base": "base__cfg5.0",
        "tuned": "dpo__cfg5.0",
        "n_base": 2,
        "n_tuned": 6,
    },
]


def load_jsonl(path):
    rows = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def load_member_pool(family, member, bench, tag=""):
    rd = os.path.join(RESULTS, family, member, bench + (f"__{tag}" if tag else ""))
    tifa_p = os.path.join(rd, "scores_vqa_soft_tifa.jsonl")
    attr_p = os.path.join(rd, "scores_vlmattr.jsonl")
    qual_p = os.path.join(rd, "scores_quality.jsonl")
    if not (os.path.exists(tifa_p) and os.path.exists(attr_p)):
        return None
    tifa = {(r["id"], r["j"]): r for r in load_jsonl(tifa_p)}
    attr = {(r["id"], r["j"]): r for r in load_jsonl(attr_p)}
    qual = {(r["id"], r["j"]): r for r in load_jsonl(qual_p)} if os.path.exists(qual_p) else {}
    pool = {}
    for k, tr in tifa.items():
        ar = attr.get(k)
        if ar is None:
            continue
        attrs = ar.get("attrs") or {}
        modes = {f"{d}={attrs[d]}" for d in ATTR_DIMS if d in attrs}
        corr = bool(tr.get("correct", False))
        qr = qual.get(k, {})
        pool[k] = {
            "correct": corr,
            "soft_tifa": float(tr.get("soft_tifa_am", float(corr))),
            "modes": modes if corr else set(),
            "pickscore": float(qr["pickscore"]) if "pickscore" in qr else None,
        }
    return pool


def grid_metrics(items):
    corr = any(it["correct"] for it in items)
    modes = set()
    for it in items:
        if it["correct"]:
            modes |= it["modes"]
    return (1.0 if corr else 0.0), float(len(modes))


def boot_ci(vals, n_boot=2000, seed=1221):
    arr = np.asarray(vals, dtype=np.float64)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(arr), size=(n_boot, len(arr)))
    bm = arr[idx].mean(axis=1)
    lo, hi = np.percentile(bm, [2.5, 97.5])
    return float(arr.mean()), float(lo), float(hi)


def eval_config(cfg, rng):
    fam, base, tuned = cfg["family"], cfg["base"], cfg["tuned"]
    nb, nt = cfg["n_base"], cfg["n_tuned"]
    b_old = load_member_pool(fam, base, "diversity_v3_100", "")
    t_old = load_member_pool(fam, tuned, "diversity_v3_100", "")
    b_new = load_member_pool(fam, base, "diversity_v3_100", "indep")
    t_new = load_member_pool(fam, tuned, "diversity_v3_100", "indep")
    if any(x is None for x in (b_old, t_old, b_new, t_new)):
        return {
            "status": "missing",
            "have": {
                "base_old": b_old is not None,
                "tuned_old": t_old is not None,
                "base_indep": b_new is not None,
                "tuned_indep": t_new is not None,
            },
        }

    pids_old = sorted({i for (i, j) in b_old if j < 16} & {i for (i, j) in t_old if j < 16})
    pids_new = sorted({i for (i, j) in b_new if 16 <= j < 24} & {i for (i, j) in t_new if 16 <= j < 24})
    pids = sorted(set(pids_old) & set(pids_new))

    indep_combos = list(itertools.combinations(range(16, 24), nt))
    pass_indep, cov_indep = [], []
    pass_cross, cov_cross = [], []
    pass_prod, cov_prod = [], []
    pass_paired, cov_paired = [], []
    pass_base_old, cov_base_old, pass_base_new, cov_base_new = [], [], [], []
    pass_tuned_old, cov_tuned_old, pass_tuned_new, cov_tuned_new = [], [], [], []

    for pid in pids:
        # 1. Exact disjoint-seed grid on j=16..23 (all C(8, nt) partitions into nb base + nt tuned)
        pi_vals, ci_vals = [], []
        for t_js in indep_combos:
            t_set = set(t_js)
            items = [t_new[(pid, j)] for j in t_js if (pid, j) in t_new]
            items += [b_new[(pid, j)] for j in range(16, 24) if j not in t_set and (pid, j) in b_new]
            if len(items) == nb + nt:
                p, c = grid_metrics(items)
                pi_vals.append(p)
                ci_vals.append(c)
        if not pi_vals:
            continue
        pass_indep.append(float(np.mean(pi_vals)))
        cov_indep.append(float(np.mean(ci_vals)))

        # 2. Cross-pool disjoint grid: base from j=0..15, tuned from j=16..23 (50 draws)
        b_js_old = [j for j in range(16) if (pid, j) in b_old]
        t_js_new = [j for j in range(16, 24) if (pid, j) in t_new]
        pc_vals, cc_vals = [], []
        if len(b_js_old) >= nb and len(t_js_new) >= nt:
            for _ in range(50):
                bj = rng.choice(b_js_old, size=nb, replace=False)
                tj = rng.choice(t_js_new, size=nt, replace=False)
                items = [b_old[(pid, int(j))] for j in bj] + [t_new[(pid, int(j))] for j in tj]
                p, c = grid_metrics(items)
                pc_vals.append(p)
                cc_vals.append(c)
        pass_cross.append(float(np.mean(pc_vals)))
        cov_cross.append(float(np.mean(cc_vals)))

        # 3. Marginal product estimator from locked j=0..15
        b_items = [b_old[(pid, j)] for j in range(16) if (pid, j) in b_old]
        t_items = [t_old[(pid, j)] for j in range(16) if (pid, j) in t_old]
        pb = np.mean([it["correct"] for it in b_items])
        pt = np.mean([it["correct"] for it in t_items])
        pass_prod.append(float(1.0 - ((1.0 - pb) ** nb) * ((1.0 - pt) ** nt)))
        all_modes = set().union(*(it["modes"] for it in b_items + t_items))
        cov_e = 0.0
        for m in all_modes:
            pbm = np.mean([m in it["modes"] for it in b_items])
            ptm = np.mean([m in it["modes"] for it in t_items])
            cov_e += 1.0 - ((1.0 - pbm) ** nb) * ((1.0 - ptm) ** nt)
        cov_prod.append(float(cov_e))

        # 4. Shared-seed (paired) draw on j=0..7: base gets nb, tuned gets nt (same seed pool)
        paired_combos = list(itertools.combinations(range(8), nt))
        pp_vals, cp_vals = [], []
        for t_js in paired_combos:
            t_set = set(t_js)
            items = [t_old[(pid, j)] for j in t_js if (pid, j) in t_old]
            items += [b_old[(pid, j)] for j in range(8) if j not in t_set and (pid, j) in b_old]
            if len(items) == nb + nt:
                p, c = grid_metrics(items)
                pp_vals.append(p)
                cp_vals.append(c)
        pass_paired.append(float(np.mean(pp_vals)))
        cov_paired.append(float(np.mean(cp_vals)))

        # Sanity: marginal accuracy / Cov_8 drift between old (0..15) and indep (16..23)
        pass_base_old.append(float(pb))
        pass_tuned_old.append(float(pt))
        pass_base_new.append(float(np.mean([b_new[(pid, j)]["correct"] for j in range(16, 24) if (pid, j) in b_new])))
        pass_tuned_new.append(float(np.mean([t_new[(pid, j)]["correct"] for j in range(16, 24) if (pid, j) in t_new])))

        cov_base_old.append(float(len(set().union(*(b_old[(pid, j)]["modes"] for j in range(8) if (pid, j) in b_old)))))
        cov_base_new.append(float(len(set().union(*(b_new[(pid, j)]["modes"] for j in range(16, 24) if (pid, j) in b_new)))))
        cov_tuned_old.append(float(len(set().union(*(t_old[(pid, j)]["modes"] for j in range(8) if (pid, j) in t_old)))))
        cov_tuned_new.append(float(len(set().union(*(t_new[(pid, j)]["modes"] for j in range(16, 24) if (pid, j) in t_new)))))

    def pack(vals):
        m, lo, hi = boot_ci(vals)
        return {"mean": m, "ci95": [lo, hi]}

    diff_cov_indep_vs_prod = np.array(cov_indep) - np.array(cov_prod)
    diff_pass_indep_vs_prod = np.array(pass_indep) - np.array(pass_prod)
    diff_cov_indep_vs_paired = np.array(cov_indep) - np.array(cov_paired)

    return {
        "status": "ok",
        "n_prompts": len(pass_indep),
        "n_base": nb,
        "n_tuned": nt,
        "indep_j16_23": {"pass8": pack(pass_indep), "cov8": pack(cov_indep)},
        "cross_base0_15_tuned16_23": {"pass8": pack(pass_cross), "cov8": pack(cov_cross)},
        "product_est_j0_15": {"pass8": pack(pass_prod), "cov8": pack(cov_prod)},
        "paired_j0_7": {"pass8": pack(pass_paired), "cov8": pack(cov_paired)},
        "delta_indep_minus_product": {"pass8": pack(diff_pass_indep_vs_prod), "cov8": pack(diff_cov_indep_vs_prod)},
        "delta_indep_minus_paired": {"cov8": pack(diff_cov_indep_vs_paired)},
        "pool_drift_check": {
            "base_acc_old": float(np.mean(pass_base_old)),
            "base_acc_indep": float(np.mean(pass_base_new)),
            "tuned_acc_old": float(np.mean(pass_tuned_old)),
            "tuned_acc_indep": float(np.mean(pass_tuned_new)),
            "base_cov8_old": float(np.mean(cov_base_old)),
            "base_cov8_indep": float(np.mean(cov_base_new)),
            "tuned_cov8_old": float(np.mean(cov_tuned_old)),
            "tuned_cov8_indep": float(np.mean(cov_tuned_new)),
        },
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out_dir", default=os.path.join(RESULTS, "rev_dec2026", "indep"))
    args = ap.parse_args()

    rng = np.random.default_rng(1221)
    report = {"configs": {}}
    md = [
        "# Fresh Independent-Seed Mixed-Grid Validation (`diversity_v3_100__indep`, seeds `j=16..23`)",
        "",
        "Compares true disjoint-seed `Cov_8` / `pass@8` (`j=16..23`) against cross-pool disjoint grids, paired `j=0..7`,",
        "and the marginal product estimator computed on locked `j=0..15`. Modes = VLM attribute values (`style, setting,",
        "framing, light, colour`) among Soft-TIFA-correct images.",
        "",
        "| Config | Status | N | Indep Cov8 (j=16..23) | Cross Cov8 | Paired Cov8 (j=0..7) | Product Est Cov8 | Indep - Prod [95% CI] | Indep pass@8 | Prod pass@8 |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]

    for cfg in CONFIGS:
        res = eval_config(cfg, rng)
        report["configs"][cfg["name"]] = res
        if res["status"] != "ok":
            md.append(f"| `{cfg['name']}` | missing | - | - | - | - | - | - | - | - |")
            continue
        dc = res["delta_indep_minus_product"]["cov8"]
        md.append(
            f"| `{cfg['name']}` | ok | {res['n_prompts']} "
            f"| {res['indep_j16_23']['cov8']['mean']:.3f} "
            f"| {res['cross_base0_15_tuned16_23']['cov8']['mean']:.3f} "
            f"| {res['paired_j0_7']['cov8']['mean']:.3f} "
            f"| {res['product_est_j0_15']['cov8']['mean']:.3f} "
            f"| {dc['mean']:+.3f} [{dc['ci95'][0]:+.3f}, {dc['ci95'][1]:+.3f}] "
            f"| {res['indep_j16_23']['pass8']['mean']:.3f} "
            f"| {res['product_est_j0_15']['pass8']['mean']:.3f} |"
        )

    os.makedirs(args.out_dir, exist_ok=True)
    jp = os.path.join(args.out_dir, "mixed_indep_validation.json")
    mp = os.path.join(args.out_dir, "mixed_indep_validation.md")
    with open(jp, "w") as f:
        json.dump(report, f, indent=2)
    with open(mp, "w") as f:
        f.write("\n".join(md) + "\n")
    print(f"Wrote {jp} and {mp}")


if __name__ == "__main__":
    main()
