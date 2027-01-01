#!/usr/bin/env python3
"""Protocol-exact CPU evaluation of all 4 completed u1221 GPU experiments.

1. Causal Prompt-Order Swap (swap27_causal.json): verify all 6 members ok.
2. Full 150-prompt Protocol-v1 APG (w=4.5) & OSCAR on SD3.5-M GenEval150
   (using mosaic.compose.grid_eval.Pools, U-statistic estimator, paired bootstrap B=2000, seed=0).
   Writes results/rev_dec2026/baselines_new/apg_oscar_150_proto.{json,md}.
3. Protocol-exact fresh independent-seed mixed-grid validation (j=16..23) on diversity_v3_100
   (using mosaic.backbones.vlm_attrs.mode_key single joint tuple per Soft-TIFA-correct image).
   Writes results/rev_dec2026/indep/mixed_indep_proto.{json,md}.
4. Out-of-distribution open-prompt transfer of SD3.5-M GenEval no-KL on diversity_v3_100
   (using mosaic.backbones.vlm_attrs.mode_key + Soft-TIFA + quality scores).
   Writes results/rev_dec2026/ood/ood_open100.{json,md}.

Run:
  PYTHONPATH=code python3 code/scripts/rev_u1221_protocol_eval.py
"""
from __future__ import annotations

import itertools
import json
import math
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(os.environ.get("MOSAIC_ROOT", Path(__file__).resolve().parents[2]))
RESULTS = ROOT / "results"
sys.path.insert(0, str(ROOT / "code"))

from mosaic.backbones.vlm_attrs import mode_key as vlm_mode_key  # noqa: E402
from mosaic.compose.grid_eval import Pools  # noqa: E402
from mosaic.compose.splits import geneval150  # noqa: E402
from mosaic.io import read_jsonl  # noqa: E402

BOOT_B = 2000
KS = [4, 8, 16]


def ci_se(x: np.ndarray, B: int = BOOT_B, seed: int = 0):
    x = np.asarray(x, dtype=np.float64)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(x), size=(B, len(x)))
    bs = x[idx].mean(axis=1)
    return {
        "mean": float(x.mean()),
        "se": float(bs.std(ddof=1)),
        "lo": float(np.quantile(bs, 0.025)),
        "hi": float(np.quantile(bs, 0.975)),
    }


def load_qual_map(family: str, member: str, bench: str, tag: str = "", max_j: int = 16):
    b = bench + (f"__{tag}" if tag else "")
    p = RESULTS / family / member / b / "scores_quality.jsonl"
    if not p.exists():
        return {}
    return {(r["id"], int(r["j"])): r for r in read_jsonl(str(p)) if int(r["j"]) < max_j}


def expected_pass_k(n: int, c: int, k: int) -> float:
    if n - c < k:
        return 1.0
    return 1.0 - math.comb(n - c, k) / math.comb(n, k)


def expected_cov_k(counts: list[int], n: int, k: int) -> float:
    denom = math.comb(n, k)
    return sum(1.0 - (math.comb(n - m, k) / denom if n - m >= k else 0.0) for m in counts)


# --------------------------------------------------------------------------- 1. Verify swap27
def check_swap27():
    p = RESULTS / "rev_dec2026" / "layout" / "swap27_causal.json"
    d = json.loads(p.read_text())
    expected = [
        "sd35m/base", "sd35m/geneval_kl", "sd35m/geneval_nokl", "sd35m/nft_multi__cfg1.0",
        "flux/base", "flux/geneval_shi",
    ]
    for k in expected:
        assert k in d["members"] and d["members"][k]["status"] == "ok", f"swap27 missing/bad: {k}"
        assert d["members"][k]["orig"]["n_images"] == 27 * 16
        assert d["members"][k]["swap"]["n_images"] == 27 * 16
    print("[1/4] swap27_causal.json verified: all 6 members ok (27x16 orig & swap each).")


# --------------------------------------------------------------------------- 2. APG & OSCAR 150-prompt Protocol v1
def eval_apg_oscar_150():
    out_dir = RESULTS / "rev_dec2026" / "baselines_new"
    out_dir.mkdir(parents=True, exist_ok=True)
    all_ids = sorted(p["id"] for p in geneval150())
    assert len(all_ids) == 150, f"Expected 150 prompts, got {len(all_ids)}"

    specs = [
        ("geneval_nokl", ["base", "geneval_nokl", "apg-geneval_nokl__w4.5", "oscar-geneval_nokl",
                          "pv1-geneval_nokl", "pv1-geneval_nokl|a=0.75"]),
        ("geneval_kl", ["base", "geneval_kl", "apg-geneval_kl__w4.5",
                        "pv1-geneval_kl", "pv1-geneval_kl|a=0.75"]),
    ]

    payload = {
        "protocol": {
            "mode_definition": "protocol v1 (mosaic.modes.geneval_mode_key: layout x open colours)",
            "estimator": "U-statistic (mosaic.compose.grid_eval.Pools)",
            "n_prompts": 150,
            "n_seeds": 16,
            "bootstrap_B": BOOT_B,
            "bootstrap_seed": 0,
        },
        "models": {},
    }

    md = [
        "# APG (w=4.5) & OSCAR on Full SD3.5-M GenEval150 (Protocol v1)",
        "",
        "All 150 prompts, `n=16` seeds, frozen Protocol v1 (`layout x open colours`), U-statistic estimator (`Pools`).",
        "",
    ]

    for L, members in specs:
        pool = Pools(members, all_ids, bench="geneval200", n=16, family="sd35m", score="geneval")
        assert set(pool.members) == set(members), f"Missing members for {L}: {set(members) - set(pool.members)}"

        acc_vec = {m: pool.cor[m].mean(axis=1) for m in members}
        cov_vec = {k: {} for k in KS}
        for k in KS:
            for m in members:
                T, _ = pool.grid_table([m], k, kind="cov", buds=[(k,)])
                cov_vec[k][m] = T[:, 0]

        # Quality scores if available on disk (mapped via sanitized dir tag)
        qual = {}
        for m in members:
            tag = m.replace("|a=", "__a").replace("|", "__")
            qm = load_qual_map("sd35m", tag, "geneval200", max_j=16)
            if not qm:
                qual[m] = None
                continue
            ps = [float(qm[(pid, j)]["pickscore"]) for pid in all_ids for j in range(16)
                  if (pid, j) in qm and "pickscore" in qm[(pid, j)]]
            hp = [float(qm[(pid, j)]["hpsv21"]) for pid in all_ids for j in range(16)
                  if (pid, j) in qm and "hpsv21" in qm[(pid, j)]]
            ir = [float(qm[(pid, j)]["imagereward"]) for pid in all_ids for j in range(16)
                  if (pid, j) in qm and "imagereward" in qm[(pid, j)]]
            qual[m] = {
                "n_rows": len(ps),
                "pickscore": float(np.mean(ps)) if ps else None,
                "hpsv21": float(np.mean(hp)) if hp else None,
                "imagereward": float(np.mean(ir)) if ir else None,
            }

        summary = {}
        for m in members:
            summary[m] = {
                "acc": ci_se(acc_vec[m]),
                "cov": {str(k): ci_se(cov_vec[k][m]) for k in KS},
                "quality": qual[m],
            }

        # Sanity assertions against locked paper values (full-sample means)
        tuned_acc = summary[L]["acc"]["mean"]
        tuned_c8 = summary[L]["cov"]["8"]["mean"]
        if L == "geneval_nokl":
            assert abs(tuned_acc - 0.952) < 0.002, f"nokl acc mismatch: {tuned_acc}"
            assert abs(tuned_c8 - 2.93) < 0.02, f"nokl cov8 mismatch: {tuned_c8}"
        else:
            assert abs(tuned_acc - 0.922) < 0.002, f"kl acc mismatch: {tuned_acc}"
            assert abs(tuned_c8 - 3.89) < 0.03, f"kl cov8 mismatch: {tuned_c8}"

        # Paired differences (method - ref) for APG and OSCAR
        paired = {}
        targets = [m for m in members if m.startswith("apg-") or m.startswith("oscar-")]
        refs = [L, "base", f"pv1-{L}", f"pv1-{L}|a=0.75"]
        for t in targets:
            paired[t] = {}
            for r in refs:
                paired[t][r] = {
                    "acc": ci_se(acc_vec[t] - acc_vec[r]),
                    "cov": {str(k): ci_se(cov_vec[k][t] - cov_vec[k][r]) for k in KS},
                }

        payload["models"][L] = {
            "members": summary,
            "paired_target_minus_ref": paired,
        }

        md += [
            f"## `{L}` (P=150)",
            "",
            "| method | acc (%) | Cov_4 | Cov_8 | Cov_16 | PickScore | HPSv2.1 |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
        for m in members:
            s = summary[m]
            qs = s["quality"] or {}
            ps_s = f"{qs['pickscore']:.2f}" if qs.get("pickscore") is not None else "--"
            hp_s = f"{qs['hpsv21']:.2f}" if qs.get("hpsv21") is not None else "--"
            md.append(
                f"| `{m}` | {100*s['acc']['mean']:.1f} | {s['cov']['4']['mean']:.2f} | "
                f"{s['cov']['8']['mean']:.2f} | {s['cov']['16']['mean']:.2f} | {ps_s} | {hp_s} |"
            )
        md.append("")
        md.append("| target - ref | d_acc (pts) [95% CI] | d_Cov_8 +- SE [95% CI] |")
        md.append("|---|---|---|")
        for t in targets:
            for r in refs:
                da = paired[t][r]["acc"]
                dc = paired[t][r]["cov"]["8"]
                md.append(
                    f"| `{t}` - `{r}` | {100*da['mean']:+.1f} [{100*da['lo']:+.1f}, {100*da['hi']:+.1f}] | "
                    f"{dc['mean']:+.2f} +- {dc['se']:.2f} [{dc['lo']:+.2f}, {dc['hi']:+.2f}] |"
                )
        md.append("")

    jp = out_dir / "apg_oscar_150_proto.json"
    mp = out_dir / "apg_oscar_150_proto.md"
    jp.write_text(json.dumps(payload, indent=2))
    mp.write_text("\n".join(md) + "\n")
    print(f"[2/4] Wrote {jp} and {mp}")


# --------------------------------------------------------------------------- 3. Exact VLM-tuple independent-seed validation
def load_open_pool(family: str, member: str, bench: str, tag: str = "", j_range=None):
    b = bench + (f"__{tag}" if tag else "")
    rd = RESULTS / family / member / b
    tifa_p = rd / "scores_vqa_soft_tifa.jsonl"
    attr_p = rd / "scores_vlmattr.jsonl"
    qual_p = rd / "scores_quality.jsonl"
    if not (tifa_p.exists() and attr_p.exists()):
        return None
    tifa = {(r["id"], int(r["j"])): r for r in read_jsonl(str(tifa_p))}
    attr = {(r["id"], int(r["j"])): r for r in read_jsonl(str(attr_p))}
    qual = {(r["id"], int(r["j"])): r for r in read_jsonl(str(qual_p))} if qual_p.exists() else {}
    pool = {}
    for k, tr in tifa.items():
        if j_range is not None and k[1] not in j_range:
            continue
        ar = attr.get(k)
        if ar is None:
            continue
        corr = bool(tr.get("correct", False))
        # EXACT paper protocol: ONE joint tuple (style, setting, framing, light[, colour]) per correct image!
        mk = vlm_mode_key(ar) if corr else None
        qr = qual.get(k, {})
        pool[k] = {
            "correct": corr,
            "mode": mk,
            "pickscore": float(qr["pickscore"]) if "pickscore" in qr else None,
            "hpsv21": float(qr["hpsv21"]) if "hpsv21" in qr else None,
            "imagereward": float(qr["imagereward"]) if "imagereward" in qr else None,
        }
    return pool


def grid_metrics_joint(items):
    any_corr = any(it["correct"] for it in items)
    acc = sum(1.0 for it in items if it["correct"]) / len(items)
    modes = {it["mode"] for it in items if it["correct"] and it["mode"] is not None}
    assert len(modes) <= len(items)
    return (1.0 if any_corr else 0.0), float(len(modes)), acc


def eval_indep_proto():
    out_dir = RESULTS / "rev_dec2026" / "indep"
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(1221)

    configs = [
        {"name": "sd35m_5base_3pkl", "label": "SD3.5-M PickScore, KL (5 base + 3 tuned)",
         "family": "sd35m", "base": "base", "tuned": "pickscore_kl", "n_base": 5, "n_tuned": 3},
        {"name": "sdxl_2base_6dpo", "label": "SDXL DPO (2 base + 6 tuned)",
         "family": "sdxl", "base": "base__cfg5.0", "tuned": "dpo__cfg5.0", "n_base": 2, "n_tuned": 6},
    ]

    payload = {
        "protocol": {
            "mode_definition": "joint VLM attribute tuple (vlm_attrs.mode_key: style|setting|framing|light[|colour])",
            "judge": "Soft-TIFA (every atom P > 0.5)",
            "bootstrap_B": BOOT_B,
            "bootstrap_seed": 1221,
        },
        "configs": {},
    }
    md = [
        "# Fresh Independent-Seed Mixed-Grid Validation (Protocol-Exact Joint VLM Modes, `j=16..23`)",
        "",
        "Joint mode tuple `vlm_attrs.mode_key` (`Cov_8 <= 8.0`). Compares disjoint-seed `j=16..23` vs marginal product estimator (`j=0..15`).",
        "",
        "| Config | N | Base Cov_8 (old) | Tuned Cov_8 (old) | Indep Cov_8 | Cross Cov_8 | Paired Cov_8 | Product Est | Indep - Prod [95% CI] | Indep pass@8 / Prod | Indep acc / Prod |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---|---|---|",
    ]

    for cfg in configs:
        fam, base, tuned = cfg["family"], cfg["base"], cfg["tuned"]
        nb, nt = cfg["n_base"], cfg["n_tuned"]
        b_old = load_open_pool(fam, base, "diversity_v3_100", "", set(range(16)))
        t_old = load_open_pool(fam, tuned, "diversity_v3_100", "", set(range(16)))
        b_new = load_open_pool(fam, base, "diversity_v3_100", "indep", set(range(16, 24)))
        t_new = load_open_pool(fam, tuned, "diversity_v3_100", "indep", set(range(16, 24)))
        assert all(x is not None for x in (b_old, t_old, b_new, t_new)), f"Missing indep pool for {cfg['name']}"

        pids_old = sorted({i for (i, j) in b_old} & {i for (i, j) in t_old})
        pids_new = sorted({i for (i, j) in b_new} & {i for (i, j) in t_new})
        pids = sorted(set(pids_old) & set(pids_new))
        assert len(pids) == 100, f"Expected 100 prompts for {cfg['name']}, got {len(pids)}"

        indep_combos = list(itertools.combinations(range(16, 24), nt))
        paired_combos = list(itertools.combinations(range(8), nt))

        pass_i, cov_i, acc_i = [], [], []
        pass_c, cov_c, acc_c = [], [], []
        pass_p, cov_p, acc_p = [], [], []
        pass_r, cov_r, acc_r = [], [], []
        b_c8_old, t_c8_old, b_c8_new, t_c8_new = [], [], [], []
        b_acc_old, t_acc_old, b_acc_new, t_acc_new = [], [], [], []

        for pid in pids:
            # 1. Disjoint-seed j=16..23
            pi_v, ci_v, ai_v = [], [], []
            for t_js in indep_combos:
                ts = set(t_js)
                items = [t_new[(pid, j)] for j in t_js if (pid, j) in t_new]
                items += [b_new[(pid, j)] for j in range(16, 24) if j not in ts and (pid, j) in b_new]
                if len(items) == nb + nt:
                    p, c, a = grid_metrics_joint(items)
                    pi_v.append(p); ci_v.append(c); ai_v.append(a)
            pass_i.append(float(np.mean(pi_v))); cov_i.append(float(np.mean(ci_v))); acc_i.append(float(np.mean(ai_v)))

            # 2. Cross-pool disjoint (base j=0..15, tuned j=16..23, 50 draws)
            bj_all = [j for j in range(16) if (pid, j) in b_old]
            tj_all = [j for j in range(16, 24) if (pid, j) in t_new]
            pc_v, cc_v, ac_v = [], [], []
            for _ in range(50):
                bj = rng.choice(bj_all, size=nb, replace=False)
                tj = rng.choice(tj_all, size=nt, replace=False)
                items = [b_old[(pid, int(j))] for j in bj] + [t_new[(pid, int(j))] for j in tj]
                p, c, a = grid_metrics_joint(items)
                pc_v.append(p); cc_v.append(c); ac_v.append(a)
            pass_c.append(float(np.mean(pc_v))); cov_c.append(float(np.mean(cc_v))); acc_c.append(float(np.mean(ac_v)))

            # 3. Product estimator on locked j=0..15
            b_items = [b_old[(pid, j)] for j in range(16) if (pid, j) in b_old]
            t_items = [t_old[(pid, j)] for j in range(16) if (pid, j) in t_old]
            pb = float(np.mean([it["correct"] for it in b_items]))
            pt = float(np.mean([it["correct"] for it in t_items]))
            pass_p.append(1.0 - ((1.0 - pb) ** nb) * ((1.0 - pt) ** nt))
            acc_p.append((nb * pb + nt * pt) / (nb + nt))
            modes = {it["mode"] for it in b_items + t_items if it["correct"] and it["mode"] is not None}
            ce = 0.0
            for m in modes:
                pbm = float(np.mean([it["correct"] and it["mode"] == m for it in b_items]))
                ptm = float(np.mean([it["correct"] and it["mode"] == m for it in t_items]))
                ce += 1.0 - ((1.0 - pbm) ** nb) * ((1.0 - ptm) ** nt)
            cov_p.append(ce)

            # 4. Shared-seed paired draw on j=0..7
            pr_v, cr_v, ar_v = [], [], []
            for t_js in paired_combos:
                ts = set(t_js)
                items = [t_old[(pid, j)] for j in t_js if (pid, j) in t_old]
                items += [b_old[(pid, j)] for j in range(8) if j not in ts and (pid, j) in b_old]
                if len(items) == nb + nt:
                    p, c, a = grid_metrics_joint(items)
                    pr_v.append(p); cr_v.append(c); ar_v.append(a)
            pass_r.append(float(np.mean(pr_v))); cov_r.append(float(np.mean(cr_v))); acc_r.append(float(np.mean(ar_v)))

            # Sanity: single-member U-stat Cov_8 on old (n=16) and indep (n=8)
            def ustat_c8(items_list):
                n_ = len(items_list)
                cnt = {}
                for it in items_list:
                    if it["correct"] and it["mode"] is not None:
                        cnt[it["mode"]] = cnt.get(it["mode"], 0) + 1
                return expected_cov_k(list(cnt.values()), n_, 8)

            b_items_new = [b_new[(pid, j)] for j in range(16, 24) if (pid, j) in b_new]
            t_items_new = [t_new[(pid, j)] for j in range(16, 24) if (pid, j) in t_new]
            b_c8_old.append(ustat_c8(b_items)); t_c8_old.append(ustat_c8(t_items))
            b_c8_new.append(ustat_c8(b_items_new)); t_c8_new.append(ustat_c8(t_items_new))
            b_acc_old.append(pb); t_acc_old.append(pt)
            b_acc_new.append(float(np.mean([it["correct"] for it in b_items_new])))
            t_acc_new.append(float(np.mean([it["correct"] for it in t_items_new])))

        di_p_cov = ci_se(np.array(cov_i) - np.array(cov_p), seed=1221)
        di_p_pass = ci_se(np.array(pass_i) - np.array(pass_p), seed=1221)
        di_p_acc = ci_se(np.array(acc_i) - np.array(acc_p), seed=1221)
        di_r_cov = ci_se(np.array(cov_i) - np.array(cov_r), seed=1221)
        dc_p_cov = ci_se(np.array(cov_c) - np.array(cov_p), seed=1221)

        res = {
            "label": cfg["label"],
            "n_prompts": len(pids),
            "n_base": nb,
            "n_tuned": nt,
            "single_sanity": {
                "base_cov8_old": float(np.mean(b_c8_old)),
                "base_cov8_indep": float(np.mean(b_c8_new)),
                "tuned_cov8_old": float(np.mean(t_c8_old)),
                "tuned_cov8_indep": float(np.mean(t_c8_new)),
                "base_acc_old": float(np.mean(b_acc_old)),
                "base_acc_indep": float(np.mean(b_acc_new)),
                "tuned_acc_old": float(np.mean(t_acc_old)),
                "tuned_acc_indep": float(np.mean(t_acc_new)),
            },
            "indep_j16_23": {"cov8": ci_se(cov_i, seed=1221), "pass8": ci_se(pass_i, seed=1221), "acc": ci_se(acc_i, seed=1221)},
            "cross_b0_15_t16_23": {"cov8": ci_se(cov_c, seed=1221), "pass8": ci_se(pass_c, seed=1221), "acc": ci_se(acc_c, seed=1221)},
            "paired_j0_7": {"cov8": ci_se(cov_r, seed=1221), "pass8": ci_se(pass_r, seed=1221), "acc": ci_se(acc_r, seed=1221)},
            "product_est_j0_15": {"cov8": ci_se(cov_p, seed=1221), "pass8": ci_se(pass_p, seed=1221), "acc": ci_se(acc_p, seed=1221)},
            "delta_indep_minus_product": {"cov8": di_p_cov, "pass8": di_p_pass, "acc": di_p_acc},
            "delta_cross_minus_product": {"cov8": dc_p_cov},
            "delta_indep_minus_paired": {"cov8": di_r_cov},
        }
        payload["configs"][cfg["name"]] = res

        # Sanity assert: Cov_8 matches locked paper values (~3.78/3.11 and ~4.27/3.92)
        if cfg["name"] == "sd35m_5base_3pkl":
            assert abs(res["single_sanity"]["base_cov8_old"] - 3.78) < 0.05, res["single_sanity"]
            assert abs(res["single_sanity"]["tuned_cov8_old"] - 3.11) < 0.05, res["single_sanity"]
        else:
            assert abs(res["single_sanity"]["base_cov8_old"] - 4.27) < 0.05, res["single_sanity"]
            assert abs(res["single_sanity"]["tuned_cov8_old"] - 3.92) < 0.05, res["single_sanity"]

        md.append(
            f"| `{cfg['name']}` | {len(pids)} | {res['single_sanity']['base_cov8_old']:.2f} | "
            f"{res['single_sanity']['tuned_cov8_old']:.2f} | {res['indep_j16_23']['cov8']['mean']:.2f} | "
            f"{res['cross_b0_15_t16_23']['cov8']['mean']:.2f} | {res['paired_j0_7']['cov8']['mean']:.2f} | "
            f"{res['product_est_j0_15']['cov8']['mean']:.2f} | "
            f"{di_p_cov['mean']:+.2f} [{di_p_cov['lo']:+.2f}, {di_p_cov['hi']:+.2f}] | "
            f"{res['indep_j16_23']['pass8']['mean']:.3f} / {res['product_est_j0_15']['pass8']['mean']:.3f} | "
            f"{100*res['indep_j16_23']['acc']['mean']:.1f}% / {100*res['product_est_j0_15']['acc']['mean']:.1f}% |"
        )

    jp = out_dir / "mixed_indep_proto.json"
    mp = out_dir / "mixed_indep_proto.md"
    jp.write_text(json.dumps(payload, indent=2))
    mp.write_text("\n".join(md) + "\n")
    print(f"[3/4] Wrote {jp} and {mp}")


# --------------------------------------------------------------------------- 4. OOD open-prompt transfer (SD3.5-M GenEval no-KL -> diversity_v3_100)
def eval_ood_open100():
    out_dir = RESULTS / "rev_dec2026" / "ood"
    out_dir.mkdir(parents=True, exist_ok=True)

    members = [
        ("base", "base"),
        ("geneval_nokl", "tuned (GenEval no-KL)"),
        ("pv2-geneval_nokl", "plain rewrites (v2)"),
        ("pv2-geneval_nokl__a0.75", "rewrites @0.75 (v2)"),
    ]
    pools = {}
    for m, _ in members:
        p = load_open_pool("sd35m", m, "diversity_v3_100", "", set(range(16)))
        assert p is not None, f"Missing OOD pool for {m}"
        pools[m] = p

    pids = sorted(set.intersection(*({i for (i, j) in pools[m]} for m, _ in members)))
    assert len(pids) == 100, f"Expected 100 OOD prompts, got {len(pids)}"

    acc_vec, p8_vec, cov_vec = {}, {}, {k: {} for k in KS}
    summary = {}
    for m, label in members:
        accs, p8s, ps, hp, ir = [], [], [], [], []
        c_by_k = {k: [] for k in KS}
        for pid in pids:
            items = [pools[m][(pid, j)] for j in range(16) if (pid, j) in pools[m]]
            n = len(items)
            assert n == 16, f"{m} {pid} has {n} rows"
            c = sum(1 for it in items if it["correct"])
            accs.append(c / n)
            p8s.append(expected_pass_k(n, c, 8))
            cnt = {}
            for it in items:
                if it["correct"] and it["mode"] is not None:
                    cnt[it["mode"]] = cnt.get(it["mode"], 0) + 1
                if it["pickscore"] is not None:
                    ps.append(it["pickscore"])
                if it["hpsv21"] is not None:
                    hp.append(it["hpsv21"])
                if it["imagereward"] is not None:
                    ir.append(it["imagereward"])
            for k in KS:
                c_by_k[k].append(expected_cov_k(list(cnt.values()), n, k))
        acc_vec[m] = np.array(accs)
        p8_vec[m] = np.array(p8s)
        for k in KS:
            cov_vec[k][m] = np.array(c_by_k[k])
        summary[m] = {
            "label": label,
            "acc": ci_se(acc_vec[m]),
            "pass8": ci_se(p8_vec[m]),
            "cov": {str(k): ci_se(cov_vec[k][m]) for k in KS},
            "pickscore": float(np.mean(ps)) if ps else None,
            "hpsv21": float(np.mean(hp)) if hp else None,
            "imagereward": float(np.mean(ir)) if ir else None,
        }

    paired = {}
    for m, _ in members:
        if m == "geneval_nokl":
            continue
        paired[f"{m}_minus_tuned"] = {
            "acc": ci_se(acc_vec[m] - acc_vec["geneval_nokl"]),
            "cov8": ci_se(cov_vec[8][m] - cov_vec[8]["geneval_nokl"]),
        }
    paired["rw075_minus_plain_rw"] = {
        "acc": ci_se(acc_vec["pv2-geneval_nokl__a0.75"] - acc_vec["pv2-geneval_nokl"]),
        "cov8": ci_se(cov_vec[8]["pv2-geneval_nokl__a0.75"] - cov_vec[8]["pv2-geneval_nokl"]),
    }

    payload = {
        "protocol": {
            "bench": "diversity_v3_100 (100 open prompts)",
            "mode_definition": "joint VLM attribute tuple (vlm_attrs.mode_key)",
            "judge": "Soft-TIFA (every atom P > 0.5)",
            "n_prompts": len(pids),
            "n_seeds": 16,
            "bootstrap_B": BOOT_B,
            "bootstrap_seed": 0,
        },
        "members": summary,
        "paired": paired,
    }
    md = [
        "# OOD Open-Prompt Transfer: SD3.5-M GenEval no-KL on `diversity_v3_100`",
        "",
        "100 open prompts, `n=16` seeds, Soft-TIFA judge, joint VLM attribute modes (`vlm_attrs.mode_key`).",
        "",
        "| Method | Soft-TIFA (%) | pass@8 | Cov_4 | Cov_8 | Cov_16 | PickScore | HPSv2.1 | ImageReward | dCov_8 vs tuned [95% CI] |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for m, _ in members:
        s = summary[m]
        if m == "geneval_nokl":
            dc_s = "--"
        else:
            d = paired[f"{m}_minus_tuned"]["cov8"]
            dc_s = f"{d['mean']:+.2f} +- {d['se']:.2f} [{d['lo']:+.2f}, {d['hi']:+.2f}]"
        md.append(
            f"| `{m}` | {100*s['acc']['mean']:.1f} | {s['pass8']['mean']:.3f} | "
            f"{s['cov']['4']['mean']:.2f} | {s['cov']['8']['mean']:.2f} | {s['cov']['16']['mean']:.2f} | "
            f"{s['pickscore']:.2f} | {s['hpsv21']:.2f} | {s['imagereward']:.2f} | {dc_s} |"
        )
    drw = paired["rw075_minus_plain_rw"]
    md += [
        "",
        f"Paired `rewrites@0.75 - plain rewrites`: "
        f"dCov_8 = `{drw['cov8']['mean']:+.2f} +- {drw['cov8']['se']:.2f} [{drw['cov8']['lo']:+.2f}, {drw['cov8']['hi']:+.2f}]`, "
        f"d_acc = `{100*drw['acc']['mean']:+.1f} pts [{100*drw['acc']['lo']:+.1f}, {100*drw['acc']['hi']:+.1f}]`.",
    ]

    jp = out_dir / "ood_open100.json"
    mp = out_dir / "ood_open100.md"
    jp.write_text(json.dumps(payload, indent=2))
    mp.write_text("\n".join(md) + "\n")
    print(f"[4/4] Wrote {jp} and {mp}")


if __name__ == "__main__":
    check_swap27()
    eval_apg_oscar_150()
    eval_indep_proto()
    eval_ood_open100()
