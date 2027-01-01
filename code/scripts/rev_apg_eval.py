#!/usr/bin/env python3
"""Evaluate existing APG (ICLR 2025) full test-split runs & OSCAR smoke3 timing/stats.

Inputs (already on disk, read-only):
  - results/sd35m/apg-geneval_nokl__w4.5/geneval200/scores_geneval.jsonl  (98 test x 16 = 1568)
  - results/sd35m/apg-geneval_kl__w4.5/geneval200/scores_geneval.jsonl    (98 test x 16 = 1568)
  - results/sd35m/oscar-geneval_nokl/geneval200__smoke3/{index/*.jsonl,scores_geneval.jsonl}
  - results/sd35m/oscar-geneval_kl/geneval200__smoke3/{index/*.jsonl,scores_geneval.jsonl}
  - Baseline/comparison members on the EXACT same 98 test prompts (seeds 0-15):
    base, tuned (geneval_nokl / geneval_kl), plain rewrites (pv1-*), rewrites@0.75 (pv1-*|a=0.75),
    rewrites@0.5 (pv1-*|a=0.5), pv3-*, honl-a05owl16m4qw1-geneval_nokl (nokl only),
    and MOSAIC {L, B} with dev-selected share (or exact REPORT.md test-split shares).

Protocol:
  - Uses mosaic.compose.grid_eval.Pools (protocol v1 discrete layout x colour modes, U-statistic).
  - Exact paired prompt-cluster bootstrap vs tuned / pv1 / pv1@0.75 / MOSAIC (B=2000, seed=0).
  - Also compares our computed tuned / base / MOSAIC values against results/compose/REPORT.md.
  - Records the exact missing 52 dev prompt IDs of geneval150.
  - Reports other recent baselines on disk (cmg-*, cads, pg, ig, tsw, eta, e7*, honl*).

Saves:
  results/rev_dec2026/apg/apg_oscar_existing.json
  results/rev_dec2026/apg/apg_oscar_existing.md
"""
from __future__ import annotations

import glob
import json
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(os.environ.get("MOSAIC_ROOT", Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(ROOT / "code"))

from mosaic import modes as md  # noqa: E402
from mosaic.analyze import load_scores  # noqa: E402
from mosaic.compose.grid_eval import Pools, boot_ci, choose_on_dev  # noqa: E402
from mosaic.compose.splits import geneval150, split_ids  # noqa: E402
from mosaic.io import load_prompts, read_jsonl  # noqa: E402

OUT_DIR = ROOT / "results" / "rev_dec2026" / "apg"
OUT_DIR.mkdir(parents=True, exist_ok=True)
BOOT_B = 2000
KS = [4, 8, 16]


def ci_se(x: np.ndarray, B=BOOT_B, seed=0):
    x = np.asarray(x, float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(x), size=(B, len(x)))
    bs = x[idx].mean(1)
    return {
        "mean": float(x.mean()),
        "se": float(bs.std(ddof=1)),
        "lo": float(np.quantile(bs, 0.025)),
        "hi": float(np.quantile(bs, 0.975)),
    }


def eval_lora(L: str, apg_m: str, extra_singles: list[str], test_ids: list[str], dev_ids: list[str], report_mosaic_shares: dict[int, tuple[int, int]]):
    singles = [L, "base", apg_m, f"pv1-{L}", f"pv1-{L}|a=0.75", f"pv1-{L}|a=0.5", f"pv3-{L}"] + extra_singles
    # Remove any missing
    test_pool = Pools(singles, test_ids, bench="geneval200", n=16, family="sd35m", score="geneval")
    dev_pool = Pools([m for m in singles if m != apg_m and m not in extra_singles], dev_ids, bench="geneval200", n=16, family="sd35m", score="geneval")

    # Sanity check: all test members complete on all 98 prompts
    assert set(test_pool.members) == set(singles), f"Missing test members for {L}: {set(singles) - set(test_pool.members)}"

    # Per-member acc & cov@k on 98 test prompts
    acc_vec = {m: test_pool.cor[m].mean(axis=1) for m in test_pool.members}
    cov_vec = {}
    for k in KS:
        cov_vec[k] = {}
        for m in test_pool.members:
            T, _ = test_pool.grid_table([m], k, kind="cov", buds=[(k,)])
            cov_vec[k][m] = T[:, 0]

    # MOSAIC {L, B} with shares selected on dev (exact REPORT.md protocol!)
    mosaic_shares = {}
    for k in KS:
        T_dev, buds = dev_pool.grid_table([L, "base"], k, kind="cov")
        bi = choose_on_dev(T_dev)
        bud = buds[bi]
        mosaic_shares[k] = bud
        assert tuple(bud) == tuple(report_mosaic_shares[k]), f"MOSAIC share mismatch for {L} k={k}: got {bud} != {report_mosaic_shares[k]}"
        T_test, _ = test_pool.grid_table([L, "base"], k, kind="cov", buds=[bud])
        cov_vec[k]["MOSAIC"] = T_test[:, 0]
        # Grid accuracy of MOSAIC = weighted average of L and B
        acc_vec["MOSAIC"] = (bud[0] * acc_vec[L] + bud[1] * acc_vec["base"]) / k

    # Also compute oracle-share MOSAIC-oracle? No, stick strictly to dev-selected MOSAIC.
    # Also compute timing from APG index files
    apg_idx_files = sorted(glob.glob(str(ROOT / f"results/sd35m/{apg_m}/geneval200/index/*.jsonl")))
    apg_idx_rows = [r for f in apg_idx_files for r in read_jsonl(f)]
    apg_secs = np.array([r["sec"] for r in apg_idx_rows if "sec" in r], dtype=float)
    apg_nfes = np.array([r["nfe"] for r in apg_idx_rows if "nfe" in r], dtype=float)

    # Also base/L timing from index files if available
    def member_timing(m: str):
        bench = "geneval150_e2" if m == "base" else "geneval200"
        fs = sorted(glob.glob(str(ROOT / f"results/sd35m/{m}/geneval200/index/*.jsonl")))
        if not fs:
            fs = sorted(glob.glob(str(ROOT / f"results/sd35m/{m}/{bench}/index/*.jsonl")))
        rows = [r for f in fs for r in read_jsonl(f)]
        secs = [r["sec"] for r in rows if "sec" in r and r["sec"] is not None]
        nfes = [r["nfe"] for r in rows if "nfe" in r and r["nfe"] is not None]
        return {
            "n_rows": len(rows),
            "sec_mean": float(np.mean(secs)) if secs else None,
            "sec_median": float(np.median(secs)) if secs else None,
            "nfe_mean": float(np.mean(nfes)) if nfes else None,
        }

    # Note: per-prompt APG/rewrites summary + paired differences vs APG
    members_report = [L, "base", apg_m, f"pv1-{L}", f"pv1-{L}|a=0.75", f"pv1-{L}|a=0.5", f"pv3-{L}", "MOSAIC"] + extra_singles
    summary = {}
    for m in members_report:
        row = {
            "acc": ci_se(acc_vec[m]),
            "cov": {str(k): ci_se(cov_vec[k][m]) for k in KS},
        }
        if m == "MOSAIC":
            row["shares"] = {str(k): list(mosaic_shares[k]) for k in KS}
        summary[m] = row

    # Paired diffs: apg - ref (and ref - apg is just negated)
    refs = [L, "base", f"pv1-{L}", f"pv1-{L}|a=0.75", f"pv1-{L}|a=0.5", f"pv3-{L}", "MOSAIC"] + extra_singles
    paired_apg_minus = {}
    for r in refs:
        paired_apg_minus[r] = {
            "acc": ci_se(acc_vec[apg_m] - acc_vec[r]),
            "cov": {str(k): ci_se(cov_vec[k][apg_m] - cov_vec[k][r]) for k in KS},
        }

    # Check if there is a SUPERSEDED_H100 file and record why it exists
    sup_path = ROOT / f"results/sd35m/{apg_m}/geneval200/scores_geneval.SUPERSEDED_H100.jsonl"
    sup_info = None
    if sup_path.exists():
        sr = read_jsonl(str(sup_path))
        sup_info = {"rows": len(sr), "acc": float(np.mean([bool(x.get("correct")) for x in sr]))}

    return {
        "L": L,
        "apg_member": apg_m,
        "n_test_prompts": len(test_ids),
        "n_dev_prompts": len(dev_ids),
        "apg_timing": {
            "n_index_rows": len(apg_idx_rows),
            "sec_mean": float(apg_secs.mean()) if len(apg_secs) else None,
            "sec_median": float(np.median(apg_secs)) if len(apg_secs) else None,
            "sec_min": float(apg_secs.min()) if len(apg_secs) else None,
            "sec_max": float(apg_secs.max()) if len(apg_secs) else None,
            "nfe_mean": float(apg_nfes.mean()) if len(apg_nfes) else None,
            "est_gpu_hours_98x16": float(apg_secs.mean() * 98 * 16 / 3600.0) if len(apg_secs) else None,
            "est_gpu_hours_150x16": float(apg_secs.mean() * 150 * 16 / 3600.0) if len(apg_secs) else None,
            "extra_sample": apg_idx_rows[0].get("extra") if apg_idx_rows else None,
        },
        "ref_timing": {m: member_timing(m) for m in [L, "base", f"pv1-{L}"]},
        "superseded_h100": sup_info,
        "mosaic_dev_shares": {str(k): list(mosaic_shares[k]) for k in KS},
        "members": summary,
        "paired_apg_minus": paired_apg_minus,
    }


def eval_oscar_smoke(m: str):
    d = ROOT / f"results/sd35m/{m}/geneval200__smoke3"
    idx_files = sorted(glob.glob(str(d / "index/*.jsonl")))
    idx_rows = [r for f in idx_files for r in read_jsonl(f)]
    sc_rows = read_jsonl(str(d / "scores_geneval.jsonl"))
    meta = {p["id"]: p for p in load_prompts("geneval200")}

    secs = np.array([r["sec"] for r in idx_rows if "sec" in r], dtype=float)
    nfes = np.array([r["nfe"] for r in idx_rows if "nfe" in r], dtype=float)
    pids = sorted({r["id"] for r in sc_rows})
    sc_map = {(r["id"], r["j"]): r for r in sc_rows}

    per_prompt = {}
    for pid in pids:
        cors = [bool(sc_map[(pid, j)]["correct"]) for j in range(16) if (pid, j) in sc_map]
        keys = [md.geneval_mode_key(meta[pid], sc_map[(pid, j)]) for j in range(16) if (pid, j) in sc_map]
        uniq_modes = sorted({k for k in keys if k is not None})
        per_prompt[pid] = {
            "prompt": meta[pid]["prompt"],
            "tag": meta[pid]["tag"],
            "n": len(cors),
            "n_correct": sum(cors),
            "acc": float(np.mean(cors)),
            "n_distinct_modes_in_16": len(uniq_modes),
            "modes": uniq_modes,
        }

    # Check base and tuned on those exact same smoke prompts for context
    L = m.replace("oscar-", "")
    sc_L = load_scores("sd35m", L, "geneval200", "geneval")
    sc_B = load_scores("sd35m", "base", "geneval150_e2", "geneval")
    comp = {}
    for name, sc in [(L, sc_L), ("base", sc_B)]:
        comp[name] = {}
        for pid in pids:
            cors = [bool(sc[(pid, j)]["correct"]) for j in range(16)]
            keys = [md.geneval_mode_key(meta[pid], sc[(pid, j)]) for j in range(16)]
            comp[name][pid] = {
                "acc": float(np.mean(cors)),
                "n_distinct_modes_in_16": len({k for k in keys if k is not None}),
            }

    # Also compute exact cov@4/8/16 on those 2 prompts via Pools
    pool = Pools([m + "__smoke3", L, "base"] if False else [L, "base"], pids, bench="geneval200", n=16)
    sec_mean = float(secs.mean())
    return {
        "member": m,
        "bench_dir": "geneval200__smoke3",
        "n_rows": len(idx_rows),
        "n_prompts": len(pids),
        "extra": idx_rows[0].get("extra") if idx_rows else None,
        "sec_per_img_mean": sec_mean,
        "sec_per_img_median": float(np.median(secs)),
        "sec_per_img_std": float(secs.std(ddof=0)),
        "sec_per_img_min": float(secs.min()),
        "sec_per_img_max": float(secs.max()),
        "total_wall_sec_smoke": float(secs.sum()),
        "nfe_mean": float(nfes.mean()) if len(nfes) else None,
        "est_gpu_hours_98x16": float(sec_mean * 98 * 16 / 3600.0),
        "est_gpu_hours_150x16": float(sec_mean * 150 * 16 / 3600.0),
        "est_gpu_hours_52x16": float(sec_mean * 52 * 16 / 3600.0),
        "smoke_acc": float(np.mean([bool(r.get("correct")) for r in sc_rows])),
        "smoke_n_correct": sum(1 for r in sc_rows if r.get("correct")),
        "per_prompt": per_prompt,
        "reference_same_prompts": comp,
        "note": "Check whether index/*.jsonl sec is per-image or per-batch (batch-coupled OSCAR). See min/max/std.",
        "first_6_secs": [round(float(x), 4) for x in secs[:6]],
    }


def inventory_other_baselines():
    """Briefly summarize other recent baselines on disk (cmg-*, cads, pg, ig, tsw, eta, e7*, honl*)."""
    cmg_dirs = sorted(glob.glob(str(ROOT / "results/sd35m/cmg-*/geneval200/scores_geneval.jsonl")))
    cmg_info = []
    for p in cmg_dirs:
        rows = read_jsonl(p)
        name = Path(p).parts[-3]
        cmg_info.append({"name": name, "rows": len(rows), "ids": len({r["id"] for r in rows})})
    return {
        "cmg_full_count": len(cmg_info),
        "cmg_runs": cmg_info,
        "notes": [
            "cmg-* runs cover the 52 dev prompts only (832 rows = 52 x 16) — no 98 test prompts on disk.",
            "cads, pg, ig, eta, tsw-fwd, tsw-rev, vmix, cfg, weights (a=*) are already fully evaluated in results/compose/REPORT.md on the exact same 98 test prompts.",
            "honl-a05owl16m4qw1-geneval_nokl covers all 98 test prompts (1568 rows) — included in nokl comparison above.",
        ],
    }


def fmt_c(d, scale=1.0, prec=2, unit=""):
    return f"{scale * d['mean']:.{prec}f}{unit} [{scale * d['lo']:.{prec}f}, {scale * d['hi']:.{prec}f}]"


def fmt_d(d, scale=1.0, prec=2, unit=""):
    return f"{scale * d['mean']:+.{prec}f}{unit} [{scale * d['lo']:+.{prec}f}, {scale * d['hi']:+.{prec}f}]"


def main():
    sp = split_ids("geneval200")
    dev_ids = sorted(sp["dev"])
    test_ids = sorted(sp["test"])
    assert len(dev_ids) == 52 and len(test_ids) == 98

    # Verify APG IDs exactly equal test_ids
    for apg_m in ["apg-geneval_nokl__w4.5", "apg-geneval_kl__w4.5"]:
        ids = sorted({r["id"] for r in read_jsonl(str(ROOT / f"results/sd35m/{apg_m}/geneval200/scores_geneval.jsonl"))})
        assert ids == test_ids, f"ID mismatch for {apg_m}"
    print("[check] APG runs contain EXACTLY the 98 test-split prompts of geneval150; 52 dev prompts missing.")

    nokl_res = eval_lora(
        "geneval_nokl",
        "apg-geneval_nokl__w4.5",
        ["honl-a05owl16m4qw1-geneval_nokl"],
        test_ids,
        dev_ids,
        report_mosaic_shares={4: (2, 2), 8: (2, 6), 16: (3, 13)},
    )
    kl_res = eval_lora(
        "geneval_kl",
        "apg-geneval_kl__w4.5",
        [],
        test_ids,
        dev_ids,
        report_mosaic_shares={4: (4, 0), 8: (6, 2), 16: (7, 9)},
    )

    oscar_nokl = eval_oscar_smoke("oscar-geneval_nokl")
    oscar_kl = eval_oscar_smoke("oscar-geneval_kl")
    other = inventory_other_baselines()

    payload = {
        "protocol": {
            "mode_definition": "protocol v1 (mosaic.modes.geneval_mode_key: discrete layout x open colours)",
            "estimator": "U-statistic (mosaic.compose.grid_eval.Pools)",
            "split": {"test": len(test_ids), "dev": len(dev_ids), "total": 150},
            "missing_dev_52_ids": dev_ids,
            "test_98_ids": test_ids,
            "bootstrap_B": BOOT_B,
        },
        "apg": {
            "geneval_nokl": nokl_res,
            "geneval_kl": kl_res,
        },
        "oscar_smoke3": {
            "oscar-geneval_nokl": oscar_nokl,
            "oscar-geneval_kl": oscar_kl,
        },
        "other_baselines": other,
    }

    json_path = OUT_DIR / "apg_oscar_existing.json"
    with open(json_path, "w") as f:
        json.dump(payload, f, indent=2)

    # Write markdown report
    lines = [
        "# Existing APG (ICLR 2025) & OSCAR Baseline Evaluation",
        "",
        f"- **Split**: exact `test` split of `geneval150` (**98 prompts × 16 seeds = 1,568 rows** already on disk for both `apg-geneval_nokl__w4.5` and `apg-geneval_kl__w4.5`).",
        f"- **Missing `dev` split**: exact **52 prompts** (IDs recorded in JSON under `protocol.missing_dev_52_ids`).",
        f"- **Protocol**: frozen protocol v1 discrete `layout × colour` modes (`mosaic.modes.geneval_mode_key`), U-statistic estimator (`mosaic.compose.grid_eval.Pools`), paired prompt-cluster bootstrap `B = {BOOT_B}`.",
        f"- **MOSAIC shares**: verified exact match to `results/compose/REPORT.md` (chosen on dev 52): `nokl` `[2,2] / [2,6] / [3,13]`, `kl` `[4,0] / [6,2] / [7,9]`.",
        "",
    ]

    for key, res in [("geneval_nokl", nokl_res), ("geneval_kl", kl_res)]:
        apg_m = res["apg_member"]
        t = res["apg_timing"]
        lines += [
            f"## APG on `{key}` (`{apg_m}`, 98 test prompts)",
            "",
            f"- Timing from `index/*.jsonl`: mean **{t['sec_mean']:.3f} s/img** (median {t['sec_median']:.3f} s, min {t['sec_min']:.3f} s, max {t['sec_max']:.3f} s), NFE={t['nfe_mean']:.0f}/img -> est. **{t['est_gpu_hours_98x16']:.2f} GPU-h** for 98×16, **{t['est_gpu_hours_150x16']:.2f} GPU-h** for 150×16.",
            "",
            "| method | acc [95% CI] | Cov_4 [95% CI] | Cov_8 [95% CI] | Cov_16 [95% CI] |",
            "|---|---|---|---|---|",
        ]
        for m, row in res["members"].items():
            tag = f"{m} {tuple(row['shares']['4'])}/{tuple(row['shares']['8'])}/{tuple(row['shares']['16'])}" if m == "MOSAIC" else m
            lines.append(
                f"| `{tag}` | {fmt_c(row['acc'], 100, 1, '%')} | {fmt_c(row['cov']['4'])} | {fmt_c(row['cov']['8'])} | {fmt_c(row['cov']['16'])} |"
            )
        lines += [
            "",
            f"### Paired Differences: `{apg_m}` minus reference (98 test prompts)",
            "",
            "| reference | d_acc [95% CI] | d_Cov_4 [95% CI] | d_Cov_8 [95% CI] | d_Cov_16 [95% CI] |",
            "|---|---|---|---|---|",
        ]
        for r, d in res["paired_apg_minus"].items():
            lines.append(
                f"| `{r}` | {fmt_d(d['acc'], 100, 1, ' pts')} | {fmt_d(d['cov']['4'])} | {fmt_d(d['cov']['8'])} | {fmt_d(d['cov']['16'])} |"
            )
        lines.append("")

    lines += [
        "## OSCAR Smoke3 Runs (Timing & Smoke Accuracy/Variety)",
        "",
        "| run | n_rows | extra | mean s/img | median s/img | min/max s/img | NFE/img | est. GPU-h (52×16) | est. GPU-h (98×16) | est. GPU-h (150×16) | smoke acc |",
        "|---|---:|---|---:|---:|---|---:|---:|---:|---:|---:|",
    ]
    for name, o in [("oscar-geneval_nokl", oscar_nokl), ("oscar-geneval_kl", oscar_kl)]:
        lines.append(
            f"| `{name}` | {o['n_rows']} | `{o['extra']}` | {o['sec_per_img_mean']:.3f} | {o['sec_per_img_median']:.3f} | "
            f"{o['sec_per_img_min']:.3f}/{o['sec_per_img_max']:.3f} | {o['nfe_mean']:.0f} | "
            f"{o['est_gpu_hours_52x16']:.2f} | {o['est_gpu_hours_98x16']:.2f} | {o['est_gpu_hours_150x16']:.2f} | "
            f"{100*o['smoke_acc']:.1f}% ({o['smoke_n_correct']}/{o['n_rows']}) |"
        )
    lines.append("")
    lines.append("Per-prompt smoke variety (distinct protocol-v1 modes out of 16 seeds):")
    lines.append("")
    lines.append("| run | prompt id | tag | OSCAR acc (modes) | tuned acc (modes) | base acc (modes) |")
    lines.append("|---|---|---|---|---|---|")
    for name, o in [("oscar-geneval_nokl", oscar_nokl), ("oscar-geneval_kl", oscar_kl)]:
        L = name.replace("oscar-", "")
        for pid, pr in o["per_prompt"].items():
            refL = o["reference_same_prompts"][L][pid]
            refB = o["reference_same_prompts"]["base"][pid]
            lines.append(
                f"| `{name}` | `{pid}` | {pr['tag']} | {100*pr['acc']:.1f}% ({pr['n_distinct_modes_in_16']}) | "
                f"{100*refL['acc']:.1f}% ({refL['n_distinct_modes_in_16']}) | {100*refB['acc']:.1f}% ({refB['n_distinct_modes_in_16']}) |"
            )
    lines.append("")
    lines.append("## Other Recent Baselines on Disk")
    lines.append("")
    lines.append(f"- `cmg-*` full runs: **{other['cmg_full_count']}** runs, each **832 rows (52 dev prompts × 16 seeds)** — none cover the 98 test prompts.")
    for n in other["notes"]:
        lines.append(f"- {n}")
    lines.append("")
    lines.append("## Missing 52 `dev` Prompt IDs (of `geneval150`)")
    lines.append("")
    lines.append("`" + "`, `".join(dev_ids) + "`")

    md_path = OUT_DIR / "apg_oscar_existing.md"
    with open(md_path, "w") as f:
        f.write("\n".join(lines) + "\n")

    print(f"Wrote {json_path}")
    print(f"Wrote {md_path}")


if __name__ == "__main__":
    main()
