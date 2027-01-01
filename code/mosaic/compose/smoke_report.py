"""Smoke-test report for workstream C (CPU, after the smoke sampling + scoring job).

python -m mosaic.compose.smoke_report --methods "<m1;m2;...>" --tag smoke --out ../results/compose/smoke

Checks (written to SMOKE_REPORT.md / smoke.json; SMOKE_OK is written by hand after looking at the sheets):
  * identity: CMG at lam 0 without anchors == LoRA pool image j (pixel max |diff| of the decoded JPEGs; 0 means
    bit-exact); base anchors of every CMG run == base pool image j (bf16 batch-composition noise allowed, small)
  * per method: GenEval accuracy, distinct correct modes among the 16, s/img, NFE/img, guidance log summary
  * contact sheets: one row per method (+ base / LoRA pool rows), role border (blue = base anchor, red = LoRA),
    GenEval verdict dot (green = correct)
"""
from __future__ import annotations

import argparse
import glob
import json
import os

import numpy as np
from PIL import Image, ImageDraw

from .. import modes as md
from ..analyze import load_scores
from ..io import load_prompts, read_jsonl_glob
from ..paths import RESULTS, run_dir
from ..tags import member_tag
from .methods import Method


def load_index(member, bench, tag=""):
    return {(r["id"], r["j"]): r for r in read_jsonl_glob(os.path.join(run_dir("sd35m", member_tag(member), bench, tag), "index", "*.jsonl"))}


def px(path):
    return np.asarray(Image.open(path).convert("RGB"), dtype=np.int16)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--methods", required=True)
    ap.add_argument("--bench", default="geneval200")
    ap.add_argument("--tag", default="smoke")
    ap.add_argument("--n", type=int, default=16)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    os.makedirs(a.out, exist_ok=True)
    meta = {p["id"]: p for p in load_prompts(a.bench)}
    methods = [Method.parse(s) for s in a.methods.split(";") if s.strip()]
    rep, lines = {}, ["# Workstream C smoke report", ""]
    ids = sorted({i for m in methods for (i, _) in load_index(m.raw, a.bench, a.tag)})
    refs = {}
    for m in methods:
        idx = load_index(m.raw, a.bench, a.tag)
        sc = load_scores("sd35m", m.raw, a.bench, "geneval", a.tag)
        r = dict(images=len(idx), scored=len(sc))
        if idx:
            rows = list(idx.values())
            r["sec_per_img"] = float(np.mean([x["sec"] for x in rows]))
            r["nfe_per_img"] = float(np.mean([x["nfe"] for x in rows]))
            r["extra"] = rows[0].get("extra")
        if sc:
            r["acc"] = float(np.mean([v["correct"] for v in sc.values()]))
            r["modes_per_prompt"] = float(np.mean([len({md.geneval_mode_key(meta[i], sc[(i, j)]) for j in range(a.n) if (i, j) in sc} - {None}) for i in ids]))
        # identities
        diffs_L, diffs_B = [], []
        for (i, j), row in idx.items():
            anc = float(m.opts.get("anc", 0.0)) if m.kind == "cmg" else 0.0
            if row.get("role") == "B":
                src = "base" if anc == 0 else f"{m.sharp}|a={anc}"
            else:
                src = m.sharp
            if src not in refs:
                refs[src] = load_index(src, a.bench)
            ref = refs[src].get((i, j))
            if ref is None:
                continue
            dd = np.abs(px(row["path"]) - px(ref["path"]))
            d = int(dd.max())
            (diffs_B if row.get("role") == "B" else diffs_L).append(d)
            r.setdefault("mean_abs_B" if row.get("role") == "B" else "mean_abs_L", []).append(float(dd.mean()))
        for kk in ("mean_abs_B", "mean_abs_L"):
            if kk in r:
                r[kk] = float(np.mean(r[kk]))
        if diffs_B:
            r["base_anchor_maxdiff"] = dict(max=max(diffs_B), median=float(np.median(diffs_B)), n=len(diffs_B))
        if diffs_L:
            r["lora_vs_pool_maxdiff"] = dict(max=max(diffs_L), median=float(np.median(diffs_L)), n=len(diffs_L),
                                            frac_identical=float(np.mean([d == 0 for d in diffs_L])))
        logs = []
        for f in glob.glob(os.path.join(RESULTS, "compose", "_logs", m.tag + f"__{a.tag}", "*.json")):
            logs += json.load(open(f))["log"]
        if logs:
            for key in ("rel_shift", "rel_ctl", "dD_norm", "D_norm"):
                v = [e[key] for e in logs if key in e]
                if v:
                    r[f"log_{key}_mean"] = float(np.mean(v))
            ms = [x for e in logs if "mass" in e for x in e["mass"]]
            if ms:
                r["log_mass_mean"] = float(np.mean(ms))
        rep[m.raw] = r
    json.dump(rep, open(os.path.join(a.out, "smoke.json"), "w"), indent=1)
    lines += ["| method | imgs | acc | modes/16 | s/img | NFE/img | lora==pool (max px diff; frac identical) | base anchors == pool (max/median) | log |",
              "|---|---|---|---|---|---|---|---|---|"]
    for k, r in rep.items():
        lv = r.get("lora_vs_pool_maxdiff"); bv = r.get("base_anchor_maxdiff")
        lg = ", ".join(f"{x[4:]}={r[x]:.3g}" for x in r if x.startswith("log_"))
        lvs = f"{lv['max']}; {lv['frac_identical']:.2f}" if lv else ""
        bvs = (f"{bv['max']}/{bv['median']} (mean abs {r.get('mean_abs_B', float('nan')):.2f})") if bv else ""
        if lv:
            lvs += f" (mean abs {r.get('mean_abs_L', float('nan')):.2f})"
        lines.append(f"| {k} | {r['images']} | {r.get('acc', float('nan')):.2f} | {r.get('modes_per_prompt', float('nan')):.2f} | "
                     f"{r.get('sec_per_img', float('nan')):.2f} | {r.get('nfe_per_img', float('nan')):.0f} | {lvs} | {bvs} | {lg} |")
    open(os.path.join(a.out, "SMOKE_REPORT.md"), "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))
    # contact sheets
    T = 96
    for i in ids:
        rows = [("base (pool)", "base", ""), (f"{methods[0].sharp} (pool)", methods[0].sharp, "")]
        rows += [(m.raw, m.raw, a.tag) for m in methods]
        W = T * a.n + 4
        sheet = Image.new("RGB", (W + 420, (T + 6) * len(rows) + 30), "white")
        dr = ImageDraw.Draw(sheet)
        dr.text((4, 4), f"{i}: {meta[i]['prompt']}", fill="black")
        for ri, (name, mem, tg) in enumerate(rows):
            idx = load_index(mem, a.bench, tg)
            sc = load_scores("sd35m", mem, a.bench, "geneval", tg)
            y = 24 + ri * (T + 6)
            for j in range(a.n):
                r = idx.get((i, j))
                if r is None:
                    continue
                im = Image.open(r["path"]).convert("RGB").resize((T - 4, T - 4))
                col = {"B": (40, 90, 230), "L": (220, 40, 40)}.get(r.get("role"), (160, 160, 160))
                sheet.paste(Image.new("RGB", (T, T), col), (j * T, y))
                sheet.paste(im, (j * T + 2, y + 2))
                s = sc.get((i, j))
                if s is not None:
                    dr.ellipse((j * T + 6, y + 6, j * T + 16, y + 16), fill=(0, 200, 0) if s["correct"] else (230, 0, 0))
            dr.text((W + 4, y + T // 2 - 6), name[:64], fill="black")
        sheet.save(os.path.join(a.out, f"contact_{i}.jpg"), quality=90)
    print("[smoke_report] DONE")


if __name__ == "__main__":
    main()
