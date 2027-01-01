"""Tab. 4 (tab:rewrite-fail) recomputed for every GenEval model of the uniform menu (2026-11-16). CPU, mosaic env.

python code/scripts/u1116_rewrite_fail.py [--B 2000]   -> results/gpu_plan_1116/rewrite_fail.{json,md}

Same computation as code/scripts/rewrite_ablation/rewrite_ablation.py part A (A_by_category, d_acc): per prompt, grid accuracy over the
16 paired seeds (j < 16) minus the tuned model's; mean over the prompts of a GenEval category; 95% percentile bootstrap over prompts
(rng 0, index draws per category in the order single_object, two_object, counting, colors, position, color_attr, all; B = 2000);
bootstrap SE = std of the same draws. GenEval detector; Soft-TIFA (Qwen3-VL) where every member has it (SD3.5-M).
Sanity: the no-KL rows reproduce results/highacc/rewrite_ablation/ablation.json (printed as max |diff|).
"""
import argparse
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
sys.path.insert(0, HERE)
import analysis_provenance as prov  # noqa: E402
from mosaic.analyze import load_scores  # noqa: E402
from mosaic.io import load_prompts  # noqa: E402
from mosaic.metrics.verifier_analysis import load_v  # noqa: E402
from mosaic.paths import RESULTS  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--B", type=int, default=2000)
ap.add_argument("--models", default="sd35-geneval-nokl,sd35-geneval-kl,flux-geneval")
ap.add_argument("--out", default=os.path.join(RESULTS, "gpu_plan_1116"))
a_ = ap.parse_args()
N = 16
CATS = ["single_object", "two_object", "counting", "colors", "position", "color_attr"]
MODELS = {
    "sd35-geneval-nokl": ("sd35m", "geneval200", "geneval_nokl", "pv1"),
    "sd35-geneval-kl": ("sd35m", "geneval200", "geneval_kl", "pv1"),
    "flux-geneval": ("flux", "geneval150_e2", "geneval_shi", "pv1"),
}
keep = {p["id"] for p in load_prompts("geneval150_e2")}
OUT, lines = {}, ["# Tab. 4 recomputed: grid accuracy minus the tuned model's (points), by GenEval category, 16 paired seeds", "",
                  "mean ± bootstrap SE [95% CI]; detector unless marked; ** = CI excludes 0", ""]
for name in a_.models.split(","):
    F, bench, L, pv = MODELS[name]
    MEM = {"tuned": L, "pv1": f"{pv}-{L}", "pv1@0.75": f"{pv}-{L}|a=0.75", "pv1@0.5": f"{pv}-{L}|a=0.5", "pv3": f"pv3-{L}",
           "L@0.75": f"{L}|a=0.75", "L@0.5": f"{L}|a=0.5"}
    meta = {p["id"]: p for p in load_prompts(bench)}
    sc = {s: load_scores(F, m, bench, "geneval") for s, m in MEM.items()}
    miss = [s for s in MEM if not sc[s]]
    if miss:
        print(f"[tab4] {name}: members without scores {miss} -> skipped", flush=True)
        MEM = {s: m for s, m in MEM.items() if s not in miss}
        sc = {s: sc[s] for s in MEM}
    st = {s: load_v(F, m, bench, "softtifa_qwen3vl") for s, m in MEM.items()}
    use_st = all(st.values())
    ids = sorted(p for p in meta if p in keep and all((p, j) in sc[s] and (not use_st or (p, j) in st[s]) for s in MEM for j in range(N)))
    P = len(ids)
    cat = np.array([meta[p]["tag"] for p in ids])
    ACC = {s: np.array([[bool(sc[s][(p, j)]["correct"]) for j in range(N)] for p in ids]).mean(1) for s in MEM}
    ACCST = {s: np.array([[bool(st[s][(p, j)]["correct"]) for j in range(N)] for p in ids]).mean(1) for s in MEM} if use_st else {}
    rng = np.random.default_rng(0)
    BI = {}
    for c in CATS:
        w = np.where(cat == c)[0]
        BI[c] = [w[rng.integers(0, len(w), len(w))] for _ in range(a_.B)]
    w = np.arange(P)
    BI["all"] = [w[rng.integers(0, len(w), len(w))] for _ in range(a_.B)]
    CM = {c: cat == c for c in CATS}
    CM["all"] = np.ones(P, bool)

    def mci(x, c):
        bs = [x[i].mean() for i in BI[c]]
        return dict(mean=float(x[CM[c]].mean()), ci=[float(np.quantile(bs, 0.025)), float(np.quantile(bs, 0.975))], se=float(np.std(bs, ddof=1)))
    R = dict(family=F, bench=bench, L=L, P=P, members=MEM, softtifa=use_st, n_per_cat={c: int(CM[c].sum()) for c in CATS}, by_category={})
    for c in CATS + ["all"]:
        R["by_category"][c] = {s: dict(acc=mci(ACC[s], c), **({"d_acc": mci(ACC[s] - ACC["tuned"], c)} if s != "tuned" else {}),
                                       **({"d_acc_softtifa": mci(ACCST[s] - ACCST["tuned"], c)} if use_st and s != "tuned" else {}))
                               for s in MEM}
    OUT[name] = R
    if name == "sd35-geneval-nokl":
        ref = json.load(open(os.path.join(RESULTS, "highacc", "rewrite_ablation", "ablation.json")))["A_by_category"]
        diffs = [abs(ref[c][s]["d_acc"][i] - [R["by_category"][c][s]["d_acc"]["mean"], *R["by_category"][c][s]["d_acc"]["ci"]][i])
                 for c in CATS + ["all"] for s in ("pv1", "pv1@0.75", "pv1@0.5", "pv3") if s in R["by_category"][c] for i in range(3)]
        R["reproduces_ablation_json_max_abs_diff"] = float(max(diffs))
        print(f"[tab4] no-KL vs ablation.json: max |diff| = {max(diffs):.2e}", flush=True)
    cols = [s for s in ("pv1", "pv1@0.75", "pv1@0.5", "pv3", "L@0.75", "L@0.5") if s in MEM]
    lines += [f"## {name} ({F}, {L}, P = {P})", "", "| category | tuned acc | " + " | ".join(cols) + " |", "|---" * (len(cols) + 2) + "|"]

    def cell(d):
        s = f"{100 * d['mean']:+.1f} ± {100 * d['se']:.1f} [{100 * d['ci'][0]:+.1f}, {100 * d['ci'][1]:+.1f}]"
        return s + (" **" if d["ci"][0] > 0 or d["ci"][1] < 0 else "")
    for c in ["counting", "position", "two_object", "colors", "color_attr", "single_object", "all"]:
        bc = R["by_category"][c]
        lines.append(f"| {c} (n={int(CM[c].sum())}) | {100 * bc['tuned']['acc']['mean']:.1f} | " + " | ".join(cell(bc[s]["d_acc"]) for s in cols) + " |")
    if use_st:
        bc = R["by_category"]["all"]
        lines.append(f"| all, Soft-TIFA | {100 * bc['tuned']['acc']['mean']:.1f} (det.) | " + " | ".join(cell(bc[s]["d_acc_softtifa"]) for s in cols) + " |")
    lines.append("")
prov.stamp(OUT, __file__)
os.makedirs(a_.out, exist_ok=True)
json.dump(OUT, open(os.path.join(a_.out, "rewrite_fail.json"), "w"), indent=1)
open(os.path.join(a_.out, "rewrite_fail.md"), "w").write("\n".join(lines) + "\n")
print("\n".join(lines))
