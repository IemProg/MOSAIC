"""Fig. 5 data, v2 (PLAN_v4 A7; CPU, mosaic env). Workstream A.

python scripts/analysis_qual_v2.py [--k 8] [--n_prompts 2] [--seed 2028]     -> MOSAIC/figures/qual_v2.json

RULE (stated in the caption): 2-fold cross-fit over the 150 GenEval prompts (fold seed 2026, as the teaser rule). On each training half, the
best single setting and MOSAIC (final menu: 19 settings + prompt variants + preview selection) are chosen ONCE by the shared rule at the
tuned model's accuracy target (grid accuracy >= tuned - 2 pts), so the best single setting is fixed per split. Prompts: numpy
default_rng(seed).choice over all test-half prompts (teaser prompt excluded), no other conditioning. Rows: tuned model (seeds j = 0..k-1),
best single setting, MOSAIC (tiles in menu order of the share vector; plain settings use seeds j = 0, 1, ...; a preview-selection block is one
seeded realisation of WS-H's rule). Per row: correct count, distinct correct images (layout x colour, letters pooled over the rows), and the
mean pairwise DreamSim distance of the row's k images (DreamSim v0.2.1 ensemble, CPU).
"""
import argparse
import json
import os
import sys

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--k", type=int, default=8)
ap.add_argument("--n_prompts", type=int, default=2)
ap.add_argument("--seed", type=int, default=2028)
ap.add_argument("--menu", default="1x", choices=["1x", "final"], help="1x: 19 settings + prompt rewrites (paper's MOSAIC since 2026-10-30); final: + simulated preview selection")
ap.add_argument("--extra", default="", help="1x menu members beyond pv1 (M5/M6)")
ap.add_argument("--tag", default="")
ap.add_argument("--middle", default="best", choices=["best", "rewrites"], help="middle row: best single setting, or prompt rewrites alone (select-and-mix framing, 2026-11-04)")
a_ = ap.parse_args()
k = a_.k
HERE = os.path.dirname(os.path.abspath(__file__))
src = open(os.path.join(HERE, "analysis_teaser_rule_v2.py")).read()
src = src.replace('"--ks", str(k)]', '"--ks", str(k)] + ["--extra", EXTRA_] * bool(EXTRA_)', 1)
defs = src.split("TP = json.load(")[0]
argv0 = list(sys.argv)
sys.argv = [os.path.join(HERE, "analysis_teaser_rule_v2.py"), "--k", str(k)]
g = {"__file__": os.path.join(HERE, "analysis_teaser_rule_v2.py"), "__name__": "rule_lib", "EXTRA_": a_.extra}
exec(compile(defs, "analysis_teaser_rule_v2.py(defs)", "exec"), g)
sys.argv = argv0
P, L, ids, acc1, rule_choose, meta, MENUF, fam_points, prov, md = (g[x] for x in ("P", "L", "ids", "acc1", "rule_choose", "meta", "MENUF", "fam_points", "prov", "md"))
singles, NFE = g["g"]["singles"], g["g"]["NFE"]
if a_.menu == "1x":
    MENUF = g["g"]["MENU1"]
# re-use the tile machinery of the teaser rule (paths, verdicts, selection realisations)
tail = src.split("TP = json.load(")[1]
tile_src = tail[tail.index("# ---- image paths"):tail.index("cands = []")]
exec(compile(tile_src, "analysis_teaser_rule_v2.py(tiles)", "exec"), g)
displayed, tile = g["displayed"], g["tile"]
from mosaic.paths import ROOT  # noqa: E402

rng = np.random.default_rng(2026)
perm = rng.permutation(P)
folds = [perm[: P // 2], perm[P // 2:]]
choice = {}
for f in range(2):
    tr = folds[1 - f]
    t = acc1[L][tr].mean() - 0.02
    F = fam_points(MENUF, k, tr)
    c, a, (mm, bb) = F[rule_choose(F, tr, t)]
    S1 = singles(MENUF, k)
    _, _, (sm, sb) = S1[rule_choose(S1, tr, t)]
    choice[f] = dict(mosaic={m: int(b) for m, b in zip(mm, bb) if b}, best=sm[0])
teaser_id = json.load(open(os.path.join(ROOT, "MOSAIC", "figures", "teaser_rule.json")))["chosen"]["id"]
cand = [int(p) for f in range(2) for p in folds[f] if ids[p] != teaser_id]
pick = np.random.default_rng(a_.seed).choice(cand, a_.n_prompts, replace=False)
fold_of = {int(p): f for f in range(2) for p in folds[f]}

from mosaic.metrics.embed_extra import DreamSim  # noqa: E402
from PIL import Image  # noqa: E402
DS = DreamSim(device="cpu")


def pdist(tiles):
    e = DS([Image.open(t["path"]).convert("RGB") for t in tiles])
    S_ = e @ e.T
    return float(1 - S_[np.triu_indices(len(tiles), 1)].mean())


rows = []
for p in pick:
    pid, f = ids[p], fold_of[int(p)]
    ch = choice[f]
    d = displayed(dict(id=pid, pi=int(p), shares=ch["mosaic"]))          # MOSAIC + tuned rows, modes pooled over them
    best_m = ch["best"] if a_.middle == "best" else g["g"]["PV"]
    d_best = displayed(dict(id=pid, pi=int(p), shares={best_m: k}))
    # pool letters over the three rows
    lut = {}
    allrows = {"tuned": d["lora_grid"], ("best" if a_.middle == "best" else "rewrites"): d_best["portfolio_grid"], "mosaic": d["portfolio_grid"]}
    for r_ in allrows.values():
        for t_ in r_:
            t_["mode"] = -1 if t_["key"] is None else lut.setdefault(t_["key"], len(lut))
    rec = dict(id=pid, prompt=meta[pid]["prompt"], fold=f, best_setting=best_m, mosaic_shares=ch["mosaic"],
               nfe_mosaic=float(sum(NFE[m] * b for m, b in ch["mosaic"].items()) / k / 80), nfe_best=NFE[best_m] / 80, rows={})
    for nm, r_ in allrows.items():
        rec["rows"][nm] = dict(tiles=[{kk: v for kk, v in t_.items() if kk != "key"} for t_ in r_], correct=sum(t_["correct"] for t_ in r_),
                               distinct=len({t_["mode"] for t_ in r_ if t_["mode"] >= 0}), dreamsim=pdist(r_))
    rows.append(rec)
    print(pid, rec["prompt"], {nm: (x["correct"], x["distinct"], round(x["dreamsim"], 3)) for nm, x in rec["rows"].items()}, best_m, ch["mosaic"], flush=True)
out = dict(middle=a_.middle, rule=__doc__.split("RULE (stated in the caption):")[1].strip(), k=k, seed=a_.seed, choices={str(f): v for f, v in choice.items()}, prompts=rows)
prov.stamp(out, __file__)
json.dump(out, open(os.path.join(ROOT, "MOSAIC", "figures", f"qual_v2{a_.tag}.json"), "w"), indent=1)
print("[qual v2] wrote MOSAIC/figures/qual_v2.json")
