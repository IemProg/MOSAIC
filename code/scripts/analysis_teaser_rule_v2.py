"""Pre-declared teaser selection rule, v2 (final MOSAIC menu, author-approved teaser 2026-10-28). CPU, mosaic env. Workstream A.

python scripts/analysis_teaser_rule_v2.py [--k 8]      -> MOSAIC/figures/teaser_rule.json  (v1 kept as teaser_rule_v1.json)

RULE v2 (declared before looking at any candidate grid; changes from v1: final menu, the right panel's operating point and prompt set):
 1. Prompt set = the right panel's (base >= 8 correct among its extra seeds; teaser_plane.json). 2-fold cross-fit (fold seed 2026): on each
    training half the final-menu MOSAIC points (analysis_final.py: 19 settings + prompt variants + preview selection) are fitted and the
    operating point is chosen by the shared rule at the tuned model's accuracy target (grid accuracy >= tuned - 2 pts on the training half),
    i.e. the same operating point as the right panel.
 2. On the test half, each prompt's expected gain at k (MOSAIC coverage - tuned coverage, unbiased over seeds); eligible if the prompt's expected
    MOSAIC grid accuracy >= its tuned grid accuracy - 1/k. Prompts ranked by gain; top quartile kept.
 3. Displayed grids: tuned = seeds j = 0..k-1; MOSAIC tiles assigned to settings in menu order of the share vector, plain settings use seeds
    j = 0, 1, ...; a preview-selection block is ONE realisation of WS-H's selection rule (candidate draw rng seed (2026, prompt index)).
    Among top-quartile prompts keep those whose displayed MOSAIC grid has no more wrong images than the displayed tuned grid (prefer all correct)
    and pick the largest (displayed MOSAIC distinct - displayed tuned distinct); ties -> larger expected gain.
"""
import argparse
import json
import os
import shutil
import sys

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--k", type=int, default=8)
a_ = ap.parse_args()
k = a_.k
HERE = os.path.dirname(os.path.abspath(__file__))
fsrc = open(os.path.join(HERE, "analysis_final.py")).read().split("FAMS = [")[0]
argv0 = list(sys.argv)
sys.argv = [os.path.join(HERE, "analysis_final.py"), "--L", "geneval_nokl", "--ks", str(k)]
g = {"__file__": os.path.join(HERE, "analysis_final.py"), "__name__": "final_lib"}
exec(compile(fsrc, "analysis_final.py(defs)", "exec"), g)
sys.argv = argv0
P, L, ids, acc1, cov_pp, acc_pp, rule_choose, meta, n = (g[x] for x in ("P", "L", "ids", "acc1", "cov_pp", "acc_pp", "rule_choose", "meta", "n"))
MENUF, SEL, PV, fam_points, prov, md, sc = g["MENUF"], g["SEL"], g["PV"], g["fam_points"], g["prov"], g["md"], g["sc"]
from mosaic.analyze import load_scores  # noqa: E402
from mosaic.highacc import sim as HS  # noqa: E402
from mosaic.io import read_jsonl_glob  # noqa: E402
from mosaic.paths import ROOT, run_dir  # noqa: E402
from mosaic.tags import member_tag  # noqa: E402

TP = json.load(open(os.path.join(ROOT, "MOSAIC", "figures", "teaser_plane.json")))
SUBIDS = set(TP["ids_sub"])
SUB = np.array([i for i, pid in enumerate(ids) if pid in SUBIDS])
rng = np.random.default_rng(2026)
perm = SUB[rng.permutation(len(SUB))]
folds = [perm[: len(SUB) // 2], perm[len(SUB) // 2:]]
covL = cov_pp([L], (k,), k)
rows = []
for f in range(2):
    tr, te = folds[1 - f], folds[f]
    F = fam_points(MENUF, k, tr)
    j = rule_choose(F, tr, acc1[L][tr].mean() - 0.02)
    c, a, (mm, bb) = F[j]
    for p in te:
        rows.append(dict(id=ids[p], pi=int(p), fold=f, shares=dict((m, int(b)) for m, b in zip(mm, bb) if b), gain=float(c[p] - covL[p]),
                         acc_port=float(a[p]), acc_lora=float(acc1[L][p]), eligible=bool(a[p] >= acc1[L][p] - 1.0 / k - 1e-12)))
elig = sorted([r for r in rows if r["eligible"]], key=lambda r: -r["gain"])
gains = np.array([r["gain"] for r in elig])
q75 = float(np.quantile(gains, 0.75))
top = [r for r in elig if r["gain"] >= q75]

# ---- image paths and per-image verdict / mode key for every (member, prompt, seed)
pools = HS.pools_for(L)
SELM = {s: (g["ST"]["members"][s]["member"], g["ST"]["members"][s]["m"]) for s in SEL}
paths, rowsd = {}, {}
for m in set([x for x in MENUF if x not in SEL] + [L] + [v[0] for v in SELM.values()]):
    for tag, lo, hi in pools.get(m, [("", 0, 16)]):
        for r in read_jsonl_glob(os.path.join(run_dir("sd35m", member_tag(m), "geneval200", tag), "index", "*.jsonl")):
            if lo <= r["j"] < hi:
                paths[(m, r["id"], r["j"])] = r["path"]
        for kk, r in load_scores("sd35m", m, "geneval200", "geneval", tag).items():
            if lo <= kk[1] < hi:
                rowsd[(m, kk[0], kk[1])] = r
Dsel = HS.Data(L, ids, {m: pools[m] for m in set(v[0] for v in SELM.values())}, P=(16,), bench="geneval200") if SEL else None


def tile(m, pid, j):
    r = rowsd[(m, pid, j)]
    return dict(member=m, j=int(j), path=paths[(m, pid, j)], correct=bool(r["correct"]), key=md.geneval_mode_key(meta[pid], r))


def displayed(r):
    pid, pi = r["id"], r["pi"]
    pt = []
    for m in MENUF:
        b = r["shares"].get(m, 0)
        if not b:
            continue
        if m in SELM:
            base_m, mm = SELM[m]
            x = Dsel.mp[(base_m, pi)]
            loc = HS.run_part(x, dict(member=base_m, method="sel", feat="owl@16", m=mm, qw=1.0), b, {}, set(), np.random.default_rng([2026, pi]))
            pt += [dict(tile(base_m, pid, int(x.js[i])), member=m) for i in loc]
        else:
            pt += [tile(m, pid, j) for j in range(b)]
    lt = [tile(L, pid, j) for j in range(k)]
    lut = {}
    for t_ in lt + pt:
        t_["mode"] = -1 if t_["key"] is None else lut.setdefault(t_["key"], len(lut))
    st = lambda gg: dict(correct=sum(x["correct"] for x in gg), modes=len({x["mode"] for x in gg if x["mode"] >= 0}))  # noqa: E731
    return dict(portfolio_grid=pt, lora_grid=lt, portfolio_stat=st(pt), lora_stat=st(lt))


cands = []
for r in top:
    d = displayed(r)
    cands.append(dict(r, **d, ok=d["portfolio_stat"]["correct"] >= d["lora_stat"]["correct"], all_correct=d["portfolio_stat"]["correct"] == k,
                      dmodes=d["portfolio_stat"]["modes"] - d["lora_stat"]["modes"]))
pool = [c for c in cands if c["ok"]] or cands
pool.sort(key=lambda c: (c["all_correct"], c["dmodes"], c["gain"]), reverse=True)
ch = pool[0]
pct = float(100 * np.mean(gains <= ch["gain"]))
fo = os.path.join(ROOT, "MOSAIC", "figures", "teaser_rule.json")
if os.path.exists(fo) and not os.path.exists(fo.replace(".json", "_v1.json")):
    shutil.copy(fo, fo.replace(".json", "_v1.json"))
clean = lambda gg: [{kk: v for kk, v in t_.items() if kk != "key"} for t_ in gg]  # noqa: E731
out = dict(rule=__doc__.split("RULE v2")[1].strip(), version=2, L=L, k=k, n_prompts=len(SUB), n_eligible=len(elig), q75_gain=q75, n_top=len(top),
           menu=MENUF, nfe=g["NFE"],
           chosen=dict(id=ch["id"], prompt=meta[ch["id"]]["prompt"], tag=meta[ch["id"]]["tag"], gain=ch["gain"], gain_percentile=pct, shares=ch["shares"],
                       acc_port=ch["acc_port"], acc_lora=ch["acc_lora"], portfolio_grid=clean(ch["portfolio_grid"]), lora_grid=clean(ch["lora_grid"]),
                       portfolio_stat=ch["portfolio_stat"], lora_stat=ch["lora_stat"],
                       nfe_grid=float(sum(g["NFE"][m] * b for m, b in ch["shares"].items()) / k / 80)),
           top_quartile=[dict(id=c["id"], prompt=meta[c["id"]]["prompt"], gain=c["gain"], ok=c["ok"], dmodes=c["dmodes"],
                              portfolio_stat=c["portfolio_stat"], lora_stat=c["lora_stat"], shares=c["shares"]) for c in cands],
           ranked_eligible=[dict(id=r["id"], gain=r["gain"]) for r in elig])
prov.stamp(out, __file__)
json.dump(out, open(fo, "w"), indent=1)
print(f"eligible {len(elig)}/{len(SUB)}, top {len(top)}; chosen {ch['id']} {meta[ch['id']]['prompt']!r} gain {ch['gain']:+.2f} (pct {pct:.0f}) "
      f"tuned {ch['lora_stat']} MOSAIC {ch['portfolio_stat']} shares {ch['shares']}")
for c in cands[:10]:
    print("  ", c["id"], meta[c["id"]]["prompt"][:40], f"{c['gain']:+.2f}", c["lora_stat"], c["portfolio_stat"], c["shares"])
