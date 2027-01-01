"""Fig. 5 under the select-and-mix framing (user decision 2026-11-04, PLAN_v4 section 13; CPU, mosaic env). Workstream A.

python scripts/analysis_qual_quantile_m56.py --write_rule   -> MOSAIC/figures/qual_quantile_rule_m56.json (rule only, before any selection)
python scripts/analysis_qual_quantile_m56.py                -> MOSAIC/figures/qual_quantile_m56.json (+ results/qual1024/qual_quantile_manifest_m56.json)

RULE: MOSAIC = held-out search over the 1x menu (19 settings + prompt rewrites + rewrites at LoRA strength 0.75 and 0.5 + colour-free
rewrites; one sampler call per image), no-KL GenEval LoRA, k = 8, grid accuracy >= tuned - 2 points. 2-fold cross-fit over the 150 GenEval
prompts (fold seed 2026): on each training half MOSAIC's operating point (setting(s) and shares) is fixed by the shared rule. Each held-out
prompt's gain = its expected distinct correct images at k = 8 (unbiased over seeds) under MOSAIC minus under prompt rewrites alone (16 LLM
rewrites at full LoRA strength, the fixed baseline; no feasibility filter). Excluded: the teaser prompt (geneval_0064) and the mode-map prompt
(geneval_0151). Shown: the prompts whose gain is closest to the 50th, 75th and 90th percentile of the gains of the remaining held-out prompts
(ties: lower prompt id). Rows: tuned model (seeds j = 0..7), prompt rewrites alone (seeds j = 0..7) and MOSAIC (tiles in menu order of the
share vector, seeds j = 0, 1, ... per setting), 512 px, with correct / distinct counts (layout x colour, letters pooled over the rows) and the
mean pairwise DreamSim distance (v0.2.1, CPU) per row. Chosen by this rule, not by hand.
"""
import argparse
import json
import os
import sys

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--write_rule", action="store_true")
ap.add_argument("--extra", default="pv1-geneval_nokl|a=0.75;pv1-geneval_nokl|a=0.5;pv3-geneval_nokl", help="1x menu members beyond pv1")
a_ = ap.parse_args()
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
RULE = __doc__.split("RULE:")[1].strip()
EXCL = ["geneval_0064", "geneval_0151"]
PCTS = [50, 75, 90]
rule_path = os.path.join(ROOT, "MOSAIC", "figures", "qual_quantile_rule_m56.json")
if a_.write_rule:
    sys.path.insert(0, HERE)
    import analysis_provenance as prov
    out = dict(rule=RULE, percentiles=PCTS, excluded=EXCL, k=8, fold_seed=2026, menu="19 settings + prompt rewrites + rewrites at LoRA 0.75 / 0.5 + colour-free rewrites (1x)", extra=a_.extra, baseline="prompt rewrites alone (pv1-geneval_nokl)", target="tuned - 2 pts")
    prov.stamp(out, __file__)
    json.dump(out, open(rule_path, "w"), indent=1)
    print("[quantile] rule written", rule_path)
    sys.exit(0)
assert os.path.exists(rule_path), "write the rule first (--write_rule)"
src = open(os.path.join(HERE, "analysis_teaser_rule_v2.py")).read()
argv0 = list(sys.argv)
sys.argv = [os.path.join(HERE, "analysis_teaser_rule_v2.py"), "--k", "8"]
g = {"__file__": os.path.join(HERE, "analysis_teaser_rule_v2.py"), "__name__": "rule_lib"}
src = src.replace('"--ks", str(k)]', '"--ks", str(k)] + ["--extra", EXTRA_] * bool(EXTRA_)', 1); g["EXTRA_"] = a_.extra
exec(compile(src.split("TP = json.load(")[0], "rule_v2(defs)", "exec"), g)
tail = src.split("TP = json.load(")[1]
exec(compile(tail[tail.index("# ---- image paths"):tail.index("cands = []")], "rule_v2(tiles)", "exec"), g)
sys.argv = argv0
gg = g["g"]
P, L, ids, acc1, rule_choose, meta, prov, k = (g[x] for x in ("P", "L", "ids", "acc1", "rule_choose", "meta", "prov", "k"))
Bm = g["g"]["Bm"]
cov_pp, acc_pp, fam_points, singles = gg["cov_pp"], gg["acc_pp"], gg["fam_points"], gg["singles"]
MENU1, MENU19, PV = gg["MENU1"], gg["MENU19"], gg["PV"]
displayed = g["displayed"]
r_ = np.random.default_rng(7)
draws = [tuple(np.bincount(r_.integers(0, len(MENU19), k), minlength=len(MENU19))) for _ in range(400)]
comps, cnt = np.unique(np.array(draws), axis=0, return_counts=True)
UNI = (sum(w * cov_pp(MENU19, tuple(int(x) for x in b), k) for w, b in zip(cnt / cnt.sum(), comps)), np.mean([acc1[m] for m in MENU19], axis=0))
rng = np.random.default_rng(2026)
perm = rng.permutation(P)
folds = [perm[: P // 2], perm[P // 2:]]
rows, fold_choice = [], {}
for f in range(2):
    tr, te = folds[1 - f], folds[f]
    t = acc1[L][tr].mean() - 0.02
    F = fam_points(MENU1, k, tr)
    cM, aM, (mm, bb) = F[rule_choose(F, tr, t)]
    refs = {}
    S1 = singles(MENU1, k)
    j = rule_choose(S1, tr, t)
    if j is not None:
        refs["best single setting"] = (S1[j][0], S1[j][1], S1[j][2])
    NV = [(cov_pp([L, Bm], (x, k - x), k), acc_pp([L, Bm], (x, k - x), k), ((L, Bm), (x, k - x))) for x in range(k + 1)]
    j = rule_choose(NV, tr, t)
    if j is not None:
        refs["naive mixing"] = NV[j]
    if UNI[1][tr].mean() >= t - 1e-12:
        refs["uniform shares"] = (UNI[0], UNI[1], (("uniform",), (k,)))
    if PV and acc1[PV][tr].mean() >= t - 1e-12:
        refs["prompt rewrites"] = (cov_pp([PV], (k,), k), acc1[PV], ((PV,), (k,)))
    sref = max(refs, key=lambda r: refs[r][0][tr].mean())   # strongest reference: recorded only
    rname, rc = "prompt rewrites alone", cov_pp([PV], (k,), k)   # the figure's baseline (rule): prompt rewrites alone, fixed
    refs[rname] = (rc, acc1[PV], ((PV,), (k,)))
    fold_choice[f] = dict(mosaic={m: int(b) for m, b in zip(mm, bb) if b}, reference=rname,
                          reference_setting={m: int(b) for m, b in zip(*refs[rname][2]) if b},
                          strongest_reference=sref, strongest_reference_setting={m: int(b) for m, b in zip(*refs[sref][2]) if b})
    for p in te:
        rows.append(dict(id=ids[p], pi=int(p), fold=f, gain=float(cM[p] - rc[p]), mosaic_cov=float(cM[p]), ref_cov=float(rc[p])))
pool = sorted([r for r in rows if r["id"] not in EXCL], key=lambda r: (r["gain"], r["id"]))
gains = np.array([r["gain"] for r in pool])
picks = []
for q in PCTS:
    v = float(np.percentile(gains, q))
    best = min(pool, key=lambda r: (abs(r["gain"] - v), r["id"]))
    picks.append(dict(best, percentile=q, percentile_value=v))
from mosaic.metrics.embed_extra import DreamSim  # noqa: E402
from PIL import Image  # noqa: E402
DS = DreamSim(device="cpu")


def pdist(tiles):
    e = DS([Image.open(t["path"]).convert("RGB") for t in tiles])
    return float(1 - (e @ e.T)[np.triu_indices(len(tiles), 1)].mean())


out_p, man = [], []
for pk in picks:
    fc = fold_choice[pk["fold"]]
    d = displayed(dict(id=pk["id"], pi=pk["pi"], shares=fc["mosaic"]))
    dpv = displayed(dict(id=pk["id"], pi=pk["pi"], shares={PV: k}))
    rec = dict(pk, prompt=meta[pk["id"]]["prompt"], mosaic_shares=fc["mosaic"], reference=fc["reference"], reference_setting=fc["reference_setting"],
               rows={})
    lut_ = {}   # mode ids (letters) pooled over the three rows
    for tl in (d["lora_grid"], dpv["portfolio_grid"], d["portfolio_grid"]):
        for t_ in tl:
            t_["mode"] = -1 if t_["key"] is None else lut_.setdefault(t_["key"], len(lut_))
    for nm, tl in (("tuned", d["lora_grid"]), ("rewrites", dpv["portfolio_grid"]), ("mosaic", d["portfolio_grid"])):
        rec["rows"][nm] = dict(tiles=[{kk: v for kk, v in t_.items() if kk != "key"} for t_ in tl], correct=sum(t_["correct"] for t_ in tl),
                               distinct=len({t_["mode"] for t_ in tl if t_["mode"] >= 0}), dreamsim=pdist(tl))
        for t_ in tl:
            man.append(dict(figure=f"qualq_{nm}", member=t_["member"], j=t_["j"], path=t_["path"], id=pk["id"], percentile=pk["percentile"]))
    out_p.append(rec)
    print(f"p{pk['percentile']}: {pk['id']} {rec['prompt']!r} gain {pk['gain']:+.2f} (pct value {pk['percentile_value']:+.2f}); "
          f"ref {fc['reference']} {fc['reference_setting']}; MOSAIC {fc['mosaic']}; "
          f"tuned {rec['rows']['tuned']['correct']}/8 {rec['rows']['tuned']['distinct']} DS {rec['rows']['tuned']['dreamsim']:.2f}; "
          f"rewrites {rec['rows']['rewrites']['correct']}/8 {rec['rows']['rewrites']['distinct']} DS {rec['rows']['rewrites']['dreamsim']:.2f}; "
          f"MOSAIC {rec['rows']['mosaic']['correct']}/8 {rec['rows']['mosaic']['distinct']} DS {rec['rows']['mosaic']['dreamsim']:.2f}", flush=True)
res = dict(rule=RULE, n_pool=len(pool), gain_quantiles={q: float(np.percentile(gains, q)) for q in (10, 25, 50, 75, 90)}, fold_choice=fold_choice,
           prompts=out_p)
prov.stamp(res, __file__)
json.dump(res, open(os.path.join(ROOT, "MOSAIC", "figures", "qual_quantile_m56.json"), "w"), indent=1)
json.dump(dict(note="Fig. 5, select-and-mix (rule MOSAIC/figures/qual_quantile_rule_m56.json): tuned + rewrites + MOSAIC tiles of the 50/75/90th-percentile "
                    "prompts. Same format as qual1024_manifest.json. Written by WS-A.", tiles=man),
          open(os.path.join(ROOT, "results", "qual1024", "qual_quantile_manifest_m56.json"), "w"), indent=1)
print("[quantile] wrote qual_quantile_m56.json and results/qual1024/qual_quantile_manifest_m56.json")
