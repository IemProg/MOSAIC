"""Main-paper qualitative figure data (CPU, mosaic env). Workstream A.

python scripts/analysis_qual_portfolio.py [--L geneval_nokl] [--k 8] [--n_prompts 4] [--seed 2028]

RULE (stated in the caption): prompts = numpy default_rng(seed).choice over the E2 prompts whose own best split between the tuned model
and the base at k mixes both (the "interior" set, same rule as the R8 figure; --pool all: no conditioning), excluding the teaser's prompt. For each
prompt, the best single setting and the grid portfolio are chosen on the OTHER half of the prompts (2-fold cross-fit, fold seed 2026),
at the accuracy target "grid accuracy >= tuned model's accuracy - 2 points" (view a of the shared rule). Rows show seeds j = 0..k-1:
tuned model (all k from L); best single setting (all k from that setting); portfolio (images assigned to settings in menu order of the
share vector). Distinct correct images labelled with letters pooled over the three rows. Writes MOSAIC/figures/qual_portfolio.json.
"""
import argparse
import json
import os
import sys

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--L", default="geneval_nokl")
ap.add_argument("--k", type=int, default=8)
ap.add_argument("--n_prompts", type=int, default=4)
ap.add_argument("--seed", type=int, default=2028)
ap.add_argument("--pool", default="interior", choices=["interior", "all"],
                help="interior: prompts whose own best tuned/base split at k mixes both models (same rule as the R8 figure); all: no conditioning")
a_ = ap.parse_args()
HERE = os.path.dirname(os.path.abspath(__file__))
src = open(os.path.join(HERE, "analysis_portfolio.py")).read()
head = src.split("res = dict(family=FAMILY, bench=args.bench")[0]
argv0 = list(sys.argv)
sys.argv = [sys.argv[0], "--L", a_.L, "--ks", str(a_.k), "--skip_ablation"]
g = {"__file__": os.path.join(HERE, "analysis_portfolio.py"), "__name__": "portfolio_lib"}
exec(compile(head, "analysis_portfolio.py(head)", "exec"), g)
sys.argv = argv0
P, L, k, n = g["P"], g["L"], a_.k, g["n"]
ids, acc1, cov_pp, acc_pp, portfolio_points, sc, meta, md, prov = (g[x] for x in ("ids", "acc1", "cov_pp", "acc_pp", "portfolio_points", "sc", "meta", "md", "prov"))
menu = g["DEFAULT_MENU"]
from mosaic.io import read_jsonl_glob  # noqa: E402
from mosaic.paths import ROOT, run_dir  # noqa: E402
from mosaic.tags import member_tag  # noqa: E402

perm = np.random.default_rng(2026).permutation(P)
folds = [perm[: P // 2], perm[P // 2:]]
choice = {}
for f in range(2):
    tr, te = folds[1 - f], folds[f]
    t = acc1[L][tr].mean() - 0.02
    best_m, bv = None, -np.inf   # best single setting at the target
    for m in menu:
        c = cov_pp([m], (k,), k)
        if acc1[m][tr].mean() >= t - 1e-12 and c[tr].mean() > bv:
            best_m, bv = m, c[tr].mean()
    pts = portfolio_points(menu, k, tr)
    bb, bvp = None, -np.inf
    for b in pts:
        c, a = cov_pp(menu, b, k), acc_pp(menu, b, k)
        if a[tr].mean() >= t - 1e-12 and c[tr].mean() > bvp:
            bb, bvp = b, c[tr].mean()
    for p in te:
        choice[ids[p]] = (best_m, bb)
pool = list(range(P))
if a_.pool == "interior":
    Bm = g["Bm"]
    pool = []
    for p in range(P):
        T = [cov_pp([L, Bm], (b, k - b), k)[p] for b in range(k + 1)]
        if max(T[1:k]) > max(T[0], T[k]) + 1e-9:
            pool.append(p)
tr_path = os.path.join(os.path.dirname(HERE), "..", "MOSAIC", "figures", "teaser_rule.json")
teaser_id = json.load(open(tr_path))["chosen"]["id"] if os.path.exists(tr_path) else None
pool = [p for p in pool if ids[p] != teaser_id]   # the teaser's prompt is shown in Fig. 1
sel = sorted(ids[pool[i]] for i in np.random.default_rng(a_.seed).choice(len(pool), a_.n_prompts, replace=False))
paths = {}
for m in set(menu) | {L}:
    for r in read_jsonl_glob(os.path.join(run_dir("sd35m", member_tag(m), "geneval200"), "index", "*.jsonl")):
        paths[(m, r["id"], r["j"])] = r["path"]
out_rows = []
for pid in sel:
    best_m, bb = choice[pid]
    seq = [m for m, s_ in zip(menu, bb) for _ in range(s_)]
    ms = sorted(set(seq) | {L, best_m})
    keys = {m: [md.geneval_mode_key(meta[pid], sc[m][(pid, j)]) for j in range(n)] for m in ms}
    lab = md.mode_labels(keys, None, None)
    tile = lambda m, j: dict(j=j, member=m, path=paths[(m, pid, j)], correct=bool(sc[m][(pid, j)]["correct"]), mode=int(lab[m][j]))  # noqa: E731
    st = lambda gg: dict(correct=sum(x["correct"] for x in gg), modes=len({x["mode"] for x in gg if x["mode"] >= 0}))  # noqa: E731
    rows = dict(tuned=[tile(L, j) for j in range(k)], best=[tile(best_m, j) for j in range(k)], portfolio=[tile(m, j) for j, m in enumerate(seq)])
    out_rows.append(dict(id=pid, prompt=meta[pid]["prompt"], best_setting=best_m, shares=dict(zip(menu, bb)), rows=rows,
                         stats={r_: st(v) for r_, v in rows.items()}))
    print(pid, meta[pid]["prompt"], {r_: st(v) for r_, v in rows.items()}, best_m)
res = dict(pool=a_.pool, n_pool=len(pool), rule=__doc__.split("RULE (stated in the caption):")[1].split("Writes")[0].strip(), L=L, k=k, seed=a_.seed, n_prompts_pool=P,
           target="grid accuracy >= tuned - 2 pts", prompts=out_rows)
prov.stamp(res, __file__)
json.dump(res, open(os.path.join(ROOT, "MOSAIC", "figures", "qual_portfolio.json"), "w"), indent=1)
