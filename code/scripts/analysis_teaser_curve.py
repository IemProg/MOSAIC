"""Teaser right panel data (CPU, mosaic env). Workstream A.

python scripts/analysis_teaser_curve.py [--L geneval_nokl] [--ks 1,2,4,8,16] [--B 300] [--H 2]

For each k: MOSAIC (accuracy-targeted portfolio, full method menu) at view (a) of the shared rule (grid accuracy >= tuned model's
accuracy - 2 points on the selection half), held out over the same 50 halvings as analysis_portfolio.py (rng seed 1), so the points at
k = 4, 8, 16 reproduce results/e2/geneval200__<L>/portfolio.json ('a|portfolio'). The best single setting (same rule, singles of the menu), the tuned model and the base are evaluated on the same
evaluation halves. 95% CIs: paired prompt bootstrap (B resamples x H halvings, optimizer re-fitted in each). Relative gain = MOSAIC / tuned - 1.
Writes MOSAIC/figures/teaser_curve.json.
"""
import argparse
import json
import os
import sys

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--L", default="geneval_nokl")
ap.add_argument("--ks", default="1,2,4,8,16")
ap.add_argument("--B", type=int, default=300)
ap.add_argument("--H", type=int, default=2)
a_ = ap.parse_args()
HERE = os.path.dirname(os.path.abspath(__file__))
src = open(os.path.join(HERE, "analysis_portfolio.py")).read()
head = src.split("res = dict(family=FAMILY, bench=args.bench")[0]
argv0 = list(sys.argv)
sys.argv = [sys.argv[0], "--L", a_.L, "--ks", a_.ks, "--skip_ablation"]
g = {"__file__": os.path.join(HERE, "analysis_portfolio.py"), "__name__": "portfolio_lib"}
exec(compile(head, "analysis_portfolio.py(head)", "exec"), g)
sys.argv = argv0
P, L, Bm, acc1, cov_pp, acc_pp, portfolio_points, rule_choose, prov = (g[x] for x in ("P", "L", "Bm", "acc1", "cov_pp", "acc_pp",
                                                                                       "portfolio_points", "rule_choose", "prov"))
menu = g["DEFAULT_MENU"]
from mosaic.paths import ROOT  # noqa: E402


def one(k, sel, ev):
    pts = portfolio_points(menu, k, sel)
    port = [(cov_pp(menu, b, k), acc_pp(menu, b, k), b) for b in pts]
    t = acc1[L][sel].mean() - 0.02
    j = rule_choose(port, sel, t)
    singles = [(cov_pp([m], (k,), k), acc1[m], m) for m in menu]
    js = rule_choose(singles, sel, t)
    cL, cB = cov_pp([L], (k,), k), cov_pp([Bm], (k,), k)
    return dict(port=port[j][0][ev].mean(), port_acc=port[j][1][ev].mean(), L=cL[ev].mean(), L_acc=acc1[L][ev].mean(),
                best=singles[js][0][ev].mean(), best_acc=singles[js][1][ev].mean(), best_name=singles[js][2],
                B=cB[ev].mean(), B_acc=acc1[Bm][ev].mean())


out = dict(L=L, P=P, menu=menu, view="a (grid accuracy >= tuned - 2 pts, held out)", B=a_.B, H=a_.H, per_k={})
for k in [int(x) for x in a_.ks.split(",")]:
    r0 = np.random.default_rng(1)
    runs = []
    for _ in range(50):
        perm = r0.permutation(P)
        runs.append(one(k, perm[: P // 2], perm[P // 2:]))
    pt = {key: float(np.mean([r[key] for r in runs])) for key in runs[0] if key != "best_name"}
    names = [r["best_name"] for r in runs]
    pt_best_name = max(sorted(set(names)), key=names.count)
    rng = np.random.default_rng(0)
    bs = {key: [] for key in ("port", "L", "B", "best", "gain", "gain_best")}
    for b in range(a_.B):
        idx = rng.integers(0, P, P)
        rr = []
        for _ in range(a_.H):
            perm = idx[rng.permutation(P)]
            rr.append(one(k, perm[: P // 2], perm[P // 2:]))
        bs["gain_best"].append(np.mean([r["port"] - r["best"] for r in rr]))
        for key in ("port", "L", "B", "best"):
            bs[key].append(np.mean([r[key] for r in rr]))
        bs["gain"].append(np.mean([r["port"] - r["L"] for r in rr]))
    ci = {key: [float(np.quantile(v, 0.025)), float(np.quantile(v, 0.975))] for key, v in bs.items()}
    out["per_k"][str(k)] = dict(point=pt, ci=ci, rel_gain=pt["port"] / pt["L"] - 1, best_name=pt_best_name,
                                best_share=names.count(pt_best_name) / len(names))
    print(f"k={k}: MOSAIC {pt['port']:.2f} ({100 * pt['port_acc']:.1f}%) vs tuned {pt['L']:.2f} ({100 * pt['L_acc']:.1f}%), "
          f"+{100 * (pt['port'] / pt['L'] - 1):.0f}%; best single {pt['best']:.2f} ({100 * pt['best_acc']:.1f}%, {pt_best_name}); base {pt['B']:.2f} ({100 * pt['B_acc']:.1f}%)", flush=True)
prov.stamp(out, __file__)
json.dump(out, open(os.path.join(ROOT, "MOSAIC", "figures", "teaser_curve.json"), "w"), indent=1)
