"""Reviewer check C2 (2026-11-13): accuracy-slack sensitivity of MOSAIC (1x) vs the best single setting (1x), plain prompt rewrites and
the strongest reference (1x), at accuracy target = tuned acc (selection half) - s, s in {0, 1, 2, 3} points, plus the unconstrained view.
CPU only, mosaic env:
  PYTHONNOUSERSITE=1 python code/scripts/review_checks/slack.py <pair> [--restrict] [--procs 6]
-> results/review_checks/slack_<pair>[_r8].json
Protocol = analysis_final.py (head exec'd unchanged; same menu, k = 8, 50 halvings with rng 1, paired prompt bootstrap B = 500 x H = 2 with
rng 0 and every choice re-made, the shared selection rule). Only the target in the 'a' view is varied; families are computed exactly as in
analysis_final.run() (MOSAIC (final)/(19 settings) omitted). s = 2 reproduces final.json's 'a' view.
"""
import argparse
import hashlib
import json
import os
import sys
from multiprocessing import Pool

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import protocol  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("pair")
ap.add_argument("--restrict", action="store_true")
ap.add_argument("--procs", type=int, default=6)
ap.add_argument("--B", type=int, default=500)
ap.add_argument("--H", type=int, default=2)
A = ap.parse_args()
K = 8
SLACKS = [0.0, 0.01, 0.02, 0.03]
G = protocol.load(A.pair, ks=str(K), extra_args=(["--restrict_base_k", "8"] if A.restrict else []))
L, Bm, MENU1, PV, SUB, NS, acc1 = (G[x] for x in ("L", "Bm", "MENU1", "PV", "SUB", "NS", "acc1"))
fam_points, singles, rule_choose, cov_pp, acc_pp, uniform_pp = (G[x] for x in ("fam_points", "singles", "rule_choose", "cov_pp", "acc_pp", "uniform_pp"))
FAMS = ["MOSAIC (1x NFE)", "best single setting (1x)", "prompt variants alone", "naive mixing", "uniform shares", "tuned"]


def run(sel, ev):
    fam = {"MOSAIC (1x NFE)": fam_points(MENU1, K, sel), "best single setting (1x)": singles(MENU1, K),
           "prompt variants alone": singles([PV], K) if PV else None,
           "naive mixing": [(cov_pp([L, Bm], (x, K - x), K), acc_pp([L, Bm], (x, K - x), K), ((L, Bm), (x, K - x))) for x in range(K + 1)],
           "tuned": singles([L], K), "uniform shares": [(*uniform_pp(K), (("uniform",), (K,)))]}
    views = [("u", 0.0)] + [(f"s{int(round(100 * s))}", float(acc1[L][sel].mean() - s)) for s in SLACKS]
    out = {}
    for v, t in views:
        for nm, F in fam.items():
            if not F:
                continue
            if nm in ("prompt variants alone", "tuned", "uniform shares"):
                j, feas = 0, bool(F[0][1][sel].mean() >= t - 1e-12)
            else:
                j = rule_choose(F, sel, t)
                feas = j is not None
            if j is None:
                continue
            c, a, (mm, b) = F[j]
            out[(v, nm)] = (float(c[ev].mean()), float(a[ev].mean()), feas, float(c[sel].mean()), (mm, b))
        cands = [out[(v, r)] + (r,) for r in ("best single setting (1x)", "naive mixing", "uniform shares", "prompt variants alone") if (v, r) in out and out[(v, r)][2]]
        if cands:
            out[(v, "strongest reference (1x)")] = max(cands, key=lambda z: z[3])
    return out


def run_pair(args):
    return [run(perm[: NS // 2], perm[NS // 2:]) for perm in args]


VIEWS = ["u"] + [f"s{int(round(100 * s))}" for s in SLACKS]
REFS = ["best single setting (1x)", "prompt variants alone", "strongest reference (1x)", "tuned", "naive mixing"]

if __name__ == "__main__":
    uniform_pp(K)
    r0 = np.random.default_rng(1)
    halv = [[SUB[r0.permutation(NS)]] for _ in range(50)]
    rng = np.random.default_rng(0)
    boots = []
    for _ in range(A.B):
        idx = SUB[rng.integers(0, NS, NS)]
        boots.append([idx[rng.permutation(NS)] for _ in range(A.H)])
    with Pool(A.procs) as pool:
        runs = [r[0] for r in pool.map(run_pair, halv)]
        brr = pool.map(run_pair, boots, chunksize=4)
    res = dict(pair=A.pair, restricted=A.restrict, prompts=int(NS), k=K, B=A.B, H=A.H, views={})
    for v in VIEWS:
        pts = {}
        for nm in FAMS + ["strongest reference (1x)"]:
            vals = [r[(v, nm)] for r in runs if (v, nm) in r]
            if vals:
                pts[nm] = dict(cov=float(np.mean([x[0] for x in vals])), acc=float(np.mean([x[1] for x in vals])),
                               feasible=float(np.mean([x[2] for x in vals])) * len(vals) / len(runs))
        cons = {}
        for y in REFS:
            d = [r[(v, "MOSAIC (1x NFE)")][0] - r[(v, y)][0] for r in runs if (v, "MOSAIC (1x NFE)") in r and (v, y) in r]
            bs = []
            for rr in brr:
                dd = [r[(v, "MOSAIC (1x NFE)")][0] - r[(v, y)][0] for r in rr if (v, "MOSAIC (1x NFE)") in r and (v, y) in r]
                if dd:
                    bs.append(np.mean(dd))
            if d and bs:
                lo, hi = np.quantile(bs, [0.025, 0.975])
                cons[f"MOSAIC (1x NFE) - {y}"] = dict(cov=float(np.mean(d)), ci=[float(lo), float(hi)], se=float(np.std(bs, ddof=1)),
                                                      sig=bool(lo > 0 or hi < 0), n_boot=len(bs))
        target = None if v == "u" else float(np.mean([acc1[L][perm[0][: NS // 2]].mean() for perm in halv]) - SLACKS[VIEWS.index(v) - 1])
        res["views"][v] = dict(target_mean=target, points=pts, contrasts=cons)
    here = os.path.abspath(__file__)
    res["code_sha"] = {os.path.relpath(f, protocol.ROOT): hashlib.sha256(open(f, "rb").read()).hexdigest()
                       for f in (here, os.path.join(os.path.dirname(here), "protocol.py"), os.path.join(protocol.SCRIPTS, "analysis_final.py"),
                                 os.path.join(protocol.SCRIPTS, "analysis_portfolio.py"))}
    res["command"] = "PYTHONNOUSERSITE=1 python code/scripts/review_checks/slack.py " + " ".join(sys.argv[1:])
    out = os.path.join(protocol.RES, "review_checks", f"slack_{A.pair}{'_r8' if A.restrict else ''}.json")
    json.dump(res, open(out, "w"), indent=1)
    for v in VIEWS:
        r = res["views"][v]
        print(v, {nm: f"{x['cov']:.2f}/{100 * x['acc']:.1f}/{x['feasible']:.2f}" for nm, x in r["points"].items()})
        print("   ", {nm: f"{x['cov']:+.2f} [{x['ci'][0]:+.2f},{x['ci'][1]:+.2f}]" for nm, x in r["contrasts"].items()})
    print("wrote", out)
