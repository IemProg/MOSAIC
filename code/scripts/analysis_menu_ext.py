"""REVIEW_v2 §4 #3/#4 (CPU, workstream A): prompt-variants member in the MOSAIC menu, prompt variants as a standalone baseline,
and the uniform-shares ablation.

python scripts/analysis_menu_ext.py --L geneval_nokl --pv pv1-geneval_nokl        -> results/e2/geneval200__geneval_nokl/menu_ext.{json,md}
python scripts/analysis_menu_ext.py --pair sd35-pick-kl                           (no prompt-variants member: uniform ablation only)

Families compared on the evaluation half (choices on the selection half, shared rule, views u / a / t; 50 halvings; 95% CIs = paired
prompt bootstrap, B x H halvings, all choices re-made):
  MOSAIC (19-setting menu)               the paper's method
  MOSAIC + prompt variants               same optimizer, menu + the prompt-variants member (WS-H H4: 16 LLM rewrites per prompt)
  prompt variants alone                  single setting, all k images from the rewrites
  uniform shares                         every image's setting drawn uniformly at random from the 19-setting menu
                                         (expected coverage over multinomial share vectors, exact for k <= 4, 400 Monte-Carlo draws above);
                                         no fitting, so its accuracy is whatever it is; compared with MOSAIC at accuracy >= uniform's ("view m")
  best single setting, tuned             reference rows
Every image costs one sampler call in every family (40 steps, CFG: 80 NFE); prompt variants add one LLM rewrite call per prompt (non-NFE).
"""
import argparse
import json
import os
import sys

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--L", default=None)
ap.add_argument("--pair", default=None)
ap.add_argument("--pv", default="")
ap.add_argument("--ks", default="4,8,16")
ap.add_argument("--B", type=int, default=300)
ap.add_argument("--H", type=int, default=2)
ap.add_argument("--mc", type=int, default=400)
a_ = ap.parse_args()
HERE = os.path.dirname(os.path.abspath(__file__))
head = open(os.path.join(HERE, "analysis_portfolio.py")).read().split("res = dict(family=FAMILY, bench=args.bench")[0]
argv0 = list(sys.argv)
sys.argv = [sys.argv[0], "--ks", a_.ks, "--skip_ablation"] + (["--pair", a_.pair] if a_.pair else ["--L", a_.L]) + (["--extra", a_.pv] if a_.pv else [])
g = {"__file__": os.path.join(HERE, "analysis_portfolio.py"), "__name__": "portfolio_lib"}
exec(compile(head, "analysis_portfolio.py(head)", "exec"), g)
sys.argv = argv0
P, L, Bm, acc1, allm = g["P"], g["L"], g["Bm"], g["acc1"], g["allm"]
cov_pp, acc_pp, portfolio_points, rule_choose, prov, pk = (g[x] for x in ("cov_pp", "acc_pp", "portfolio_points", "rule_choose", "prov", "pk"))
from mosaic.paths import RESULTS  # noqa: E402

PV = a_.pv if a_.pv and a_.pv in allm else None
MENU = [m for m in g["DEFAULT_MENU"] if m != PV]
MENU_PV = MENU + [PV] if PV else None
print(f"[menu_ext] {L}: P={P}, menu {len(MENU)}, prompt variants: {PV}", flush=True)


def uniform_pp(k):
    """expected per-prompt coverage / accuracy when each of the k images draws its setting uniformly from MENU."""
    M = len(MENU)
    if k <= 4:
        comps = list(pk.compositions(k, M))
        from math import factorial
        wts = np.array([factorial(k) / np.prod([factorial(x) for x in b]) for b in comps]) / M ** k
    else:
        rng = np.random.default_rng(7)
        draws = [tuple(np.bincount(rng.integers(0, M, k), minlength=M)) for _ in range(a_.mc)]
        comps, cnt = np.unique(np.array(draws), axis=0, return_counts=True)
        comps = [tuple(int(x) for x in c) for c in comps]
        wts = cnt / cnt.sum()
    c = sum(w * cov_pp(MENU, b, k) for w, b in zip(wts, comps))
    return c, np.mean([acc1[m] for m in MENU], axis=0)


def families(k, sel, U):
    fam = {}
    pts = portfolio_points(MENU, k, sel)
    fam["MOSAIC"] = [(cov_pp(MENU, b, k), acc_pp(MENU, b, k)) for b in pts]
    if PV:
        pts2 = portfolio_points(MENU_PV, k, sel)
        fam["MOSAIC + prompt variants"] = [(cov_pp(MENU_PV, b, k), acc_pp(MENU_PV, b, k)) for b in pts2]
        fam["prompt variants alone"] = [(cov_pp([PV], (k,), k), acc1[PV])]
    fam["best single setting"] = [(cov_pp([m], (k,), k), acc1[m]) for m in MENU]
    fam["tuned"] = [(cov_pp([L], (k,), k), acc1[L])]
    fam["uniform shares"] = [U]
    return fam


def run(k, sel, ev, U):
    fam = families(k, sel, U)
    tA = acc1[L][sel].mean() - 0.02
    tU = U[1][sel].mean()
    ts = {"u": 0.0, "a": tA, "m": tU, "t0.90": 0.90, "t0.92": 0.92}
    out = {}
    for v, t in ts.items():
        for nm, F in fam.items():
            if nm in ("uniform shares", "tuned", "prompt variants alone"):
                c, a = F[0]   # fixed settings: no choice, reported as is in every view
                out[(v, nm)] = (float(c[ev].mean()), float(a[ev].mean()), bool(a[sel].mean() >= t - 1e-12))
                continue
            pts = [(c, a, i) for i, (c, a) in enumerate(F)]
            j = rule_choose(pts, sel, t)
            out[(v, nm)] = None if j is None else (float(F[j][0][ev].mean()), float(F[j][1][ev].mean()))
    return out


CONTRASTS = [("MOSAIC + prompt variants", "MOSAIC"), ("MOSAIC", "prompt variants alone"), ("MOSAIC + prompt variants", "prompt variants alone"),
             ("MOSAIC", "uniform shares"), ("MOSAIC", "best single setting")]
VIEWS = ["u", "a", "m", "t0.90", "t0.92"]
res = dict(L=L, P=P, menu=MENU, prompt_variants=PV, per_k={}, nfe="80 per image in every family (40 steps x CFG); prompt variants + 1 LLM call/prompt")
md = [f"# Menu extensions and uniform shares: L = {L} (P = {P}; menu {len(MENU)} settings; prompt-variants member: {PV})", "",
      "Choices on the selection half (shared rule), evaluated on the other half; 50 halvings. 95% CIs: paired prompt bootstrap "
      f"B = {a_.B} x {a_.H} halvings, choices re-made. Views: u unconstrained; a acc >= tuned - 2 pts; m acc >= uniform shares' accuracy; "
      "t0.90 / t0.92 acc >= 0.90 / 0.92. Fixed settings (tuned, prompt variants alone, uniform shares) are the same row in every view "
      "(marked * when they miss the view's accuracy target on the selection half in most halvings; contrasts against a * row are not a valid comparison). Every family: 80 NFE per image.", ""]
for k in [int(x) for x in a_.ks.split(",")]:
    U = uniform_pp(k)
    r0 = np.random.default_rng(1)
    runs = []
    for _ in range(50):
        perm = r0.permutation(P)
        runs.append(run(k, perm[: P // 2], perm[P // 2:], U))
    rng = np.random.default_rng(0)
    boot = {(v, a, b): [] for v in VIEWS for a, b in CONTRASTS}
    for _ in range(a_.B):
        idx = rng.integers(0, P, P)
        rr = []
        for _ in range(a_.H):
            perm = idx[rng.permutation(P)]
            rr.append(run(k, perm[: P // 2], perm[P // 2:], U))
        for v in VIEWS:
            for a, b in CONTRASTS:
                d = [r[(v, a)][0] - r[(v, b)][0] for r in rr if r.get((v, a)) and r.get((v, b))]
                if d:
                    boot[(v, a, b)].append(np.mean(d))
    rec = {}
    names = list(runs[0].keys())
    fams = list(dict.fromkeys(n_ for _, n_ in names))
    md += [f"## k = {k}", "", "| view | " + " | ".join(fams) + " |", "|---" * (len(fams) + 1) + "|"]
    for v in VIEWS:
        row = {}
        cells = []
        for nm in fams:
            vals = [r[(v, nm)] for r in runs if r.get((v, nm))]
            if not vals:
                cells.append("infeasible"); continue
            c, a = float(np.mean([x[0] for x in vals])), float(np.mean([x[1] for x in vals]))
            feas = float(np.mean([x[2] for x in vals])) if len(vals[0]) > 2 else len(vals) / len(runs)
            row[nm] = dict(cov=c, acc=a, feasible=feas)
            cells.append(f"{c:.2f} / {100 * a:.1f}%" + ("*" if feas < 0.5 else ""))
        rec[v] = dict(points=row, contrasts={})
        for a, b in CONTRASTS:
            d = [r[(v, a)][0] - r[(v, b)][0] for r in runs if r.get((v, a)) and r.get((v, b))]
            if d and boot[(v, a, b)]:
                rec[v]["contrasts"][f"{a} - {b}"] = dict(cov=float(np.mean(d)), ci=[float(np.quantile(boot[(v, a, b)], q)) for q in (0.025, 0.975)])
        md.append(f"| {v} | " + " | ".join(cells) + " |")
    md += ["", "| view | " + " | ".join(f"{a} − {b}" for a, b in CONTRASTS) + " |", "|---" * (len(CONTRASTS) + 1) + "|"]
    for v in VIEWS:
        cs = rec[v]["contrasts"]
        md.append(f"| {v} | " + " | ".join((lambda x: f"{x['cov']:+.2f} [{x['ci'][0]:+.2f}, {x['ci'][1]:+.2f}]" if x else "--")(cs.get(f"{a} - {b}"))
                                          for a, b in CONTRASTS) + " |")
    md.append("")
    res["per_k"][str(k)] = rec
    print(f"[menu_ext] k={k} done", flush=True)
prov.stamp(res, __file__)
od = os.path.join(RESULTS, "e2b", a_.pair) if a_.pair else os.path.join(RESULTS, "e2", f"{g['args'].bench}__{L}")
json.dump(res, open(os.path.join(od, "menu_ext.json"), "w"), indent=1, default=float)
open(os.path.join(od, "menu_ext.md"), "w").write("\n".join(md) + "\n")
print("\n".join(md))
