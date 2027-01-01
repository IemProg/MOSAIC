"""Shared selection rule for every method comparison (A and C; DECISIONS.md "Shared rule", declared 2026-10-26). CPU.

python scripts/analysis_pareto.py --L geneval_nokl [--bench geneval200] [--n 16] [--ks 4,8,16] [--B 1000] [--H 10]

RULE (pre-declared, never picked per result):
  Each method FAMILY is a set of operating points (knob strengths, or member sets x integer budgets). Every operating point has
  per-prompt coverage@k (expected distinct correct modes; modes v1 pooled over all sweep members), grid accuracy (mean per-image
  correctness = grid pass@1) and pass@k.
  Selection is held out: on a random half of the prompts (selection half) the family's operating point is chosen as
        argmax coverage  subject to  grid accuracy >= t      (t = accuracy threshold of the view),
  and evaluated on the other half; point estimates average 50 halvings; CIs = paired prompt bootstrap (B resamples x H halvings),
  every choice re-made inside each resample.
  PRIMARY = held-out Pareto frontier: the curve t -> held-out coverage, for t on a grid, per family (frontier_curves).
  Two SCALAR views, both always reported:
     (a) t = accuracy of the LoRA on the selection half minus 2 points  ("matched to the LoRA")
     (b) t = held-out accuracy of MOSAIC's unconstrained choice on the selection half ("matched to MOSAIC")
  plus, for reference only, (u) no constraint (t = 0; C's dev/test view).
Families (equal NFE = 1 member per image, except vmix = 2x, reported apart):
  knob:<f>   single-model family f (weights, time B->L, time L->B, PG, CADS, IG, CFG, SDE eta, temperature if sampled) incl. L itself
  best knob  union of all equal-NFE knob families (X chosen on the selection half)
  MOSAIC     {L, B} all budgets
  {X,B}      union over every knob point m of {m, B} budgets;   {X,L}: union of {m, L};   {X,B,L}: union of {m, B, L}
  hybrid     {L, T0.2} and {L, B, T0.2}  (T = tsw: base for the first tau of the steps, then L)
  time grid  {B, T_fwd(tau_f), T_rev(tau_r), L} for every sampled tau_f, tau_r, all budgets (C's "time grid (both)" superset)
Q1 under the rule, per view: A1 if MOSAIC - best knob > 0 (CI); A2 if not A1 and ({X,B} - best knob > 0 or {X,B,L} - {X,L} > 0) (CI);
else A3. Writes results/e2/<bench>__<L>/pareto_rule.{json,md}.
"""
import argparse
import itertools
import json
import os
import subprocess
import sys
from collections import defaultdict

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import analysis_provenance as prov  # noqa: E402
from mosaic import modes as md  # noqa: E402
from mosaic import passk as pk  # noqa: E402
from mosaic.analyze import load_scores  # noqa: E402
from mosaic.io import load_prompts  # noqa: E402
from mosaic.paths import RESULTS, run_dir  # noqa: E402
from mosaic.tags import member_tag  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--bench", default="geneval200")
ap.add_argument("--L", required=True)
ap.add_argument("--n", type=int, default=16)
ap.add_argument("--ks", default="4,8,16")
ap.add_argument("--B", type=int, default=1000)
ap.add_argument("--H", type=int, default=10)
ap.add_argument("--n_rep", type=int, default=50)
ap.add_argument("--B_curve", type=int, default=200)
ap.add_argument("--members", default=None)
ap.add_argument("--out", default=None)
args = ap.parse_args()
HERE = os.path.dirname(os.path.abspath(__file__))
L, Bm, n = args.L, "base", args.n
if args.members:
    sweep = [m for m in args.members.split(";") if m]
else:
    sweep = []
    for g in ("p0", "p1"):
        sweep += subprocess.run([sys.executable, os.path.join(HERE, "corridor_members.py"), "--sharp", L, "--w_rlg", "1.4", "--group", g],
                                capture_output=True, text=True).stdout.strip().split(";")
meta = {p["id"]: p for p in load_prompts(args.bench)}
allm = [L, Bm] + [m for m in sweep if m not in (L, Bm)]
sc = {m: load_scores("sd35m", m, args.bench, "geneval") for m in allm}
missing = [m for m in allm if not sc[m]]
allm = [m for m in allm if sc[m]]
flagged = prov.guard([run_dir("sd35m", member_tag(m), args.bench) for m in allm], strict=True, need_sha=False)
ids = sorted(pid for pid in meta if all(all((pid, j) in sc[m] for j in range(n)) for m in allm))
P = len(ids)
K = [int(k) for k in args.ks.split(",") if int(k) <= n]
print(f"[rule] {len(allm)} members (missing {missing}), P={P}", flush=True)
cor = {m: np.array([[bool(sc[m][(pid, j)]["correct"]) for j in range(n)] for pid in ids]) for m in allm}
acc1 = {m: cor[m].mean(1) for m in allm}
cnt = {m: [] for m in allm}
for pid in ids:
    keys = {m: [md.geneval_mode_key(meta[pid], sc[m][(pid, j)]) for j in range(n)] for m in allm}
    lab = md.mode_labels(keys, None, None)
    M = int(max(l.max(initial=-1) for l in lab.values()) + 1)
    for m in allm:
        l = lab[m]
        cnt[m].append(np.bincount(l[l >= 0], minlength=M)[:M] if M else np.zeros(0, int))


def family(spec):
    if spec.startswith("tsw:"):
        return "time L->B" if "rev=1" in spec else "time B->L"
    if spec.startswith("vmix:"):
        return "vmix (2x NFE)"
    if spec.startswith("base|"):
        return None
    key = spec.split("|")[1].split("=")[0] if "|" in spec else ""
    return {"a": "weights", "cfg": "CFG", "eta": "SDE eta", "cads": "CADS", "ig": "interval guidance", "pg": "particle guidance",
            "temp": "temperature"}.get(key, key)


FA = {}


def F(m, b):
    if (m, b) not in FA:
        FA[(m, b)] = np.stack([pk.fail_all(n, c, b) if len(c) else np.zeros(0) for c in cnt[m]], 0) if False else \
            [pk.fail_all(n, c, b) if len(c) else np.zeros(0) for c in cnt[m]]
    return FA[(m, b)]


def ops(ms, k, label):
    """All budget splits of member set ms -> arrays (P, nops) C, A, Pk and labels."""
    buds = list(pk.compositions(k, len(ms)))
    C, A, Pk = (np.zeros((P, len(buds))) for _ in range(3))
    for bi, bud in enumerate(buds):
        f = None
        for m, b in zip(ms, bud):
            if b == 0:
                continue
            t = F(m, b)
            f = t if f is None else [x * y for x, y in zip(f, t)]
        C[:, bi] = [float((1 - x).sum()) for x in f]
        A[:, bi] = sum(b * acc1[m] for m, b in zip(ms, bud)) / k
        Pk[:, bi] = pk.portfolio_pass_multi([n] * len(ms), [cor[m].sum(1) for m in ms], bud)
    return C, A, Pk, [f"{label}{tuple(b)}" for b in buds]


def cat(parts):
    return tuple(np.concatenate([p[i] for p in parts], 1) for i in range(3)) + (sum((p[3] for p in parts), []),)


def build(k):
    fams = {}
    knobs = defaultdict(list)
    for m in allm:
        if m in (L, Bm):
            continue
        f = family(m)
        if f:
            knobs[f].append(m)
    single = {m: ops([m], k, m) for m in allm}
    eq_points = []
    for f, ms in knobs.items():
        fams[f"knob:{f}"] = cat([single[L]] + [single[m] for m in ms])
        if f != "vmix (2x NFE)":
            eq_points += ms
    fams["best knob"] = cat([single[L]] + [single[m] for m in eq_points])
    fams["MOSAIC {L,B}"] = ops([L, Bm], k, "LB")
    fams["{X,B}"] = cat([ops([m, Bm], k, f"{m}+B") for m in [L] + eq_points])
    fams["{X,L}"] = cat([single[L]] + [ops([m, L], k, f"{m}+L") for m in eq_points])
    fams["{X,B,L}"] = cat([fams["MOSAIC {L,B}"]] + [ops([m, Bm, L], k, f"{m}+B+L") for m in eq_points])
    fwd = sorted(m for m in allm if m.startswith("tsw:") and "rev=1" not in m)
    rev = sorted(m for m in allm if m.startswith("tsw:") and "rev=1" in m)
    t02 = f"tsw:{L}|tau=0.2"
    if t02 in allm:
        fams["hybrid {L,T0.2}"] = ops([L, t02], k, "LT")
        fams["hybrid {L,B,T0.2}"] = ops([L, Bm, t02], k, "LBT")
    if fwd and rev:
        fams["time grid {B,Tf,Tr,L}"] = cat([ops([Bm, f, r, L], k, f"TG[{f},{r}]") for f, r in itertools.product(fwd, rev)])
    return fams


VIEWS = ("u", "a", "b")


def choose(fam, sel, t, cache=None):
    """argmax selection-half coverage s.t. selection-half grid accuracy >= t (None if infeasible)."""
    if cache is not None:
        cs, as_ = cache
    else:
        cs, as_ = fam[0][sel].mean(0), fam[1][sel].mean(0)
    ok = as_ >= t - 1e-12
    if not ok.any():
        return None
    return int(np.argmax(np.where(ok, cs, -np.inf)))


def halving(fams, sel, ev, thresholds=None):
    """All families under the three views (+ optional extra thresholds). -> {(view, fam): (cov, acc, passk, label) or None}."""
    w = np.bincount(sel, minlength=P).astype(float) / len(sel)
    cache = {name: (w @ fam[0], w @ fam[1]) for name, fam in fams.items()}
    tL = acc1[L][sel].mean() - 0.02
    jm = choose(fams["MOSAIC {L,B}"], sel, 0.0, cache["MOSAIC {L,B}"])
    tM = cache["MOSAIC {L,B}"][1][jm]
    out = {}
    ts = {"u": 0.0, "a": tL, "b": tM}
    if thresholds is not None:
        ts.update({f"t{t:.2f}": t for t in thresholds})
    for v, t in ts.items():
        for name, fam in fams.items():
            j = choose(fam, sel, t, cache[name])
            out[(v, name)] = None if j is None else (fam[0][ev, j].mean(), fam[1][ev, j].mean(), fam[2][ev, j].mean(), fam[3][j])
    return out


CONTRASTS = [("MOSAIC {L,B}", "best knob"), ("{X,B}", "best knob"), ("{X,B,L}", "{X,L}"), ("{X,B,L}", "best knob"),
             ("hybrid {L,T0.2}", "MOSAIC {L,B}"), ("hybrid {L,B,T0.2}", "MOSAIC {L,B}"), ("time grid {B,Tf,Tr,L}", "MOSAIC {L,B}"),
             ("time grid {B,Tf,Tr,L}", "best knob"), ("hybrid {L,T0.2}", "best knob"), ("hybrid {L,B,T0.2}", "best knob")]


def dvals(runs, v, a, b):
    xs = [r[(v, a)][0] - r[(v, b)][0] for r in runs if r.get((v, a)) and r.get((v, b))]
    ys = [r[(v, a)][1] - r[(v, b)][1] for r in runs if r.get((v, a)) and r.get((v, b))]
    return (np.mean(xs) if xs else np.nan), (np.mean(ys) if ys else np.nan), len(xs) / len(runs)


def q1(cis, v):
    pos = lambda key: key in cis and cis[key]["cov_ci"][0] > 0  # noqa: E731
    if pos(f"{v}|MOSAIC {{L,B}} - best knob"):
        return "A1"
    if pos(f"{v}|{{X,B}} - best knob") or pos(f"{v}|{{X,B,L}} - {{X,L}}"):
        return "A2"
    return "A3"


res = dict(bench=args.bench, L=L, n=n, P=P, K=K, missing=missing, rule=__doc__.split("RULE (pre-declared, never picked per result):")[1].split("Writes")[0].strip(),
           per_k={}, superseded_inputs=flagged)
mdl = [f"# Shared selection rule: {args.bench}, L = {L} (P = {P}, n = {n}; generated by code/scripts/analysis_pareto.py)", "",
       "Views: (u) no constraint [reference]; (a) grid accuracy >= LoRA - 2 pts; (b) grid accuracy >= MOSAIC's held-out accuracy. "
       "Choice of each family's operating point on a selection half (argmax coverage s.t. accuracy >= t), evaluated on the other half; "
       f"95% CIs: paired prompt bootstrap B = {args.B} x {args.H} halvings, all choices re-made. Primary = held-out frontier curves.", ""]
TGRID = np.round(np.arange(0.60, 0.97, 0.02), 2)
for k in K:
    fams = build(k)
    r0 = np.random.default_rng(1)
    runs = [halving(fams, *(lambda p: (p[: P // 2], p[P // 2:]))(r0.permutation(P)), thresholds=TGRID) for _ in range(args.n_rep)]
    point = {}
    for (v, name) in runs[0]:
        vals = [r[(v, name)] for r in runs if r[(v, name)]]
        if vals:
            point[f"{v}|{name}"] = dict(cov=float(np.mean([x[0] for x in vals])), acc=float(np.mean([x[1] for x in vals])),
                                        passk=float(np.mean([x[2] for x in vals])), feasible=len(vals) / len(runs),
                                        choice=max(sorted(set(x[3] for x in vals)), key=[x[3] for x in vals].count))
    rng = np.random.default_rng(0)
    boot = defaultdict(list)
    for b in range(args.B):
        idx = rng.integers(0, P, P)
        rr = [halving(fams, *(lambda p: (p[: P // 2], p[P // 2:]))(idx[rng.permutation(P)])) for _ in range(args.H)]
        for v in VIEWS:
            for a, c in CONTRASTS:
                if a in fams and c in fams:
                    dc, da, fe = dvals(rr, v, a, c)
                    boot[f"{v}|{a} - {c}"].append((dc, da))
    cis = {}
    for key, vals in boot.items():
        v, rest = key.split("|", 1)
        a, c = rest.split(" - ")
        dc, da, fe = dvals(runs, v, a, c)
        arr = np.array(vals)
        arr = arr[~np.isnan(arr[:, 0])]
        if len(arr) < 0.9 * args.B:
            cis[key] = dict(cov=float(dc), acc=float(da), feasible=fe, cov_ci=[np.nan, np.nan], acc_ci=[np.nan, np.nan], note="infeasible in >10% of resamples")
            continue
        cis[key] = dict(cov=float(dc), acc=float(da), feasible=fe, cov_ci=[float(np.quantile(arr[:, 0], q)) for q in (0.025, 0.975)],
                        acc_ci=[float(np.quantile(arr[:, 1], q)) for q in (0.025, 0.975)],
                        cov_se=float(np.std(arr[:, 0], ddof=1)), acc_se=float(np.std(arr[:, 1], ddof=1)))   # bootstrap SE, same draws
    # frontier curves (primary): held-out coverage per family per threshold; CI for best composition - best knob
    curves = {name: {f"{t:.2f}": point.get(f"t{t:.2f}|{name}") for t in TGRID} for name in fams}
    rngc = np.random.default_rng(9)
    comp_names = [x for x in ("MOSAIC {L,B}", "{X,B,L}", "hybrid {L,B,T0.2}", "time grid {B,Tf,Tr,L}") if x in fams]
    cb = defaultdict(list)
    for b in range(args.B_curve):
        idx = rngc.integers(0, P, P)
        perm = idx[rngc.permutation(P)]
        sel, ev = perm[: P // 2], perm[P // 2:]
        for t in TGRID:
            jk = choose(fams["best knob"], sel, t)
            if jk is None:
                continue
            base_c = fams["best knob"][0][ev, jk].mean()
            best = -np.inf
            for nm in comp_names:
                j = choose(fams[nm], sel, t)
                if j is not None:
                    best = max(best, fams[nm][0][ev, j].mean())
            if np.isfinite(best):
                cb[f"{t:.2f}"].append(best - base_c)
    curve_ci = {t: dict(est=float(np.mean(v)), ci=[float(np.quantile(v, 0.025)), float(np.quantile(v, 0.975))], se=float(np.std(v, ddof=1)) if len(v) > 1 else None, n=len(v)) for t, v in cb.items()}
    verdict = {v: q1(cis, v) for v in VIEWS}
    res["per_k"][str(k)] = dict(point=point, contrasts=cis, frontier_curves=curves, best_comp_minus_best_knob_by_t=curve_ci, q1=verdict)
    mdl += [f"## k = {k}: Q1 under the rule — (u) {verdict['u']}, (a) {verdict['a']}, (b) {verdict['b']}", "",
            "| family | (u) cov / acc | (a) cov / acc | (b) cov / acc | typical choice (u) |", "|---|---|---|---|---|"]
    for name in fams:
        cells = []
        for v in VIEWS:
            p_ = point.get(f"{v}|{name}")
            cells.append(f"{p_['cov']:.3f} / {100 * p_['acc']:.1f}%" + ("" if p_["feasible"] > 0.95 else f" (feas {p_['feasible']:.0%})") if p_ else "infeasible")
        ch = point.get(f"u|{name}", {}).get("choice", "")
        mdl.append(f"| {name} | " + " | ".join(cells) + f" | {ch} |")
    mdl += ["", "| contrast | view | Δcov [95% CI] | Δacc pts [95% CI] |", "|---|---|---|---|"]
    for key, v in cis.items():
        vw, rest = key.split("|", 1)
        if np.isnan(v["cov_ci"][0]):
            mdl.append(f"| {rest} | {vw} | {v['cov']:+.3f} (n/a: {v.get('note', '')}) | |")
        else:
            mdl.append(f"| {rest} | {vw} | {v['cov']:+.3f} [{v['cov_ci'][0]:+.3f}, {v['cov_ci'][1]:+.3f}] | "
                       f"{100 * v['acc']:+.1f} [{100 * v['acc_ci'][0]:+.1f}, {100 * v['acc_ci'][1]:+.1f}] |")
    mdl += ["", "Primary (frontier): best composition minus best knob at grid accuracy >= t (held-out, CI over "
            f"{args.B_curve} resamples): " + "; ".join(f"t={t}: {v['est']:+.2f} [{v['ci'][0]:+.2f}, {v['ci'][1]:+.2f}]" for t, v in curve_ci.items()), ""]
    print(f"[rule] k={k} Q1 {verdict}", flush=True)
out = args.out or os.path.join(RESULTS, "e2", f"{args.bench}__{L}")
os.makedirs(out, exist_ok=True)
prov.stamp(res, __file__)
json.dump(res, open(os.path.join(out, "pareto_rule.json"), "w"), indent=1, default=float)
open(os.path.join(out, "pareto_rule.md"), "w").write("\n".join(mdl) + "\n")
print("\n".join(mdl[:40]))
