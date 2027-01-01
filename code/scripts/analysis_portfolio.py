"""Accuracy-targeted grid PORTFOLIO over a menu of operating points (candidate final method; PLAN_v3 §7). CPU. Workstream A.

python scripts/analysis_portfolio.py --L geneval_nokl [--ks 4,8,16] [--B 1000] [--H 3]

Menu (default method menu, all equal-cost E2 members that exist): corridor points = LoRA strengths alpha in {0.25,0.5,0.75,1,1.25},
base, base->LoRA switch tau in {.2,.4,.6}, LoRA->base switch tau in {.2,.4,.6}; PLUS the single-model diversity settings
(interval guidance, particle guidance, CADS, SDE noise, CFG scales) and any --extra members (deduplicated). Velocity mixing (2x cost) is
not on the menu. Prop. 2(iii): adding menu points never lowers the optimum. A share vector b (sum k) gives a grid with b_m images from
member m; coverage@k (expected distinct correct modes, modes v1 pooled over all members) is computed exactly per prompt, grid
accuracy = sum_m b_m acc_m / k.
Optimizer (fitted on the SELECTION half only): for each Lagrange weight lam in a fixed grid, greedy marginal gains on
  mean_sel coverage(b) + lam * mean_sel accuracy(b), adding one image at a time (k steps); at k=4 the exact optimum over all share
vectors is also computed and the greedy gap reported. The resulting share vectors form the PORTFOLIO family's operating points,
which then go through the SHARED SELECTION RULE (DECISIONS.md): at accuracy threshold t choose the point with max selection-half
coverage s.t. selection-half accuracy >= t; evaluate on the evaluation half. Views (a) LoRA - 2 pts, (b) MOSAIC's accuracy, (u), plus
the frontier grid t = 0.60..0.96. Compared with: best single-model knob (union of knob strengths incl. L) and MOSAIC {L,B}, each under
the same rule. CIs: paired prompt bootstrap B x H halvings, the optimizer re-fitted inside every resample.
Menu ablation: full, no base, no time switch, no alpha != 1, {L, B} only, {L, B, switches}, {alphas, B}.
Per-prompt variant: CLIP-text ridge router (cross-fitted 5 folds) predicts each prompt's coverage and accuracy for every portfolio
point and picks argmax cov + lam* acc with lam* = the weight of the globally selected point (views a, b).
Writes results/e2/<bench>__<L>/portfolio.{json,md}.
"""
import argparse
import json
import os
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
ap.add_argument("--L", default=None)
ap.add_argument("--n", type=int, default=16)
ap.add_argument("--ks", default="4,8,16")
ap.add_argument("--B", type=int, default=1000)
ap.add_argument("--H", type=int, default=3)
ap.add_argument("--n_rep", type=int, default=50)
ap.add_argument("--extra", default="", help="extra menu members, ';'-separated (e.g. 'geneval_nokl|cads=0.1')")
ap.add_argument("--skip_ablation", action="store_true")
ap.add_argument("--out", default=None)
ap.add_argument("--family", default="sd35m", help="sd35m | flux | ...")
ap.add_argument("--score", default="geneval", help="score file scores_<score>.jsonl: geneval | vqa_soft_tifa | ocr")
ap.add_argument("--modes", default="auto", help="auto (geneval -> modes_v1_nobg, vqa_soft_tifa -> vlm_attr) | modes_v1_nobg | vlm_attr | dino_only")
ap.add_argument("--tau", type=float, default=0.34, help="DINOv2 cluster threshold for dino_only (frozen GenEval calibration)")
ap.add_argument("--menu", default=None, help="';'-separated menu override (else L, base, alpha/switch members named after L)")
ap.add_argument("--pair", default=None, help="E2b pair name: family, bench, base, L and the menu (corridor + knobs) come from "
                                             "mosaic.backbones.menus (WS-B, single source of truth); --score defaults by bench")
ap.add_argument("--base", default="base")
args = ap.parse_args()
if args.pair:
    from mosaic.backbones.menus import MENUS as _PM   # noqa: E402
    _m = _PM[args.pair]
    args.family, args.bench, args.L, args.base = _m["family"], _m["bench"], _m["L"], _m["base"]
    args.menu = ";".join(_m["corridor"] + _m["knobs"])
    if args.score == "geneval" and not args.bench.startswith("geneval"):
        args.score = "vqa_soft_tifa"
if not args.L:
    ap.error("--L or --pair is required")
FAMILY, SCORE = args.family, args.score
MODES = args.modes if args.modes != "auto" else {"geneval": "modes_v1_nobg", "vqa_soft_tifa": "vlm_attr"}.get(SCORE, "dino_only")
L, Bm, n = args.L, args.base, args.n
ALPHAS = [f"{L}|a={a}" for a in (0.25, 0.5, 0.75, 1.25)]
FWD = [f"tsw:{L}|tau={t}" for t in (0.2, 0.4, 0.6)]
REV = [f"tsw:{L}|tau={t},rev=1" for t in (0.2, 0.4, 0.6)]
KNOBS_EXTRA = [f"{L}|{x}" for x in ("pg=0.02", "pg=0.05", "cads=0.1", "ig=0.2-0.8", "cfg=3", "cfg=7", "eta=0.8")]
meta = {p["id"]: p for p in load_prompts(args.bench)}
cand = [L, Bm] + ALPHAS + FWD + REV + KNOBS_EXTRA + [m for m in args.extra.split(";") if m]
if args.menu:
    cand = [L, Bm] + [m for m in args.menu.split(";") if m and m not in (L, Bm)] + [m for m in args.extra.split(";") if m]   # extras (e.g. prompt rewrites) also with a pair menu
cand = list(dict.fromkeys(cand))   # dedupe (an --extra equal to a default member was loaded twice)
sc = {m: load_scores(FAMILY, m, args.bench, SCORE) for m in cand}
allm = [m for m in cand if sc[m]]
flagged = prov.guard([run_dir(FAMILY, member_tag(m), args.bench) for m in allm], strict=True, need_sha=False)
ATTR, EMB = {}, {}
if MODES == "vlm_attr":
    from mosaic.backbones import vlm_attrs as va  # noqa: E402
    from mosaic.io import read_jsonl  # noqa: E402
    for m in allm:
        pth = os.path.join(run_dir(FAMILY, member_tag(m), args.bench), "scores_vlmattr.jsonl")
        ATTR[m] = {(r["id"], r["j"]): r for r in read_jsonl(pth)} if os.path.exists(pth) else {}
if MODES == "dino_only":
    from mosaic.embed import load_emb  # noqa: E402
    EMB = {m: load_emb(FAMILY, m, args.bench, "dinov2") for m in allm}


def _complete(pid, m):
    ok = all((pid, j) in sc[m] for j in range(n))
    if MODES == "vlm_attr":
        ok = ok and all((pid, j) in ATTR[m] for j in range(n) if sc[m][(pid, j)].get("correct"))
    if MODES == "dino_only":
        ok = ok and EMB[m] is not None and all((pid, j) in EMB[m] for j in range(n))
    return ok


ids = sorted(pid for pid in meta if all(_complete(pid, m) for m in allm))
P = len(ids)
K = [int(k) for k in args.ks.split(",")]
cor = {m: np.array([[bool(sc[m][(pid, j)]["correct"]) for j in range(n)] for pid in ids]) for m in allm}
acc1 = {m: cor[m].mean(1) for m in allm}
cnts = {m: [] for m in allm}


def _key(pid, m, j):
    r = sc[m][(pid, j)]
    if MODES == "modes_v1_nobg":
        return md.geneval_mode_key(meta[pid], r)
    if not r.get("correct"):
        return None
    if MODES == "vlm_attr":
        return va.mode_key(ATTR[m][(pid, j)], va.ATTRS_MAIN)
    return "c"   # dino_only: one discrete key, refined by DINOv2 clusters at tau


for pid in ids:
    keys = {m: [_key(pid, m, j) for j in range(n)] for m in allm}
    E = {m: np.stack([EMB[m][(pid, j)] for j in range(n)]) for m in allm} if MODES == "dino_only" else None
    lab = md.mode_labels(keys, E, args.tau if MODES == "dino_only" else None)
    Mx = int(max(l.max(initial=-1) for l in lab.values()) + 1)
    for m in allm:
        l = lab[m]
        cnts[m].append(np.bincount(l[l >= 0], minlength=Mx)[:Mx] if Mx else np.zeros(0, int))
CORRIDOR = [m for m in [L, Bm] + ALPHAS + FWD + REV if m in allm]
DIVERSITY = [m for m in KNOBS_EXTRA + [x for x in args.extra.split(";") if x] if m in allm and not m.startswith("vmix:")]
DEFAULT_MENU = list(dict.fromkeys(CORRIDOR + DIVERSITY))   # the method's menu (equal cost: one model call per image)
if args.menu:
    DEFAULT_MENU = [m for m in allm if not m.startswith("vmix:")]
MM = max(len(c) for c in cnts[L]) or 1
print(f"[portfolio] {len(allm)} members, P={P}, max modes/prompt {MM}", flush=True)
FT = {}


def Ftab(m, k):
    """(k+1, P, MM) fail_all tables, padded with 1."""
    if (m, k) not in FT:
        T = np.ones((k + 1, P, MM))
        for p, c in enumerate(cnts[m]):
            if len(c):
                for b in range(k + 1):
                    T[b, p, :len(c)] = pk.fail_all(n, c, b)
        FT[(m, k)] = T
    return FT[(m, k)]


def cov_pp(menu, b, k):
    prod = np.ones((P, MM))
    for m, bi in zip(menu, b):
        if bi:
            prod = prod * Ftab(m, k)[bi]
    return (1 - prod).sum(1)


def acc_pp(menu, b, k):
    return sum(bi * acc1[m] for m, bi in zip(menu, b)) / k


def greedy(menu, k, w, lam):
    """Greedy marginal gains on w-weighted (selection half) mean of cov + lam*acc."""
    b = [0] * len(menu)
    prod = np.ones((P, MM))
    for _ in range(k):
        best, bi_ = -np.inf, None
        for i, m in enumerate(menu):
            T = Ftab(m, k)
            newp = prod / np.where(T[b[i]] == 0, 1, T[b[i]]) * T[b[i] + 1] if b[i] else prod * T[1]
            if b[i] and (T[b[i]] == 0).any():   # exact recompute when a factor is 0
                newp = np.ones((P, MM))
                for j, mj in enumerate(menu):
                    bj = b[j] + (1 if j == i else 0)
                    if bj:
                        newp = newp * Ftab(mj, k)[bj]
            val = w @ (1 - newp).sum(1) + lam * (w @ acc1[m]) / k
            if val > best:
                best, bi_, bp = val, i, newp
        b[bi_] += 1
        prod = bp
    return tuple(b)


LAMS = np.array([0, 0.25, 0.5, 1, 2, 4, 8, 16, 32, 64, 128, 1e6])


def portfolio_points(menu, k, sel):
    w = np.bincount(sel, minlength=P).astype(float) / len(sel)
    pts = {}
    for lam in LAMS:
        b = greedy(menu, k, w, lam * k)
        pts.setdefault(b, lam)
    # candidates that contain the baselines by construction: every {L, B} split (MOSAIC) and every single-member grid
    # (lam = None: not produced by the Lagrangian path; the per-prompt router uses lam* = 0 for them)
    iL = menu.index(L) if L in menu else None
    iB = menu.index(Bm) if Bm in menu else None
    for a_ in range(k + 1):
        if iL is not None and iB is not None:
            b = [0] * len(menu); b[iL] += a_; b[iB] += k - a_
            pts.setdefault(tuple(b), None)
    for i in range(len(menu)):
        b = [0] * len(menu); b[i] = k
        pts.setdefault(tuple(b), None)
    return pts   # share vector -> first lam that produced it (None for added baseline candidates)


def single_points(members, k):
    return {m: (cov_pp([m], (k,), k), acc1[m]) for m in members}


def rule_choose(points, sel, t):
    """points: list of (cov_pp, acc_pp, label). argmax sel-mean cov s.t. sel-mean acc >= t."""
    best, j = -np.inf, None
    for i, (c, a, _) in enumerate(points):
        if a[sel].mean() >= t - 1e-12 and c[sel].mean() > best:
            best, j = c[sel].mean(), i
    return j


TGRID = np.round(np.arange(0.60, 0.97, 0.02), 2)


def evaluate(menu, k, sel, ev, knobs_pts, mosaic_pts, with_curve=True):
    pts = portfolio_points(menu, k, sel)
    port = [(cov_pp(menu, b, k), acc_pp(menu, b, k), b) for b in pts]
    tL = acc1[L][sel].mean() - 0.02
    jm = rule_choose(mosaic_pts, sel, 0.0)
    tM = mosaic_pts[jm][1][sel].mean()
    ts = {"u": 0.0, "a": tL, "b": tM}
    if with_curve:
        ts.update({f"t{t:.2f}": t for t in TGRID})
    out = {}
    for v, t in ts.items():
        for name, fam in (("portfolio", port), ("best knob", knobs_pts), ("MOSAIC {L,B}", mosaic_pts)):
            j = rule_choose(fam, sel, t)
            out[(v, name)] = None if j is None else (float(fam[j][0][ev].mean()), float(fam[j][1][ev].mean()), str(fam[j][2]))
    out["_pts"] = pts
    return out


def contrasts(r, v):
    o = {}
    for a, b in (("portfolio", "best knob"), ("portfolio", "MOSAIC {L,B}")):
        if r.get((v, a)) and r.get((v, b)):
            o[f"{a} - {b}"] = (r[(v, a)][0] - r[(v, b)][0], r[(v, a)][1] - r[(v, b)][1])
    return o


res = dict(family=FAMILY, bench=args.bench, score=SCORE, modes=MODES, L=L, n=n, P=P, K=K, menu_all=allm, lams=LAMS.tolist(), per_k={}, superseded_inputs=flagged)
mdl = [f"# Accuracy-targeted grid portfolio: {args.bench}, L = {L} (P = {P}, n = {n}; generated by code/scripts/analysis_portfolio.py)", "",
       "Portfolio = greedy Lagrangian share vectors over the menu, fitted on the selection half, then chosen by the shared rule "
       f"(argmax coverage s.t. grid accuracy >= t). 95% CIs: paired prompt bootstrap B = {args.B} x {args.H} halvings, optimizer re-fitted "
       "in every resample. Views: (a) acc >= LoRA - 2 pts, (b) acc >= MOSAIC's, (u) unconstrained.", ""]
knob_members = list(dict.fromkeys([L] + [m for m in ALPHAS + FWD + REV + DIVERSITY if m in allm]))
MENUS = {"full": DEFAULT_MENU}
if not args.skip_ablation:
    MENUS.update({"corridor only (no diversity settings)": CORRIDOR,
                  "diversity settings only (+ L)": list(dict.fromkeys([L] + DIVERSITY)),
                  "no base": [m for m in MENUS["full"] if m != Bm],
                  "no time switch": [m for m in MENUS["full"] if not m.startswith("tsw:")],
                  "no alpha != 1": [m for m in MENUS["full"] if m not in ALPHAS],
                  "{L,B} (MOSAIC menu)": [L, Bm],
                  "{L,B,switches}": [m for m in [L, Bm] + FWD + REV if m in allm],
                  "{alphas,L,B}": [m for m in [L, Bm] + ALPHAS if m in allm]})
for k in K:
    sp = single_points(knob_members, k)
    knobs_pts = [(c, a, m) for m, (c, a) in sp.items()]
    mosaic_pts = [(cov_pp([L, Bm], (a_, k - a_), k), acc_pp([L, Bm], (a_, k - a_), k), (a_, k - a_)) for a_ in range(k + 1)]
    menu = MENUS["full"]
    # exactness check at k = 4: exact optimum over all share vectors vs greedy, full sample, several lam
    exact_gap = None
    if k == 4:
        w = np.ones(P) / P
        allb = list(pk.compositions(k, len(menu)))
        vals = {b: (w @ cov_pp(menu, b, k), w @ acc_pp(menu, b, k)) for b in allb}
        gaps = []
        for lam in LAMS[:-1]:
            ex = max(vals.values(), key=lambda x: x[0] + lam * k * x[1])
            g = greedy(menu, k, w, lam * k)
            gv = vals[g]
            gaps.append(float((ex[0] + lam * k * ex[1]) - (gv[0] + lam * k * gv[1])))
        exact_gap = dict(max_gap_objective=max(gaps), n_share_vectors=len(allb))
    r0 = np.random.default_rng(1)
    runs = []
    for _ in range(args.n_rep):
        perm = r0.permutation(P)
        runs.append(evaluate(menu, k, perm[: P // 2], perm[P // 2:], knobs_pts, mosaic_pts))
    point = {}
    for key in runs[0]:
        if key == "_pts":
            continue
        vals = [r[key] for r in runs if r[key]]
        if vals:
            point[f"{key[0]}|{key[1]}"] = dict(cov=float(np.mean([x[0] for x in vals])), acc=float(np.mean([x[1] for x in vals])),
                                               feasible=len(vals) / len(runs), choice=max(sorted(set(x[2] for x in vals)), key=[x[2] for x in vals].count))
    rng = np.random.default_rng(0)
    boot = defaultdict(list)
    for b in range(args.B):
        idx = rng.integers(0, P, P)
        for _ in range(args.H):
            perm = idx[rng.permutation(P)]
            rr = evaluate(menu, k, perm[: P // 2], perm[P // 2:], knobs_pts, mosaic_pts, with_curve=(b < 200))
            for v in ["u", "a", "b"] + ([f"t{t:.2f}" for t in TGRID] if b < 200 else []):
                for key, val in contrasts(rr, v).items():
                    boot[f"{v}|{key}"].append(val)
    cis = {}
    for key, vals in boot.items():
        arr = np.array(vals)
        v, c = key.split("|", 1)
        est = [contrasts(r, v).get(c) for r in runs]
        est = [e for e in est if e]
        cis[key] = dict(cov=float(np.mean([e[0] for e in est])) if est else np.nan, acc=float(np.mean([e[1] for e in est])) if est else np.nan,
                        cov_ci=[float(np.quantile(arr[:, 0], q)) for q in (0.025, 0.975)], acc_ci=[float(np.quantile(arr[:, 1], q)) for q in (0.025, 0.975)],
                        cov_se=float(np.std(arr[:, 0], ddof=1)), acc_se=float(np.std(arr[:, 1], ddof=1)), n=len(arr))   # bootstrap SE, same draws
    # menu ablation (point estimates on the frontier grid + views; 50 halvings)
    abl = {}
    for mname, mm in MENUS.items():
        if mname == "full":
            continue
        rr0 = np.random.default_rng(1)
        rs = []
        for _ in range(args.n_rep):
            perm = rr0.permutation(P)
            rs.append(evaluate(mm, k, perm[: P // 2], perm[P // 2:], knobs_pts, mosaic_pts))
        abl[mname] = {v: (float(np.mean([r[(v, "portfolio")][0] for r in rs if r[(v, "portfolio")]])) if any(r[(v, "portfolio")] for r in rs) else None)
                      for v in ["u", "a", "b"] + [f"t{t:.2f}" for t in TGRID]}
        abl[mname + "|acc"] = {v: (float(np.mean([r[(v, "portfolio")][1] for r in rs if r[(v, "portfolio")]])) if any(r[(v, "portfolio")] for r in rs) else None)
                               for v in ["u", "a", "b"]}
    # share usage (how often each menu member gets images in the selected point, view u / a / b)
    usage = {}
    for v in ("u", "a", "b"):
        cnt = defaultdict(float)
        for r in runs:
            if r[(v, "portfolio")]:
                bb = eval(r[(v, "portfolio")][2])
                for m, bi in zip(menu, bb):
                    cnt[m] += bi / k / len(runs)
        usage[v] = dict(cnt)
    endpoints = {m: dict(cov=float(cov_pp([m], (k,), k).mean()), acc=float(acc1[m].mean())) for m in (L, Bm) if m in allm}   # full-sample, descriptive
    res["per_k"][str(k)] = dict(point=point, contrasts=cis, exact_gap=exact_gap, ablation=abl, share_usage=usage, menu=menu, endpoints=endpoints)
    mdl += [f"## k = {k}" + (f" (greedy vs exact over {exact_gap['n_share_vectors']} share vectors: max objective gap {exact_gap['max_gap_objective']:.4f})" if exact_gap else ""), "",
            "| view | portfolio cov / acc | best knob cov / acc | MOSAIC cov / acc | portfolio − best knob: Δcov [CI], Δacc pts | portfolio − MOSAIC: Δcov [CI], Δacc pts |",
            "|---|---|---|---|---|---|"]
    for v in ["u", "a", "b"] + [f"t{t:.2f}" for t in TGRID[::2]]:
        cells = []
        for name in ("portfolio", "best knob", "MOSAIC {L,B}"):
            p_ = point.get(f"{v}|{name}")
            cells.append(f"{p_['cov']:.2f} / {100 * p_['acc']:.1f}%" if p_ else "infeasible")
        for c in ("portfolio - best knob", "portfolio - MOSAIC {L,B}"):
            x = cis.get(f"{v}|{c}")
            cells.append(f"{x['cov']:+.2f} [{x['cov_ci'][0]:+.2f}, {x['cov_ci'][1]:+.2f}], {100 * x['acc']:+.1f}" if x else "n/a")
        mdl.append(f"| {v} | " + " | ".join(cells) + " |")
    mdl += ["", "Menu ablation (held-out portfolio coverage; views u / a / b and at accuracy >= 0.80 / 0.90):", "",
            "| menu | u | a | b | t0.80 | t0.90 |", "|---|---|---|---|---|---|"]
    fullrow = {v: point.get(f"{v}|portfolio", {}).get("cov") for v in ["u", "a", "b", "t0.80", "t0.90"]}
    mdl.append("| full | " + " | ".join(f"{fullrow[v]:.2f}" if fullrow[v] is not None else "-" for v in fullrow) + " |")
    for mname, a_ in ((m_, x_) for m_, x_ in abl.items() if not m_.endswith("|acc")):
        mdl.append(f"| {mname} | " + " | ".join(f"{a_[v]:.2f}" if a_.get(v) is not None else "-" for v in ["u", "a", "b", "t0.80", "t0.90"]) + " |")
    mdl += ["", "Share of grid slots per menu member in the selected portfolio (mean over halvings): " +
            "; ".join(f"view {v}: " + ", ".join(f"{m.replace(L, 'L')} {s_:.2f}" for m, s_ in sorted(u.items(), key=lambda x: -x[1]) if s_ > 0.01) for v, u in usage.items()), ""]
    print(f"[portfolio] k={k} done; (a) {cis.get('a|portfolio - best knob', {}).get('cov')}", flush=True)
out = args.out or (os.path.join(RESULTS, "e2b", args.pair) if args.pair else os.path.join(RESULTS, "e2", f"{args.bench}__{L}"))
prov.stamp(res, __file__)
json.dump(res, open(os.path.join(out, "portfolio.json"), "w"), indent=1, default=float)
open(os.path.join(out, "portfolio.md"), "w").write("\n".join(mdl) + "\n")
print("\n".join(mdl))
