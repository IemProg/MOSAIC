"""FINAL MOSAIC menu (lead decision 2026-10-28): the 19 settings + prompt variants (pv) + preview-selection settings. CPU, mosaic env.

python scripts/analysis_final.py --L geneval_nokl [--judge geneval|softtifa]      (GenEval; pv1-<L>; selection from sel_tables.json)
python scripts/analysis_final.py --L geneval_kl   [--judge ...]                    (KL: pv only until WS-H's KL selection pools exist)
python scripts/analysis_final.py --pair sd35-pick-kl                               (preference: no pv / selection members yet)
-> results/<e2|e2b>/<pair>/final[_softtifa].{json,md}

--judge softtifa: image correctness by the held-out Soft-TIFA judge (Qwen3-VL) for every member, choices re-made under it
(the same patch as mosaic.metrics.verifier_e2); modes stay protocol v1.
Families (choices on a selection half by the shared rule, evaluated on the other half; 50 halvings; 95% paired prompt bootstrap
B x H halvings, every choice re-made):
  MOSAIC (final)          portfolio over 19 settings + pv + selection settings (sel_tables.json; NFE 112 or 176 per selected tile)
  MOSAIC (1x NFE)         portfolio over 19 settings + pv (compute-matched: every image one sampler call)
  MOSAIC (19 settings)    the previous menu (reference)
  best single setting     best one-setting grid over the final menu (pv and selection included)
  best single setting 1x  best one-setting grid over the 1x settings (pv included)
  prompt variants alone, naive mixing {L,B}, tuned
Views: u (no constraint), a (grid accuracy >= tuned - 2 pts on the selection half). NFE = mean network evaluations per image / 80.
Selection blocks look only at their own tiles, so their coverage factorises with the iid settings (see analysis_sel_tables.py).
"""
import argparse
import json
import os
import sys

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--L", default=None)
ap.add_argument("--pair", default=None)
ap.add_argument("--judge", default="geneval", choices=["geneval", "softtifa"])
ap.add_argument("--ks", default="4,8,16")
ap.add_argument("--B", type=int, default=200)
ap.add_argument("--H", type=int, default=2)
ap.add_argument("--no_sel", action="store_true")
ap.add_argument("--extra", default="", help="additional 1x menu members (';'-separated), e.g. pv1+alpha members, pv3")
ap.add_argument("--fit_modes", default="auto", help="mode definition the shares are FITTED on (head --modes): auto | dino_only | ...")
ap.add_argument("--fit_tau", type=float, default=0.34, help="DINOv2 threshold when --fit_modes dino_only")
ap.add_argument("--pv", default="", help="prompt-rewrite member to add to the 1x menu (default: pv1-<L> for GenEval when sampled)")
ap.add_argument("--sel_cov_factor", type=float, default=1.0, help="sensitivity: multiply every selection mode-inclusion probability "
                "(WS-H online check: online/simulated coverage 0.96 at k=4, 0.975 at k=8, GenEval)")
ap.add_argument("--sel_acc_offset", type=float, default=0.0, help="sensitivity: add to the selection tiles' accuracy (online check: -0.021 k=4)")
ap.add_argument("--restrict_base_k", type=int, default=0, help="evaluate only on prompts where the base has >= this many correct images "
                "(results/sd35m/base/geneval150_e2, j < 64 if complete else j < 32; the variety-debt prompt set)")
ap.add_argument("--curve", action="store_true", help="also the held-out frontier over accuracy targets 0.60..0.96 (points only; Pareto figure)")
ap.add_argument("--tag", default="", help="output suffix (e.g. _curve) so a figure run never overwrites the headline file")
a_ = ap.parse_args()
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
from mosaic import analyze  # noqa: E402
from mosaic.paths import RESULTS, run_dir  # noqa: E402
from mosaic.tags import member_tag  # noqa: E402

if a_.judge == "softtifa":
    from mosaic.metrics.verifier_analysis import load_v  # noqa: E402
    _orig = analyze.load_scores

    def _patched(family, member, bench, score, tag=""):
        d = _orig(family, member, bench, score, tag)
        if score != "geneval" or not d:
            return d
        v = load_v(family, member, bench, "softtifa_qwen3vl")
        if not v:
            return {}
        return {k: dict(r, correct=bool(v[k]["correct"])) for k, r in d.items() if k in v}
    analyze.load_scores = _patched
pv_name = None
if a_.L:
    cand_pv = f"pv1-{a_.L}"
    if os.path.exists(os.path.join(run_dir("sd35m", member_tag(cand_pv), "geneval200"), "scores_geneval.jsonl")):
        pv_name = cand_pv
if a_.pv:   # explicit prompt-rewrite member (e.g. pv2-pickscore_kl for --pair sd35-pick-kl)
    pv_name = a_.pv
src = open(os.path.join(HERE, "analysis_portfolio.py")).read()
head = src.split("res = dict(family=FAMILY, bench=args.bench")[0]
argv0 = list(sys.argv)
sys.argv = [sys.argv[0], "--ks", a_.ks, "--skip_ablation"] + (["--pair", a_.pair] if a_.pair else ["--L", a_.L]) + (["--extra", ";".join(x for x in [pv_name] + a_.extra.split(";") if x)] if (pv_name or a_.extra) else []) + ["--modes", a_.fit_modes, "--tau", str(a_.fit_tau)]
g = {"__file__": os.path.join(HERE, "analysis_portfolio.py"), "__name__": "portfolio_lib"}
exec(compile(head, "analysis_portfolio.py(head)", "exec"), g)
sys.argv = argv0
P, L, Bm, ids, meta, sc, acc1, allm, n = (g[x] for x in ("P", "L", "Bm", "ids", "meta", "sc", "acc1", "allm", "n"))
rule_choose, prov, pk, md = g["rule_choose"], g["prov"], g["pk"], g["md"]
FAMILY, BENCH, MODES = g["FAMILY"], g["args"].bench, g["MODES"]
PV = pv_name if pv_name in allm else None
EXTRA = [m for m in a_.extra.split(";") if m and m in allm and m != PV]   # extra 1x members (pv1+alpha, pv3): in the 1x menu, NOT in the 19 settings
MENU19 = [m for m in g["DEFAULT_MENU"] if m != PV and m not in EXTRA]
MENU1 = MENU19 + ([PV] if PV else []) + EXTRA
od = os.path.join(RESULTS, "e2b", a_.pair) if a_.pair else os.path.join(RESULTS, "e2", f"{BENCH}__{L}")

# ---------------------------------------------------------------- selection members
SEL, SELT = [], {}
selp = os.path.join(od, "sel_tables.json")
if not a_.no_sel and os.path.exists(selp) and MODES == "modes_v1_nobg":
    ST = json.load(open(selp))
    flag = prov.is_superseded(selp)
    if flag:
        raise SystemExit(f"superseded {selp}")
    v = a_.judge
    for s, d in ST["members"].items():
        if all(pid in d["prompts"] for pid in ids):
            SEL.append(s)
            SELT[s] = dict(nfe=d["nfe_per_tile"], bmax=np.array([d["prompts"][pid]["bmax"] for pid in ids]),
                           q=[{int(b): {kk: min(1.0, a_.sel_cov_factor * qq) for kk, qq in x[v]["q"].items()} for b, x in d["prompts"][pid]["b"].items()}
                              for pid in ids],
                           acc=[{int(b): max(0.0, x[v]["acc"] + a_.sel_acc_offset) for b, x in d["prompts"][pid]["b"].items()} for pid in ids])
MENUF = MENU1 + SEL
NFE = {m: 80 for m in MENU1}
NFE.update({s: SELT[s]["nfe"] for s in SEL})

# ---------------------------------------------------------------- rebuild the pooled label space (protocol v1 keys) incl. selection keys
if SEL:
    _key = g["_key"]
    cnts = {m: [] for m in allm}
    lut_by_p = []
    for pid in ids:
        lut = {}
        labs = {}
        for m in allm:
            ks = [_key(pid, m, j) for j in range(n)]
            labs[m] = np.array([-1 if kk is None else lut.setdefault(kk, len(lut)) for kk in ks])
        pi = ids.index(pid)
        for s in SEL:
            for b, q in SELT[s]["q"][pi].items():
                for kk in q:
                    lut.setdefault(kk, len(lut))
        Mx = len(lut)
        for m in allm:
            l_ = labs[m]
            cnts[m].append(np.bincount(l_[l_ >= 0], minlength=Mx)[:Mx] if Mx else np.zeros(0, int))
        lut_by_p.append(lut)
    MM = max(len(lt) for lt in lut_by_p) or 1
    g["cnts"], g["MM"] = cnts, MM
    g["FT"].clear()
    accsel = {}
    for s in SEL:
        T = {}
        bmax_glob = int(SELT[s]["bmax"].min())
        for k in [int(x) for x in a_.ks.split(",")]:
            A = np.ones((k + 1, P, MM))
            for pi in range(P):
                lut = lut_by_p[pi]
                for b in range(1, k + 1):
                    bb = min(b, bmax_glob)
                    for kk, qv in SELT[s]["q"][pi].get(bb, {}).items():
                        A[b, pi, lut[kk]] = 1.0 - qv
            g["FT"][(s, k)] = A
        accsel[s] = np.array([[SELT[s]["acc"][pi].get(min(b, bmax_glob), np.nan) if b else 0.0 for b in range(17)] for pi in range(P)])
        SELT[s]["bmax_glob"] = bmax_glob
        acc1[s] = np.nanmean(accsel[s][:, 1:bmax_glob + 1], axis=1)   # marginal accuracy used by the greedy candidate generator
    _acc_pp_orig = g["acc_pp"]

    def acc_pp(menu, b, k):
        return sum((accsel[m][:, bi] * bi if m in accsel else bi * acc1[m]) for m, bi in zip(menu, b) if bi) / k
    g["acc_pp"] = acc_pp
cov_pp, acc_pp, portfolio_points = g["cov_pp"], g["acc_pp"], g["portfolio_points"]


def feasible(menu, b):
    return all(bi <= SELT[m]["bmax_glob"] for m, bi in zip(menu, b) if m in SELT)


def nfe_of(menu, b, k):
    return sum(bi * NFE[m] for m, bi in zip(menu, b)) / k / 80


SUB = np.arange(P)
NB_SEEDS = None
BASE_RESTRICT = None
if a_.restrict_base_k:
    # base pool for the restricted (variety-debt) prompt set: extra SD3.5-M base seeds when they exist (GenEval150 detector: geneval150_e2;
    # diversity_v3_100: Soft-TIFA + VLM attributes, j < 64), else the pair's own base member (n seeds, same judge and mode keys)
    from mosaic.io import read_jsonl as _rj
    _cB, _nB, NB_SEEDS = None, None, None
    if FAMILY == "sd35m" and MODES == "modes_v1_nobg" and a_.judge == "geneval":
        _ext = {(r["id"], r["j"]): r for r in _rj(os.path.join(run_dir("sd35m", "base", "geneval150_e2"), "scores_geneval.jsonl"))}
        for _nb in (64, 32):
            if all((pid, j) in _ext for pid in ids for j in range(_nb)):
                NB_SEEDS = _nb
                break
        if NB_SEEDS:
            _cB = []
            for pid in ids:
                lut = {}
                lab = [lut.setdefault(kk, len(lut)) for kk in (md.geneval_mode_key(meta[pid], _ext[(pid, j)]) for j in range(NB_SEEDS)) if kk is not None]
                _cB.append(np.bincount(lab, minlength=len(lut)) if lab else np.zeros(0, int))
    elif FAMILY == "sd35m" and MODES == "vlm_attr" and BENCH == "diversity_v3_100":
        _bd = run_dir("sd35m", "base", BENCH)
        _ext = {(r["id"], r["j"]): r for r in _rj(os.path.join(_bd, "scores_vqa_soft_tifa.jsonl"))}
        _att = {(r["id"], r["j"]): r for r in _rj(os.path.join(_bd, "scores_vlmattr.jsonl"))}
        for _nb in (64, 32):
            if all((pid, j) in _ext and (pid, j) in _att for pid in ids for j in range(_nb)):
                NB_SEEDS = _nb
                break
        if NB_SEEDS:
            _va = g["va"]
            _cB = []
            for pid in ids:
                lut = {}
                ks_ = [(_va.mode_key(_att[(pid, j)], _va.ATTRS_MAIN) if bool(_ext[(pid, j)]["correct"]) else None) for j in range(NB_SEEDS)]
                lab = [lut.setdefault(kk, len(lut)) for kk in ks_ if kk is not None]
                _cB.append(np.bincount(lab, minlength=len(lut)) if lab else np.zeros(0, int))
    if _cB is None:   # the pair's own base pool
        NB_SEEDS = n
        _cB = [np.asarray(c) for c in g["cnts"][Bm]]
    NBc = np.array([int(np.sum(c)) for c in _cB])
    SUB = np.where(NBc >= a_.restrict_base_k)[0]
    BASE_RESTRICT = dict(counts=_cB, seeds=NB_SEEDS)
    print(f"[final] restricted to {len(SUB)} prompts with base >= {a_.restrict_base_k} correct of {NB_SEEDS}", flush=True)
NS = len(SUB)
print(f"[final] {L} judge={a_.judge}: P={P}, menu19 {len(MENU19)}, pv {PV}, selection {SEL} (bmax {[SELT[s]['bmax_glob'] for s in SEL]})", flush=True)


def fam_points(menu, k, sel):
    pts = [b for b in portfolio_points(menu, k, sel) if feasible(menu, b)]
    return [(cov_pp(menu, b, k), acc_pp(menu, b, k), (tuple(menu), b)) for b in pts]


def singles(menu, k):
    return [(cov_pp([m], (k,), k), acc_pp([m], (k,), k), ((m,), (k,))) for m in menu if feasible([m], (k,))]


FAMS = ["MOSAIC (final)", "MOSAIC (1x NFE)", "MOSAIC (19 settings)", "best single setting", "best single setting (1x)",
        "prompt variants alone", "naive mixing", "uniform shares", "strongest reference", "strongest reference (1x)", "tuned"] + [f"{m} alone" for m in EXTRA]
# PLAN_v4 A4: one comparison rule everywhere. Strongest reference = among {best single setting, naive mixing, uniform shares,
# prompt variants alone} that meet the view's accuracy target on the selection half, the one with the most distinct correct images on the
# SELECTION half (held out like every other choice); "(1x)" uses the best 1x single setting. Uniform shares: each image's setting drawn
# uniformly from the 19-setting menu (expected coverage over 400 multinomial draws; exact average, no fitting).
_UNI = {}


def uniform_pp(k):
    if k not in _UNI:
        M = len(MENU19)
        r_ = np.random.default_rng(7)
        draws = [tuple(np.bincount(r_.integers(0, M, k), minlength=M)) for _ in range(400)]
        comps, cnt = np.unique(np.array(draws), axis=0, return_counts=True)
        w_ = cnt / cnt.sum()
        _UNI[k] = (sum(w * cov_pp(MENU19, tuple(int(x) for x in b), k) for w, b in zip(w_, comps)), np.mean([acc1[m] for m in MENU19], axis=0))
    return _UNI[k]


def run(k, sel, ev):
    fam = {"MOSAIC (final)": fam_points(MENUF, k, sel) if SEL else None, "MOSAIC (1x NFE)": fam_points(MENU1, k, sel),
           "MOSAIC (19 settings)": fam_points(MENU19, k, sel), "best single setting": singles(MENUF, k),
           "best single setting (1x)": singles(MENU1, k),
           "prompt variants alone": singles([PV], k) if PV else None,
           "naive mixing": [(cov_pp([L, Bm], (x, k - x), k), acc_pp([L, Bm], (x, k - x), k), ((L, Bm), (x, k - x))) for x in range(k + 1)],
           "tuned": singles([L], k), "uniform shares": [(*uniform_pp(k), (("uniform",), (k,)))]}
    fam.update({f"{m} alone": singles([m], k) for m in EXTRA})
    tA = acc1[L][sel].mean() - 0.02
    out = {}
    views = [("u", 0.0), ("a", tA)] + ([(f"t{t:.2f}", float(t)) for t in np.round(np.arange(0.60, 0.97, 0.02), 2)] if a_.curve else [])
    for v, t in views:
        for nm, F in fam.items():
            if not F:
                continue
            if nm in ("prompt variants alone", "tuned", "uniform shares") or nm.endswith(" alone"):
                j = 0
                feas = bool(F[0][1][sel].mean() >= t - 1e-12)
            else:
                j = rule_choose(F, sel, t)
                feas = j is not None
            if j is None:
                continue
            c, a, (mm, b) = F[j]
            out[(v, nm)] = (float(c[ev].mean()), float(a[ev].mean()), nfe_of(mm, b, k) if mm != ("uniform",) else 1.0, feas, (mm, b),
                            float(c[sel].mean()))
        for nm, best in (("strongest reference", "best single setting"), ("strongest reference (1x)", "best single setting (1x)")):
            cands = [out[(v, r)] + (r,) for r in (best, "naive mixing", "uniform shares", "prompt variants alone") if (v, r) in out and out[(v, r)][3]]
            if cands:
                x = max(cands, key=lambda z: z[5])
                out[(v, nm)] = x[:5] + (x[5], x[6])
    return out


CONTRASTS = [("MOSAIC (final)", "best single setting"), ("MOSAIC (final)", "prompt variants alone"), ("MOSAIC (final)", "naive mixing"),
             ("MOSAIC (final)", "MOSAIC (19 settings)"), ("MOSAIC (1x NFE)", "best single setting (1x)"), ("MOSAIC (1x NFE)", "prompt variants alone"),
             ("MOSAIC (1x NFE)", "MOSAIC (19 settings)"), ("MOSAIC (19 settings)", "best single setting (1x)"),
             ("MOSAIC (final)", "strongest reference"), ("MOSAIC (1x NFE)", "strongest reference (1x)"), ("MOSAIC (1x NFE)", "naive mixing"),
             ("MOSAIC (1x NFE)", "uniform shares")] + [("MOSAIC (1x NFE)", f"{m} alone") for m in EXTRA]
res = dict(subset=dict(restrict_base_k=a_.restrict_base_k, base_seeds=NB_SEEDS, ids=[ids[i] for i in SUB]) if a_.restrict_base_k else None,
           L=L, family=FAMILY, bench=BENCH, judge=a_.judge, P=P, menu19=MENU19, pv=PV, selection=SEL, nfe=NFE, per_k={})
lines = [f"# FINAL MOSAIC menu: {BENCH}, L = {L}, judge = {a_.judge} (P = {P}; 19 settings + pv {PV} + selection {SEL})", "",
         "Choices on the selection half (shared rule), evaluated on the other half, 50 halvings; 95% CIs: paired prompt bootstrap "
         f"B = {a_.B} x {a_.H} halvings, choices re-made. Cells: distinct correct / grid accuracy / NFE (x one sampler call). "
         "Views: u no constraint; a acc >= tuned - 2 pts. * = fixed setting missing the view's target on the selection half in most halvings.", ""]
for k in [int(x) for x in a_.ks.split(",")]:
    r0 = np.random.default_rng(1)
    runs = []
    for _ in range(50):
        perm = SUB[r0.permutation(NS)]
        runs.append(run(k, perm[: NS // 2], perm[NS // 2:]))
    rng = np.random.default_rng(0)
    boot = {(v, x, y): [] for v in ("u", "a") for x, y in CONTRASTS}
    VB = ["u", "a"] + ([f"t{t:.2f}" for t in np.round(np.arange(0.60, 0.97, 0.02), 2)] if a_.curve else [])
    babs = {(v, nm): [] for v in VB for nm in FAMS}
    for _ in range(a_.B):
        idx = SUB[rng.integers(0, NS, NS)]
        rr = []
        for _ in range(a_.H):
            perm = idx[rng.permutation(NS)]
            rr.append(run(k, perm[: NS // 2], perm[NS // 2:]))
        for v in ("u", "a"):
            for x, y in CONTRASTS:
                d = [r[(v, x)][0] - r[(v, y)][0] for r in rr if (v, x) in r and (v, y) in r]
                if d:
                    boot[(v, x, y)].append(np.mean(d))
        for v in VB:
            for nm in FAMS:
                d = [r[(v, nm)][0] for r in rr if (v, nm) in r and r[(v, nm)][3]]
                if d:
                    babs[(v, nm)].append(np.mean(d))
    rec = {}
    lines += [f"## k = {k}", "", "| view | " + " | ".join(FAMS) + " |", "|---" * (len(FAMS) + 1) + "|"]
    for v in ("u", "a"):
        pts, cells = {}, []
        for nm in FAMS:
            vals = [r[(v, nm)] for r in runs if (v, nm) in r]
            if not vals:
                cells.append("--"); continue
            c, a, nf = (float(np.mean([x[i] for x in vals])) for i in range(3))
            feas = float(np.mean([x[3] for x in vals])) * len(vals) / len(runs)
            ch = [(x[6] + ": " if len(x) > 6 else "") + ", ".join(f"{(mm_.replace(L, 'L') if mm_ != PV else 'pv')} x{bi}" for mm_, bi in zip(*x[4]) if bi)
                  for x in vals]
            pts[nm] = dict(cov=c, acc=a, nfe=nf, feasible=feas, choice=max(sorted(set(ch)), key=ch.count),
                           cov_ci=[float(np.quantile(babs[(v, nm)], q)) for q in (0.025, 0.975)] if babs[(v, nm)] else None,
                           cov_se=float(np.std(babs[(v, nm)], ddof=1)) if len(babs[(v, nm)]) > 1 else None)   # bootstrap SE (same draws as the CI)
            cells.append(f"{c:.2f} / {100 * a:.1f}% / {nf:.2f}x" + ("*" if feas < 0.5 else ""))
        lines.append(f"| {v} | " + " | ".join(cells) + " |")
        cons = {}
        for x, y in CONTRASTS:
            d = [r[(v, x)][0] - r[(v, y)][0] for r in runs if (v, x) in r and (v, y) in r]
            if d and boot[(v, x, y)]:
                cons[f"{x} - {y}"] = dict(cov=float(np.mean(d)), ci=[float(np.quantile(boot[(v, x, y)], q)) for q in (0.025, 0.975)],
                                          se=float(np.std(boot[(v, x, y)], ddof=1)), n_boot=len(boot[(v, x, y)]))
        rec[v] = dict(points=pts, contrasts=cons)
    if a_.curve:
        for v in [x for x in runs[0] if isinstance(x, tuple) and str(x[0]).startswith("t")]:
            pass
        tv = sorted({key[0] for r in runs for key in r if key[0].startswith("t")})
        for v in tv:
            pts = {}
            for nm in FAMS:
                vals = [r[(v, nm)] for r in runs if (v, nm) in r and r[(v, nm)][3]]
                if vals:
                    pts[nm] = dict(cov=float(np.mean([x[0] for x in vals])), acc=float(np.mean([x[1] for x in vals])),
                                   nfe=float(np.mean([x[2] for x in vals])), feasible=len(vals) / len(runs),
                                   cov_ci=[float(np.quantile(babs[(v, nm)], q)) for q in (0.025, 0.975)] if len(babs[(v, nm)]) > 10 else None)
            rec[v] = dict(points=pts)
    lines += ["", "| view | " + " | ".join(f"{x} − {y}" for x, y in CONTRASTS) + " |", "|---" * (len(CONTRASTS) + 1) + "|"]
    for v in ("u", "a"):
        lines.append(f"| {v} | " + " | ".join((lambda z: f"{z['cov']:+.2f} [{z['ci'][0]:+.2f}, {z['ci'][1]:+.2f}]" if z else "--")(
            rec[v]["contrasts"].get(f"{x} - {y}")) for x, y in CONTRASTS) + " |")
    lines += ["", "Chosen (modal) operating points: " + "; ".join(f"{v}/{nm}: {rec[v]['points'][nm]['choice']}" for v in ("u", "a")
                                                               for nm in ("MOSAIC (final)", "MOSAIC (1x NFE)", "best single setting") if nm in rec[v]["points"]), ""]
    if BASE_RESTRICT is not None:   # variety debt at the tuned accuracy on the restricted prompts + share repaid by each family (view a)
        from math import comb as _comb
        from scipy.stats import binom as _binom

        def _D(c, j):
            N_ = int(np.sum(c)); j = min(j, N_)
            return 0.0 if j <= 0 else float(sum(1 - _comb(N_ - ci, j) / _comb(N_, j) for ci in c if ci))
        pT = acc1[L]
        idl = np.array([sum(_binom.pmf(j, k, pT[p]) * _D(BASE_RESTRICT["counts"][p], j) for j in range(k + 1)) for p in SUB])
        tun = cov_pp([L], (k,), k)[SUB]
        dd = idl - tun
        rb = np.random.default_rng(0)
        bs = [dd[rb.integers(0, len(dd), len(dd))].mean() for _ in range(1000)]
        debt = dict(prompts=int(len(SUB)), base_seeds=BASE_RESTRICT["seeds"], ideal=float(idl.mean()), tuned=float(tun.mean()), debt=float(dd.mean()),
                    debt_ci=[float(np.quantile(bs, 0.025)), float(np.quantile(bs, 0.975))], debt_se=float(np.std(bs, ddof=1)), debt_pct=float(100 * dd.mean() / idl.mean()))
        debt["repaid_pct_view_a"] = {nm: float(100 * (x["cov"] - debt["tuned"]) / debt["debt"]) for nm, x in rec.get("a", {}).get("points", {}).items()
                                     if debt["debt"] > 0}
        rec["debt_restricted"] = debt
        lines.append(f"Debt (restricted, base >= {a_.restrict_base_k} of {BASE_RESTRICT['seeds']} seeds, {len(SUB)} prompts): ideal {debt['ideal']:.2f}, tuned "
                     f"{debt['tuned']:.2f}, debt {debt['debt']:.2f} [{debt['debt_ci'][0]:.2f}, {debt['debt_ci'][1]:.2f}] ({debt['debt_pct']:.0f}%); % repaid (view a): "
                     + ", ".join(f"{nm} {v:.0f}%" for nm, v in debt["repaid_pct_view_a"].items()))
        lines.append("")
    res["per_k"][str(k)] = rec
    print(f"[final] k={k} done", flush=True)
prov.stamp(res, __file__)
suffix = ("" if a_.judge == "geneval" else "_softtifa") + a_.tag
json.dump(res, open(os.path.join(od, f"final{suffix}.json"), "w"), indent=1, default=float)
open(os.path.join(od, f"final{suffix}.md"), "w").write("\n".join(lines) + "\n")
print("\n".join(lines))
