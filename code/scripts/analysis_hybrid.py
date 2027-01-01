"""Hybrid tiles (CPU): replace the raw base member of the split by the base->LoRA time-switch member. Workstream A.

python scripts/analysis_hybrid.py --L geneval_nokl [--bench geneval200] [--n 16] [--ks 4,8,16] [--B 1000] [--H 10]

Members: L (reward LoRA), B (base), T<tau> = tsw:L|tau (base for the first tau of the steps, then L; keeps the base's layout,
gets LoRA detail), A05 = L|a=0.5 (best Q1 knob). Grids (budgets chosen on a selection half of the prompts to maximise
coverage@k, evaluated on the other half; 50 halvings; CIs = paired prompt bootstrap B x H halvings, every choice re-made):
  {L,B}=MOSAIC, {L,T}, {L,B,T}, {A05,B,L}, {A05,T,L}   for each sampled tau in {0.2, 0.4}
Reported per grid: coverage@k (expected distinct correct modes), grid accuracy (mean per-image correctness = grid pass@1),
pass@k. Paired differences vs MOSAIC and vs L.
Router: category router (GenEval tag; cross-fitted 5 folds x 10 reps) applied to the best grid family's budgets.
Accuracy-matched dominance (the Pareto question): for every single-model member m (every knob strength), the best
composition's budgets are chosen on the selection half subject to grid accuracy >= accuracy(m) on that half; reported:
coverage(composition) - coverage(m) and accuracy(composition) - accuracy(m) on the evaluation half, with CIs.
Modes pooled over ALL members of the sweep (frontier convention, results/CONVENTIONS.md).
Writes results/e2/<bench>__<L>/hybrid.{json,md} and pareto_points.json (for MOSAIC/figures/make_pareto.py).
"""
import argparse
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
ap.add_argument("--taus", default="0.2,0.4")
ap.add_argument("--out", default=None)
args = ap.parse_args()
HERE = os.path.dirname(os.path.abspath(__file__))
L, Bm, n = args.L, "base", args.n
A05 = f"{L}|a=0.5"
TS = {t: f"tsw:{L}|tau={t}" for t in args.taus.split(",")}
sweep = []
for g in ("p0", "p1"):
    sweep += subprocess.run([sys.executable, os.path.join(HERE, "corridor_members.py"), "--sharp", L, "--w_rlg", "1.4", "--group", g],
                            capture_output=True, text=True).stdout.strip().split(";")
meta = {p["id"]: p for p in load_prompts(args.bench)}
allm = [L, Bm] + [m for m in sweep if m not in (L, Bm)]
sc = {m: load_scores("sd35m", m, args.bench, "geneval") for m in allm}
allm = [m for m in allm if sc[m]]
flagged = prov.guard([run_dir("sd35m", member_tag(m), args.bench) for m in allm], strict=True, need_sha=False)
ids = sorted(pid for pid in meta if all(all((pid, j) in sc[m] for j in range(n)) for m in allm))
P = len(ids)
cat = np.array([meta[i]["tag"] for i in ids])
K = [int(k) for k in args.ks.split(",")]
TS = {t: m for t, m in TS.items() if m in allm}
print(f"[hybrid] {len(allm)} members, P={P}, taus {list(TS)}", flush=True)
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
FA = {}


def F(m, b):
    if (m, b) not in FA:
        FA[(m, b)] = [pk.fail_all(n, c, b) if len(c) else np.zeros(0) for c in cnt[m]]
    return FA[(m, b)]


def grid_table(ms, k):
    buds = list(pk.compositions(k, len(ms)))
    TC, TA, TP = (np.zeros((P, len(buds))) for _ in range(3))
    for bi, bud in enumerate(buds):
        f = None
        for m, b in zip(ms, bud):
            t = F(m, b)
            f = t if f is None else [x * y for x, y in zip(f, t)]
        TC[:, bi] = [float((1 - x).sum()) for x in f]
        TA[:, bi] = sum(b * acc1[m] for m, b in zip(ms, bud)) / k
        TP[:, bi] = pk.portfolio_pass_multi([n] * len(ms), [cor[m].sum(1) for m in ms], bud)
    return dict(C=TC, A=TA, P=TP, buds=buds, ms=ms)


def families():
    fam = {"MOSAIC {L,B}": [L, Bm]}
    for t, T in TS.items():
        fam[f"{{L,T{t}}}"] = [L, T]
        fam[f"{{L,B,T{t}}}"] = [L, Bm, T]
        if A05 in allm:
            fam[f"{{A0.5,T{t},L}}"] = [A05, T, L]
    if A05 in allm:
        fam["{A0.5,B,L}"] = [A05, Bm, L]
    return fam


def choose(tab, sel, acc_min=None):
    s = tab["C"][sel].mean(0)
    if acc_min is not None:
        s = np.where(tab["A"][sel].mean(0) >= acc_min - 1e-12, s, -np.inf)
        if not np.isfinite(s).any():
            return None   # no budget reaches the required grid accuracy on the selection half
    return int(np.argmax(s))


def halving(tabs, sel, ev):
    out = {}
    for name, tab in tabs.items():
        j = choose(tab, sel)
        out[name] = (tab["C"][ev, j].mean(), tab["A"][ev, j].mean(), tab["P"][ev, j].mean(), tab["buds"][j])
    return out


def nested(tabs, rng, idx=None, H=None):
    idx = np.arange(P) if idx is None else idx
    runs = []
    for _ in range(H or args.n_rep):
        perm = idx[rng.permutation(len(idx))]
        runs.append(halving(tabs, perm[: P // 2], perm[P // 2:]))
    return runs


def ci(v):
    return [float(np.quantile(v, 0.025)), float(np.quantile(v, 0.975))]


res = dict(bench=args.bench, L=L, n=n, P=P, K=K, taus=list(TS), modes_sha256=md.modes_hash(), per_k={}, superseded_inputs=flagged)
md_lines = [f"# Hybrid tiles: {args.bench}, L = {L} (P = {P}, n = {n}; generated by code/scripts/analysis_hybrid.py)", "",
            "T<tau> = base for the first tau of the denoising steps, then the LoRA (tsw member). Budgets chosen per k on held-out "
            "prompts (maximise coverage). Grid acc = mean per-image correctness of the grid (= grid pass@1). 95% CIs: paired prompt "
            f"bootstrap B = {args.B}, budgets re-chosen in each resample ({args.H} halvings). Modes pooled over all sweep members.", ""]
pareto = dict(L=L, k={})
for k in K:
    fam = families()
    tabs = {name: grid_table(ms, k) for name, ms in fam.items()}
    singles = {m: grid_table([m], k) for m in allm}
    tabs_all = dict(tabs, **{"L": singles[L], "A0.5": singles.get(A05, singles[L])})
    point = nested(tabs_all, np.random.default_rng(1))
    summ = {name: dict(cov=float(np.mean([r[name][0] for r in point])), acc=float(np.mean([r[name][1] for r in point])),
                       passk=float(np.mean([r[name][2] for r in point])),
                       buds=max(sorted(set(str(r[name][3]) for r in point)), key=[str(r[name][3]) for r in point].count)) for name in tabs_all}
    rng = np.random.default_rng(0)
    boots = defaultdict(list)
    for b in range(args.B):
        idx = rng.integers(0, P, P)
        rr = nested(tabs_all, rng, idx, args.H)
        for name in tabs_all:
            for ref in ("MOSAIC {L,B}", "L"):
                if name != ref:
                    boots[(name, ref, "cov")].append(np.mean([r[name][0] - r[ref][0] for r in rr]))
                    boots[(name, ref, "acc")].append(np.mean([r[name][1] - r[ref][1] for r in rr]))
    diffs = {f"{a} - {r} ({w})": dict(est=float(np.mean([x[a][0 if w == 'cov' else 1] - x[r][0 if w == 'cov' else 1] for x in point])), ci=ci(v))
             for (a, r, w), v in boots.items()}
    # router on the best composition family (by held-out coverage)
    best = max(tabs, key=lambda nm: summ[nm]["cov"])
    tb = tabs[best]
    rc, ra = np.zeros(P), np.zeros(P)
    gc, ga = np.zeros(P), np.zeros(P)
    rr_ = np.random.default_rng(5)
    for rep in range(10):
        perm = rr_.permutation(P)
        for f in range(5):
            te = perm[f::5]
            tr = np.setdiff1d(perm, te)
            jg = int(np.argmax(tb["C"][tr].mean(0)))
            for p in te:
                same = tr[cat[tr] == cat[p]]
                j = int(np.argmax(tb["C"][same].mean(0))) if len(same) >= 3 else jg
                rc[p] += tb["C"][p, j] / 10; ra[p] += tb["A"][p, j] / 10
                gc[p] += tb["C"][p, jg] / 10; ga[p] += tb["A"][p, jg] / 10
    brng = np.random.default_rng(7)
    bci = lambda x: ci([x[brng.integers(0, P, P)].mean() for _ in range(args.B)])  # noqa: E731
    router = dict(family=best, global_cov=float(gc.mean()), routed_cov=float(rc.mean()), gain=float((rc - gc).mean()), gain_ci=bci(rc - gc),
                  global_acc=float(ga.mean()), routed_acc=float(ra.mean()), acc_diff=float((ra - ga).mean()), acc_diff_ci=bci(ra - ga))
    # accuracy-matched dominance of every single-model member by the best composition family per member
    dom = {}
    knobs = [m for m in allm if m not in (L, Bm) and not m.startswith("base|")]
    for m in knobs + [L]:
        best_d = None
        for name, tab in tabs.items():
            r0 = np.random.default_rng(11)
            dc, da, nf = [], [], 0
            for _ in range(args.n_rep):
                perm = r0.permutation(P)
                sel, ev = perm[: P // 2], perm[P // 2:]
                j = choose(tab, sel, acc_min=acc1[m][sel].mean())
                if j is None:
                    nf += 1
                    continue
                dc.append(tab["C"][ev, j].mean() - singles[m]["C"][ev, 0].mean()); da.append(tab["A"][ev, j].mean() - acc1[m][ev].mean())
            if nf > 0.05 * args.n_rep:
                continue   # composition cannot reach this member's accuracy reliably
            if best_d is None or np.mean(dc) > best_d["dcov"]:
                best_d = dict(comp=name, dcov=float(np.mean(dc)), dacc=float(np.mean(da)))
        if best_d is None:
            dom[m] = dict(comp=None, infeasible=True, acc_m=float(acc1[m].mean()), cov_m=float(singles[m]["C"][:, 0].mean()))
            continue
        # CI for the chosen composition (composition fixed, budgets re-chosen in each resample)
        tab = tabs[best_d["comp"]]
        rb = np.random.default_rng(13)
        bc, ba, nfb = [], [], 0
        for _ in range(args.B):
            idx = rb.integers(0, P, P)
            perm = idx[rb.permutation(P)]
            sel, ev = perm[: P // 2], perm[P // 2:]
            j = choose(tab, sel, acc_min=acc1[m][sel].mean())
            if j is None:
                nfb += 1
                continue
            bc.append(tab["C"][ev, j].mean() - singles[m]["C"][ev, 0].mean()); ba.append(tab["A"][ev, j].mean() - acc1[m][ev].mean())
        best_d.update(infeasible_frac=nfb / args.B, dcov_ci=ci(bc), dacc_ci=ci(ba), acc_m=float(acc1[m].mean()), cov_m=float(singles[m]["C"][:, 0].mean()))
        dom[m] = best_d
    n_dom = sum(1 for d in dom.values() if d.get("comp") and d["dcov_ci"][0] > 1e-9 and d["infeasible_frac"] <= 0.05)
    n_inf = sum(1 for d in dom.values() if not d.get("comp"))
    res["per_k"][str(k)] = dict(point=summ, diffs=diffs, router=router, dominance=dom, n_dominated=n_dom, n_infeasible=n_inf, n_single=len(dom))
    # descriptive Pareto points (full sample, all budgets / all strengths)
    pareto["k"][str(k)] = dict(
        singles={m: dict(acc=float(acc1[m].mean()), cov=float(singles[m]["C"][:, 0].mean())) for m in allm},
        curves={name: dict(acc=tab["A"].mean(0).tolist(), cov=tab["C"].mean(0).tolist(), buds=[list(b) for b in tab["buds"]], ms=tab["ms"])
                for name, tab in tabs.items()},
        heldout={name: summ[name] for name in tabs_all})
    md_lines += [f"## k = {k}", "", "| grid (held-out budgets) | coverage@k | grid acc (%) | pass@k (%) | typical budgets |", "|---|---|---|---|---|"]
    for name, v in summ.items():
        md_lines.append(f"| {name} | {v['cov']:.3f} | {100 * v['acc']:.1f} | {100 * v['passk']:.1f} | {v['buds']} |")
    md_lines += ["", "| difference | estimate | 95% CI |", "|---|---|---|"]
    for key, v in diffs.items():
        if "MOSAIC" in key.split(" - ")[1] or key.startswith(("{L,T", "{L,B,T", "{A0.5")):
            md_lines.append(f"| {key} | {v['est']:+.3f} | [{v['ci'][0]:+.3f}, {v['ci'][1]:+.3f}] |")
    md_lines += ["", f"Router (category, cross-fitted) on the best family {best}: coverage {router['global_cov']:.3f} -> {router['routed_cov']:.3f} "
                 f"(gain {router['gain']:+.3f} [{router['gain_ci'][0]:+.3f}, {router['gain_ci'][1]:+.3f}]); grid acc "
                 f"{100 * router['global_acc']:.1f} -> {100 * router['routed_acc']:.1f}%.", "",
                 f"Accuracy-matched dominance: a composition beats {n_dom} of {len(dom)} single-model members (every knob strength + L) "
                 f"in coverage at >= their grid accuracy (CI > 0, feasible in >= 95% of resamples); {n_inf} members are more accurate "
                 "than any composition can be made (infeasible). The composition per member is picked on the full sample (point estimate), "
                 "its budgets are re-chosen in every resample.", "",
                 "| member | its acc (%) | its cov | best composition | Δcov [95% CI] | Δacc (pts) [95% CI] |", "|---|---|---|---|---|---|"]
    for m, d in sorted(dom.items(), key=lambda x: -x[1]["acc_m"]):
        if not d.get("comp"):
            md_lines.append(f"| {m} | {100 * d['acc_m']:.1f} | {d['cov_m']:.3f} | infeasible (no composition reaches its accuracy) | | |")
            continue
        md_lines.append(f"| {m} | {100 * d['acc_m']:.1f} | {d['cov_m']:.3f} | {d['comp']} | {d['dcov']:+.3f} [{d['dcov_ci'][0]:+.3f}, {d['dcov_ci'][1]:+.3f}] | "
                        f"{100 * d['dacc']:+.1f} [{100 * d['dacc_ci'][0]:+.1f}, {100 * d['dacc_ci'][1]:+.1f}] |")
    md_lines.append("")
    print(f"[hybrid] k={k}: best {best} cov {summ[best]['cov']:.3f} acc {summ[best]['acc']:.3f}; dominated {n_dom}/{len(dom)}, infeasible {n_inf}", flush=True)
out = args.out or os.path.join(RESULTS, "e2", f"{args.bench}__{L}")
os.makedirs(out, exist_ok=True)
prov.stamp(res, __file__)
prov.stamp(pareto, __file__)
json.dump(res, open(os.path.join(out, "hybrid.json"), "w"), indent=1)
json.dump(pareto, open(os.path.join(out, "pareto_points.json"), "w"), indent=1)
open(os.path.join(out, "hybrid.md"), "w").write("\n".join(md_lines) + "\n")
print("\n".join(md_lines))
