"""Q1 verdict (REVIEW_ACCEPTANCE §6) from an E2 sweep (CPU). Workstream A.

python scripts/analysis_q1.py --bench geneval200 --L geneval_nokl [--n 16] [--ks 1,2,4,8,16] [--B 1000] [--members ...]

Question: at k = 4 and 8, at matched pass@1 (within +-2 pts of the LoRA) and equal NFE, is MOSAIC, or the three-member
grid {best knob X, B, L}, on the held-out frontier? Is {X, B} > X for the best knob X?

Operationalisation (every choice is made on a selection half of the prompts and evaluated on the other half;
point estimates average 50 halvings; CIs re-make every choice inside each of B paired prompt resamples, H halvings):
  * knob families (each E2 member family with its values, e.g. pg in {0.02, 0.05}); equal-NFE families only (vmix,
    2x NFE, is reported separately). For each family the value maximising coverage@k subject to
    pass@1(value) >= pass@1(L) - 2 pts on the selection half (accuracy-matched knob; L itself is always feasible);
  * X = the family with the highest selection-half coverage@k among the accuracy-matched families;
  * MOSAIC = {L, B} split a* chosen on the selection half (as in the paper; its grid accuracy is reported);
  * {X, B}: split chosen on the selection half; {X, B, L}: integer budgets chosen on the selection half.
  Verdict per k: A1 if MOSAIC - X > 0 with CI excluding 0; else A2 if ({X,B} - X) or ({X,B,L} - {X,L}) has CI
  excluding 0 above 0 (the base must add on top of X; synthetic test s3 caught a version that credited L's gain to B);
  else A3. The final Q1 verdict needs the same branch at k = 4 and k = 8 (otherwise the weaker one).
Mode labels pooled over ALL members of the sweep (results/CONVENTIONS.md, frontier convention).
Writes results/e2/<bench>__<L>/analysis_q1.{json,md}.
"""
import argparse
import json
import os
import re
import subprocess
import sys
from collections import defaultdict

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from mosaic import modes as md  # noqa: E402
from mosaic import passk as pk  # noqa: E402
from mosaic.analyze import load_scores  # noqa: E402
from mosaic.io import load_prompts  # noqa: E402
from mosaic.paths import RESULTS, run_dir  # noqa: E402
from mosaic.tags import member_tag  # noqa: E402
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import analysis_provenance as prov  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--bench", default="geneval200")
ap.add_argument("--L", required=True)
ap.add_argument("--Bm", default="base")
ap.add_argument("--members", default=None, help="';'-separated specs; default = corridor_members.py p0 + p1")
ap.add_argument("--n", type=int, default=16)
ap.add_argument("--ks", default="1,2,4,8,16")
ap.add_argument("--B", type=int, default=1000)
ap.add_argument("--H", type=int, default=10)
ap.add_argument("--n_rep", type=int, default=50)
ap.add_argument("--tol", type=float, default=0.02)
ap.add_argument("--out", default=None)
args = ap.parse_args()
HERE = os.path.dirname(os.path.abspath(__file__))
if args.members:
    members = [m for m in args.members.split(";") if m]
else:
    members = []
    for g in ("p0", "p1"):
        members += subprocess.run([sys.executable, os.path.join(HERE, "corridor_members.py"), "--sharp", args.L, "--w_rlg", "1.4",
                                   "--group", g], capture_output=True, text=True).stdout.strip().split(";")
L, Bm, n = args.L, args.Bm, args.n


def family(spec):
    """'geneval_nokl|pg=0.05' -> 'pg'; 'tsw:..|tau=0.2,rev=1' -> 'time L->B'; 'vmix:..' -> 'vmix'; '..|a=0.5' -> 'weights'."""
    if spec.startswith("tsw:"):
        return "time L->B" if "rev=1" in spec else "time B->L"
    if spec.startswith("vmix:"):
        return "scores (vmix)"
    if spec.startswith("base|"):
        return "base " + spec.split("|")[1].split("=")[0]
    kv = spec.split("|")[1] if "|" in spec else ""
    key = kv.split("=")[0]
    return {"a": "weights (alpha)", "cfg": "cfg", "eta": "eta (SDE)", "cads": "cads", "ig": "interval guidance", "pg": "particle guidance",
            "temp": "temperature"}.get(key, key)


def nfe(spec):
    return 2.0 if spec.startswith("vmix:") else 1.0


meta = {p["id"]: p for p in load_prompts(args.bench)}
allm = [L, Bm] + [m for m in members if m not in (L, Bm)]
sc = {m: load_scores("sd35m", m, args.bench, "geneval") for m in allm}
missing = [m for m in allm if not sc[m]]
allm = [m for m in allm if sc[m]]
ids = sorted(pid for pid in meta if all(all((pid, j) in sc[m] for j in range(n)) for m in allm))
P = len(ids)
K = [int(k) for k in args.ks.split(",") if int(k) <= n]
_flagged = prov.guard([run_dir("sd35m", member_tag(m), args.bench) for m in allm], strict=True, need_sha=False)
print(f"[q1] {len(allm)} members with scores (missing: {missing}), {P} complete prompts, n={n}", flush=True)
cor = {m: np.array([[bool(sc[m][(pid, j)]["correct"]) for j in range(n)] for pid in ids]) for m in allm}
cnt = {m: [] for m in allm}
for pid in ids:
    keys = {m: [md.geneval_mode_key(meta[pid], sc[m][(pid, j)]) for j in range(n)] for m in allm}
    lab = md.mode_labels(keys, None, None)   # pooled over all members (frontier convention)
    M = int(max(l.max(initial=-1) for l in lab.values()) + 1)
    for m in allm:
        l = lab[m]
        cnt[m].append(np.bincount(l[l >= 0], minlength=M)[:M] if M else np.zeros(0, int))
acc1 = {m: cor[m].mean(1) for m in allm}   # per-prompt pass@1


def fails(m, b):
    return [pk.fail_all(n, c, b) if len(c) else np.zeros(0) for c in cnt[m]]


FA = {}


def F(m, b):
    if (m, b) not in FA:
        FA[(m, b)] = fails(m, b)
    return FA[(m, b)]


def grid_table(ms, k):
    """(P, nbud) coverage and (P, nbud) grid accuracy (mean per-image correctness) for budgets over members ms."""
    buds = list(pk.compositions(k, len(ms)))
    TC = np.zeros((P, len(buds)))
    TA = np.zeros((P, len(buds)))
    TPk = np.zeros((P, len(buds)))
    for bi, bud in enumerate(buds):
        f = None
        for m, b in zip(ms, bud):
            t = F(m, b)
            f = t if f is None else [x * y for x, y in zip(f, t)]
        TC[:, bi] = [float((1 - x).sum()) for x in f]
        TA[:, bi] = sum(b * acc1[m] for m, b in zip(ms, bud)) / k
        TPk[:, bi] = pk.portfolio_pass_multi([n] * len(ms), [cor[m].sum(1) for m in ms], bud)
    return TC, TA, buds, TPk


fams = defaultdict(list)
for m in allm:
    if m in (L, Bm):
        continue
    fams[family(m)].append(m)
eq_fams = {f: v for f, v in fams.items() if all(nfe(m) == 1.0 for m in v) and not f.startswith("base ")}

res = dict(bench=args.bench, L=L, B=Bm, n=n, P=P, K=K, tol=args.tol, modes_sha256=md.modes_hash(), missing=missing,
           families={f: v for f, v in fams.items()}, equal_nfe_families=sorted(eq_fams), per_k={})


def protocol(idx_sel, idx_ev, k, T):
    """One halving: all choices on idx_sel, values on idx_ev. T: precomputed tables for this k."""
    out = {}
    pL = acc1[L][idx_sel].mean()
    covL = T["single"][L][0][idx_sel].mean()
    # accuracy-matched knob value per family
    fam_choice = {}
    for f, ms in eq_fams.items():
        best, bv = L, covL
        for m in ms:
            if acc1[m][idx_sel].mean() >= pL - args.tol:
                v = T["single"][m][0][idx_sel].mean()
                if v > bv:
                    best, bv = m, v
        fam_choice[f] = (best, bv)
    Xf = max(fam_choice, key=lambda f: fam_choice[f][1]) if fam_choice else None
    X = fam_choice[Xf][0] if Xf else L
    ev = lambda tab, j: float(tab[idx_ev, j].mean())  # noqa: E731
    for f, (m, _) in fam_choice.items():
        out[f"fam:{f}"] = (ev(T["single"][m][0], 0), float(acc1[m][idx_ev].mean()), m, ev(T["single"][m][3], 0))
    out["L"] = (ev(T["single"][L][0], 0), float(acc1[L][idx_ev].mean()), L, ev(T["single"][L][3], 0))
    out["B"] = (ev(T["single"][Bm][0], 0), float(acc1[Bm][idx_ev].mean()), Bm, ev(T["single"][Bm][3], 0))
    out["X"] = (ev(T["single"][X][0], 0), float(acc1[X][idx_ev].mean()), X, ev(T["single"][X][3], 0))
    TC, TA, buds, TPk = T["pair"][L]
    j = int(np.argmax(TC[idx_sel].mean(0)))
    out["MOSAIC"] = (ev(TC, j), ev(TA, j), buds[j], ev(TPk, j))
    TC, TA, buds, TPk = T["pair"][X]
    j = int(np.argmax(TC[idx_sel].mean(0)))
    out["XB"] = (ev(TC, j), ev(TA, j), buds[j], ev(TPk, j))
    TC, TA, buds, TPk = T["triple"][X] if X != L else T["pair"][L]
    j = int(np.argmax(TC[idx_sel].mean(0)))
    out["XBL"] = (ev(TC, j), ev(TA, j), buds[j], ev(TPk, j))
    # {X, L} without the base: the reference for the base's contribution inside the three-member grid
    TC, TA, buds, TPk = T["pairL"][X] if X != L else T["single"][L]
    j = int(np.argmax(TC[idx_sel].mean(0)))
    out["XL"] = (ev(TC, j), ev(TA, j), buds[j], ev(TPk, j))
    # accuracy-matched mixed grids: split constrained to grid pass@1 >= pass@1(L) - tol on the selection half
    for name, tab in (("MOSAIC@matched", T["pair"][L]), ("XB@matched", T["pair"][X]),
                      ("XBL@matched", T["triple"][X] if X != L else T["pair"][L])):
        TC, TA, buds, TPk = tab
        ok = TA[idx_sel].mean(0) >= pL - args.tol
        sc_ = np.where(ok, TC[idx_sel].mean(0), -np.inf)
        j = int(np.argmax(sc_))
        out[name] = (ev(TC, j), ev(TA, j), buds[j], ev(TPk, j))
    out["Xfam"] = Xf
    # vmix (2x NFE) reported separately: best accuracy-matched value
    vm = fams.get("scores (vmix)", [])
    cand = [m for m in vm if acc1[m][idx_sel].mean() >= pL - args.tol]
    if cand:
        m = max(cand, key=lambda m: T["single"][m][0][idx_sel].mean())
        out["vmix_2xNFE"] = (ev(T["single"][m][0], 0), float(acc1[m][idx_ev].mean()), m, ev(T["single"][m][3], 0))
    return out


def summarise(runs):
    keys = [k for k in runs[0] if k != "Xfam"]
    s = {}
    for key in keys:
        vals = [r[key] for r in runs if key in r]
        s[key] = dict(cov=float(np.mean([v[0] for v in vals])), pass1=float(np.mean([v[1] for v in vals])),
                      passk=float(np.mean([v[3] for v in vals])),
                      choice=max(sorted(set(map(str, (v[2] for v in vals)))), key=[str(v[2]) for v in vals].count))
    fam_counts = defaultdict(int)
    for r in runs:
        fam_counts[r["Xfam"]] += 1
    s["Xfam_counts"] = dict(fam_counts)
    return s


def diffs(runs):
    d = {}
    for name, a, b in (("MOSAIC-X", "MOSAIC", "X"), ("XB-X", "XB", "X"), ("XBL-X", "XBL", "X"), ("XBL-XL", "XBL", "XL"), ("MOSAIC-L", "MOSAIC", "L"),
                       ("X-L", "X", "L"), ("XBL-MOSAIC", "XBL", "MOSAIC"), ("MOSAIC@matched-X", "MOSAIC@matched", "X"),
                       ("XB@matched-X", "XB@matched", "X"), ("XBL@matched-X", "XBL@matched", "X")):
        d[name] = float(np.mean([r[a][0] - r[b][0] for r in runs]))
    return d


rng = np.random.default_rng(0)
md_lines = [f"# Q1 analysis: {args.bench}, L = {L}, B = {Bm} (P = {P}, n = {n}; generated by code/scripts/analysis_q1.py)", "",
            f"Accuracy-matched knobs: pass@1 >= pass@1(L) - {100 * args.tol:.0f} pts on the selection half; equal-NFE families: "
            + ", ".join(sorted(eq_fams)) + ". Modes pooled over all members. 95% CIs: paired prompt bootstrap, "
            f"B = {args.B}, every choice re-made in each resample ({args.H} halvings).", ""]
if missing:
    md_lines += [f"Members without scores (excluded): {', '.join(missing)}", ""]
for k in K:
    T = dict(single={m: grid_table([m], k) for m in allm},
             pair={m: grid_table([m, Bm], k) for m in allm if m != Bm},
             triple={m: grid_table([m, Bm, L], k) for m in allm if m not in (L, Bm)},
             pairL={m: grid_table([m, L], k) for m in allm if m not in (L, Bm)})
    runs = []
    r0 = np.random.default_rng(1)
    for _ in range(args.n_rep):
        perm = r0.permutation(P)
        runs.append(protocol(perm[: P // 2], perm[P // 2:], k, T))
    point = summarise(runs)
    pdiff = diffs(runs)
    boots = defaultdict(list)
    for b in range(args.B):
        idx = rng.integers(0, P, P)
        rr = []
        for _ in range(args.H):
            perm = idx[rng.permutation(P)]
            rr.append(protocol(perm[: P // 2], perm[P // 2:], k, T))
        for key, v in diffs(rr).items():
            boots[key].append(v)
    ci = {key: [float(np.quantile(v, 0.025)), float(np.quantile(v, 0.975))] for key, v in boots.items()}
    pos = lambda key: ci[key][0] > 0  # noqa: E731
    # A2 requires the BASE to add on top of X: {X,B} > X, or {X,B,L} > {X,L} (so a gain from adding L does not count)
    verdict = "A1" if pos("MOSAIC-X") else ("A2" if (pos("XB-X") or pos("XBL-XL")) else "A3")
    verdict_m = "A1" if pos("MOSAIC@matched-X") else ("A2" if pos("XB@matched-X") else "A3")
    res["per_k"][str(k)] = dict(point=point, diff=pdiff, diff_ci=ci, verdict=verdict, verdict_matched_grids=verdict_m)
    md_lines += [f"## k = {k}: verdict {verdict} (accuracy-matched grids: {verdict_m}) (X = {max(point['Xfam_counts'], key=point['Xfam_counts'].get)}, chosen in "
                 f"{max(point['Xfam_counts'].values())}/{args.n_rep} halvings)", "",
                 "| method (held-out) | coverage@k | grid pass@1 | pass@k | typical choice |", "|---|---|---|---|---|"]
    for key, v in point.items():
        if key == "Xfam_counts":
            continue
        md_lines.append(f"| {key} | {v['cov']:.3f} | {100 * v['pass1']:.1f} | {100 * v['passk']:.1f} | {v['choice']} |")
    md_lines += ["", "| difference | estimate | 95% CI |", "|---|---|---|"]
    for key in pdiff:
        md_lines.append(f"| {key} | {pdiff[key]:+.3f} | [{ci[key][0]:+.3f}, {ci[key][1]:+.3f}] |")
    md_lines.append("")
    print(f"[q1] k={k} verdict {verdict} diff {pdiff} ci {ci}", flush=True)
v4, v8 = res["per_k"].get("4", {}).get("verdict"), res["per_k"].get("8", {}).get("verdict")
order = {"A1": 0, "A2": 1, "A3": 2}
res["Q1"] = (v4 if v4 == v8 else max([v for v in (v4, v8) if v], key=lambda v: order[v])) if (v4 or v8) else None
md_lines.insert(1, f"\n**Q1 verdict (k=4: {v4}, k=8: {v8}) -> {res['Q1']}**\n")
out = args.out or os.path.join(RESULTS, "e2", f"{args.bench}__{L}")
os.makedirs(out, exist_ok=True)
prov.stamp(res, __file__)
res["superseded_inputs"] = _flagged
json.dump(res, open(os.path.join(out, "analysis_q1.json"), "w"), indent=1)
open(os.path.join(out, "analysis_q1.md"), "w").write("\n".join(md_lines) + "\n")
print("\n".join(md_lines))
