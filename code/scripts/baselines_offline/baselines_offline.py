"""Offline reviewer baselines at the accuracy target (CPU only, mosaic env; no sampling, no GPU). Workstream: reviewer prep 2026-11-07.

python code/scripts/baselines_offline/baselines_offline.py --L geneval_nokl [--ks 8] [--B 500] [--H 2] [--R 300]
python code/scripts/baselines_offline/baselines_offline.py --L geneval_kl
-> results/baselines_offline/<L>/baselines.{json,md}

Protocol = results/e2/geneval200__<L>/final.json (analysis_final.py), whose head is exec'd here unchanged (same menu, same
pools j < 16, same mode keys, same accuracy target tuned - 2 pts on the selection half, same 50 halvings, same paired prompt
bootstrap B x H with every choice re-made and the same RNG streams, so MOSAIC's rows reproduce final.json exactly).

Baseline 1: best-of-N with a novelty filter on the TUNED model (and the other pools that have the deployable OWLv2/SigLIP filter
verdicts: base, LoRA 0.5, time switch 0.2, prompt rewrites). Same procedure as mosaic.highacc.reject (paper's base best-of-N):
draw seeds in random order; accept a draw if the independent filter (OWLv2 + SigLIP, never the evaluation judge) says correct;
  bon-filter  : stop at k accepted or `cap` draws;
  bon-nov     : draw all `cap`, choose k accepted by farthest-point on the OWLv2 layout feature (reject+nov);
if fewer than k are accepted the grid is filled with the highest-filter-score rejected draws. Per-prompt expectation over R
Monte-Carlo draw orders. Cost = draws / k (x one sampler call per tile); filter calls are extra.
  oracle      : NON-DEPLOYABLE ceiling: the evaluation judge AND the mode keys are known; from `cap` draws keep one correct
                image per distinct mode (new layout first), fill with correct, then incorrect. Upper bound for any filter/novelty rule.
Baseline 2: every single setting of the 1x menu evaluated as a fixed grid (all k images from it) at the target, plus per-knob
families (the knob's strengths + tuned, choice on the selection half by the shared rule).
Distinct correct under the main definition (layout x open colour, protocol v1) and layout-only (colour part removed, as
analysis_colourfree.py) - choices always under the main definition.
"""
import argparse
import json
import os
import sys
import time
from collections import Counter
from multiprocessing import Pool

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--L", required=True)
ap.add_argument("--ks", default="8")
ap.add_argument("--B", type=int, default=500)
ap.add_argument("--H", type=int, default=2)
ap.add_argument("--R", type=int, default=300)
ap.add_argument("--procs", type=int, default=6)
ap.add_argument("--out", default=None)
A = ap.parse_args()

HERE = os.path.dirname(os.path.abspath(__file__))
SCRIPTS = os.path.dirname(HERE)
CODE = os.path.dirname(SCRIPTS)
sys.path.insert(0, CODE)
sys.path.insert(0, SCRIPTS)

# ------------------------------------------------------------------ the paper's protocol (analysis_final.py head, unchanged)
EXTRA = {"geneval_nokl": "pv1-geneval_nokl|a=0.75;pv1-geneval_nokl|a=0.5;pv3-geneval_nokl"}.get(A.L, "")   # = final.json 'command'
fin = os.path.join(SCRIPTS, "analysis_final.py")
argv0 = list(sys.argv)
sys.argv = [fin, "--L", A.L, "--ks", A.ks, "--B", str(A.B), "--H", str(A.H)] + (["--extra", EXTRA] if EXTRA else [])
G = {"__file__": fin, "__name__": "final_lib"}
src = open(fin).read()
head = src.split("\nFAMS = [")[0]
exec(compile(head, "analysis_final.py(head)", "exec"), G)
sys.argv = argv0
P, L, Bm, ids, meta, acc1, n = (G[x] for x in ("P", "L", "Bm", "ids", "meta", "acc1", "n"))
cov_pp, acc_pp, fam_points, rule_choose, nfe_of = (G[x] for x in ("cov_pp", "acc_pp", "fam_points", "rule_choose", "nfe_of"))
MENU1, MENUF, SEL, PV, FAMILY, BENCH = (G[x] for x in ("MENU1", "MENUF", "SEL", "PV", "FAMILY", "BENCH"))
pk, md = G["pk"], G["md"]
_key = G["g"]["_key"]
from mosaic.analyze import load_scores  # noqa: E402
from mosaic.highacc import select as S  # noqa: E402
from mosaic.highacc.sim import greedy  # noqa: E402
from mosaic.highacc.verifier_owl import load_owl  # noqa: E402
import analysis_provenance as prov  # noqa: E402

KS = [int(x) for x in A.ks.split(",")]
OUT = A.out or os.path.join(CODE, "..", "results", "baselines_offline", L)
os.makedirs(OUT, exist_ok=True)
print(f"[bo] {L}: P={P}, n={n}, menu1 {len(MENU1)}, sel {SEL}, pv {PV}", flush=True)


def layout(key):
    return None if key is None else key.split("/")[0]


# ------------------------------------------------------------------ generic coverage over pooled keys (layout-only; main = sanity)
KEYS = {}   # (member, prompt index) -> list of main keys (None = incorrect), j < n


def keys_of(m, pi):
    if (m, pi) not in KEYS:
        KEYS[(m, pi)] = [_key(ids[pi], m, j) for j in range(n)]
    return KEYS[(m, pi)]


_GC = {}


def gen_cov(menu, b, k, keyf):
    ck = (tuple(menu), tuple(b), k, keyf.__name__)
    if ck not in _GC:
        out = np.zeros(P)
        for pi in range(P):
            prod = {}
            for m, bi in zip(menu, b):
                if not bi:
                    continue
                cnt = Counter(x for x in (keyf(kk) for kk in keys_of(m, pi)) if x is not None)
                if not cnt:
                    continue
                ks_ = list(cnt)
                f = pk.fail_all(n, np.array([cnt[x] for x in ks_]), bi)
                for x, fx in zip(ks_, f):
                    prod[x] = prod.get(x, 1.0) * fx
            out[pi] = sum(1 - v for v in prod.values())
        _GC[ck] = out
    return _GC[ck]


def ident(x):
    return x


# ------------------------------------------------------------------ best-of-N pools
def pools_for(L):
    p = {L: [("", 0, 32), ("ha", 32, 64)], "base": [("", 0, 32)], f"{L}|a=0.5": [("", 0, 16), ("ha", 16, 32)],
         f"tsw:{L}|tau=0.2": [("", 0, 16), ("ha", 16, 32)], f"pv1-{L}": [("", 0, 16)]}
    for x in ("eta=0.8", "cfg=3", "cfg=7"):   # no OWL verdicts: oracle ceiling only
        p[f"{L}|{x}"] = [("", 0, 16)]
    return p


def load_pool(m, ranges):
    ge, ow = {}, {}
    for tag, lo, hi in ranges:
        g_ = load_scores(FAMILY, m, BENCH, "geneval", tag)
        o_ = load_owl(FAMILY, m, BENCH, tag)
        ge.update({k: v for k, v in g_.items() if lo <= k[1] < hi})
        ow.update({k: v for k, v in o_.items() if lo <= k[1] < hi})
    js = [j for _, lo, hi in ranges for j in range(lo, hi)]
    ok_ge = all((pid, j) in ge for pid in ids for j in js)
    if not ok_ge:   # largest complete prefix
        cut = 0
        while cut < len(js) and all((pid, js[cut]) in ge for pid in ids):
            cut += 1
        js = js[:cut]
    if not js:
        return None
    has_owl = all((pid, j) in ow for pid in ids for j in js)
    X = []
    for pid in ids:
        rows = [ge[(pid, j)] for j in js]
        cor = np.array([bool(r["correct"]) for r in rows])
        mk = [md.geneval_mode_key(meta[pid], r) for r in rows]
        x = dict(cor=cor, mk=mk, lk=[layout(k_) for k_ in mk])
        if has_owl:
            x["owl_cor"] = np.array([bool(ow[(pid, j)]["correct"]) for j in js])
            x["owl_soft"] = np.array([float(ow[(pid, j)]["soft"]) for j in js])
            x["owlF"] = np.stack([S.layout_feature(meta[pid], ow[(pid, j)]["top"], ow[(pid, j)].get("colp")) for j in js])
        X.append(x)
    return dict(n=len(js), owl=has_owl, X=X)


def realise(x, k, cap, rng, method):
    nn = len(x["cor"])
    order = rng.permutation(nn)[:cap]
    if method == "oracle":
        drawn = len(order)
        cor = [int(i) for i in order if x["cor"][i]]
        seen_m, seen_l, pick, rest = set(), set(), [], []
        # one per new main key, images that also add a new layout key first
        for pass_ in (0, 1):
            for i in cor:
                if i in pick or x["mk"][i] in seen_m:
                    continue
                if pass_ == 0 and x["lk"][i] in seen_l:
                    continue
                pick.append(i); seen_m.add(x["mk"][i]); seen_l.add(x["lk"][i])
        pick = pick[:k]
        pick += [i for i in cor if i not in pick][:k - len(pick)]
        pick += [int(i) for i in order if not x["cor"][i]][:k - len(pick)]
        return pick, drawn
    nov = method == "bon-nov"
    acc, drawn = [], 0
    for i in order:
        drawn += 1
        if x["owl_cor"][i]:
            acc.append(int(i))
            if len(acc) == k and not nov:
                break
    if nov and len(acc) > k:
        loc = greedy(x["owlF"][acc], k, None, "euc")
        acc = [acc[j] for j in loc]
    if len(acc) < k:
        rej = [int(i) for i in order[:drawn] if int(i) not in acc]
        rej = sorted(rej, key=lambda i: -x["owl_soft"][i])[:k - len(acc)]
        acc = acc + rej
    return acc[:k], drawn


def _mc(job):
    pi, x, k, cap, method, R = job
    rng = np.random.default_rng([11, k, cap, ["bon-filter", "bon-nov", "oracle"].index(method), pi])
    st = []
    for _ in range(R):
        t, d = realise(x, k, cap, rng, method)
        c = x["cor"][t]
        st.append((len({x["mk"][i] for i in t if x["cor"][i]}), c.mean(), len({x["lk"][i] for i in t if x["cor"][i]}), d))
    return pi, np.mean(st, 0)


def bon_items(k):
    items = {}
    pools = {}
    for m, rg in pools_for(L).items():
        t0 = time.time()
        pl = load_pool(m, rg)
        if pl is None:
            print(f"[bo] pool {m}: none", flush=True)
            continue
        pools[m] = pl
        print(f"[bo] pool {m}: n = {pl['n']}, owl = {pl['owl']} ({time.time() - t0:.0f}s)", flush=True)
    for m, pl in pools.items():
        caps = sorted({c for c in (2 * k, 4 * k, pl["n"]) if k < c <= pl["n"]})
        methods = (["bon-filter", "bon-nov"] if pl["owl"] else []) + ["oracle"]
        for cap in caps:
            for meth in methods:
                R = 1 if (meth == "oracle" and cap == pl["n"]) else A.R
                jobs = [(pi, pl["X"][pi], k, cap, meth, R) for pi in range(P)]
                with Pool(A.procs) as pool_:
                    res = dict(pool_.map(_mc, jobs, chunksize=5))
                M = np.stack([res[pi] for pi in range(P)])
                name = f"{meth} | {m} | N={cap}"
                items[name] = dict(cov=M[:, 0], acc=M[:, 1], lay=M[:, 2], nfe=float(M[:, 3].mean() / k), pool=m, pool_n=pl["n"],
                                   cap=cap, method=meth, deployable=meth != "oracle")
                print(f"[bo] k={k} {name}: cov {M[:, 0].mean():.2f} acc {M[:, 1].mean():.3f} nfe {M[:, 3].mean() / k:.2f}x", flush=True)
    return items, {m: dict(n=pl["n"], owl=pl["owl"]) for m, pl in pools.items()}


# ------------------------------------------------------------------ evaluation (final.json protocol)
def knob_groups():
    gr = {"LoRA strength (0.25/0.5/0.75/1.25 or tuned)": [f"{L}|a={a}" for a in (0.25, 0.5, 0.75, 1.25)],
          "time switch base->LoRA (0.2/0.4/0.6 or tuned)": [f"tsw:{L}|tau={t}" for t in (0.2, 0.4, 0.6)],
          "time switch LoRA->base (0.2/0.4/0.6 or tuned)": [f"tsw:{L}|tau={t},rev=1" for t in (0.2, 0.4, 0.6)],
          "particle guidance (0.02/0.05 or tuned)": [f"{L}|pg=0.02", f"{L}|pg=0.05"],
          "CADS (0.1 or tuned)": [f"{L}|cads=0.1"], "interval guidance (or tuned)": [f"{L}|ig=0.2-0.8"],
          "CFG scale (3/7 or tuned)": [f"{L}|cfg=3", f"{L}|cfg=7"], "SDE noise (eta 0.8 or tuned)": [f"{L}|eta=0.8"],
          "prompt rewrites, any LoRA strength (or tuned)": [m for m in MENU1 if m.startswith("pv1-")],
          "any single setting (1x) = best single setting (1x)": [m for m in MENU1 if m != L]}
    return {k_: [m for m in v if m in MENU1] + [L] for k_, v in gr.items()}


def run(k, sel, ev, FIX, GROUPS):
    tA = acc1[L][sel].mean() - 0.02
    fam = {"MOSAIC (1x NFE)": fam_points(MENU1, k, sel)}
    if SEL:
        fam["MOSAIC (final)"] = fam_points(MENUF, k, sel)
    out = {}
    for v, t in (("u", 0.0), ("a", tA)):
        for nm, F in fam.items():
            j = rule_choose(F, sel, t)
            c, a, (mm, b) = F[j]
            lay = gen_cov(mm, b, k, layout) if not any(x in SEL for x, bi in zip(mm, b) if bi) else None
            out[(v, nm)] = dict(cov=float(c[ev].mean()), acc=float(a[ev].mean()), nfe=nfe_of(mm, b, k), feas=True,
                                lay=None if lay is None else float(lay[ev].mean()), ch=(mm, b), cov_vec=c)
        for nm, it in FIX.items():
            out[(v, nm)] = dict(cov=float(it["cov"][ev].mean()), acc=float(it["acc"][ev].mean()), nfe=it["nfe"],
                                feas=bool(it["acc"][sel].mean() >= t - 1e-12), lay=float(it["lay"][ev].mean()), ch=nm, cov_vec=it["cov"])
        for gname, members in GROUPS.items():
            pts = [(FIX[m]["cov"], FIX[m]["acc"], m) for m in members]
            j = rule_choose(pts, sel, t)
            if j is None:
                continue
            m = pts[j][2]
            it = FIX[m]
            out[(v, gname)] = dict(cov=float(it["cov"][ev].mean()), acc=float(it["acc"][ev].mean()), nfe=it["nfe"], feas=True,
                                   lay=float(it["lay"][ev].mean()), ch=m, cov_vec=it["cov"])
    return out


def main():
    res = dict(L=L, family=FAMILY, bench=BENCH, P=P, n_menu=n, ids=ids, menu1=MENU1, selection=SEL, pv=PV, per_k={})
    for k in KS:
        FIX = {}
        for m in MENU1:
            FIX[m] = dict(cov=cov_pp([m], (k,), k), acc=acc_pp([m], (k,), k), nfe=1.0, lay=gen_cov([m], (k,), k, layout),
                          kind="setting")
            chk = gen_cov([m], (k,), k, ident)
            assert np.allclose(chk, FIX[m]["cov"]), m   # generic pooled-key coverage == the paper's tables
        BON, poolinfo = bon_items(k)
        FIX.update(BON)
        groups = knob_groups()
        bon_groups = {}
        for meth in ("bon-filter", "bon-nov"):
            mem = [nm for nm, it in BON.items() if it["method"] == meth and it["pool"] == L]
            if mem:
                bon_groups[f"{meth} tuned, N chosen on selection half"] = mem
            mem = [nm for nm, it in BON.items() if it["method"] == meth]
            if mem:
                bon_groups[f"{meth}, any pool and N chosen on selection half"] = mem
        GROUPS = dict(groups)
        for gname, mem in bon_groups.items():
            GROUPS[gname] = mem   # no tuned fallback: pure best-of-N families
        REFS = ["MOSAIC (1x NFE)"] + (["MOSAIC (final)"] if SEL else []) + ([PV] if PV else []) + ["any single setting (1x) = best single setting (1x)"]
        names = list(FIX) + list(GROUPS)
        ALLX = list(dict.fromkeys(REFS + names))
        r0 = np.random.default_rng(1)
        t0 = time.time()
        runs = []
        for _ in range(50):
            perm = r0.permutation(P)
            runs.append(run(k, perm[: P // 2], perm[P // 2:], FIX, GROUPS))
        print(f"[bo] k={k} 50 halvings {time.time() - t0:.0f}s", flush=True)
        rng = np.random.default_rng(0)
        bdelta = {(v, x, r): [] for v in ("u", "a") for x in ALLX for r in REFS if x != r}
        babs = {(v, x): [] for v in ("u", "a") for x in ALLX}
        for bi in range(A.B):
            idx = rng.integers(0, P, P)
            rr = []
            for _ in range(A.H):
                perm = idx[rng.permutation(P)]
                rr.append(run(k, perm[: P // 2], perm[P // 2:], FIX, GROUPS))
            for v in ("u", "a"):
                for x in ALLX:
                    d = [q[(v, x)]["cov"] for q in rr if (v, x) in q]
                    if d:
                        babs[(v, x)].append(np.mean(d))
                    for r in REFS:
                        if x == r:
                            continue
                        d = [q[(v, r)]["cov"] - q[(v, x)]["cov"] for q in rr if (v, x) in q and (v, r) in q]
                        if d:
                            bdelta[(v, x, r)].append(np.mean(d))
            if bi % 50 == 0:
                print(f"[bo] k={k} boot {bi}/{A.B} {time.time() - t0:.0f}s", flush=True)
        rec = {}
        for v in ("u", "a"):
            rows = {}
            for x in ALLX:
                vals = [q[(v, x)] for q in runs if (v, x) in q]
                if not vals:
                    continue
                ch = [str(q["ch"]) if not isinstance(q["ch"], tuple) else ", ".join(f"{m} x{b}" for m, b in zip(*q["ch"]) if b) for q in vals]
                row = dict(cov=float(np.mean([q["cov"] for q in vals])), acc=float(np.mean([q["acc"] for q in vals])),
                           nfe=float(np.mean([q["nfe"] for q in vals])), feasible=float(np.mean([q["feas"] for q in vals])) * len(vals) / len(runs),
                           layout=(float(np.mean([q["lay"] for q in vals])) if all(q["lay"] is not None for q in vals) else None),
                           choice=max(sorted(set(ch)), key=ch.count), n_halvings=len(vals))
                ba = babs[(v, x)]
                row["cov_se"] = float(np.std(ba, ddof=1)) if len(ba) > 1 else None
                row["cov_ci"] = [float(np.quantile(ba, q)) for q in (0.025, 0.975)] if ba else None
                row["delta"] = {}
                for r in REFS:
                    if r == x:
                        continue
                    d = [q[(v, r)]["cov"] - q[(v, x)]["cov"] for q in runs if (v, x) in q and (v, r) in q]
                    bd = bdelta[(v, x, r)]
                    if d and bd:
                        row["delta"][f"{r} - this"] = dict(cov=float(np.mean(d)), se=float(np.std(bd, ddof=1)),
                                                           ci=[float(np.quantile(bd, q)) for q in (0.025, 0.975)], n_boot=len(bd))
                # layout delta vs MOSAIC (1x) (point only)
                dl = [q[(v, "MOSAIC (1x NFE)")]["lay"] - q[(v, x)]["lay"] for q in runs
                      if (v, x) in q and q[(v, x)]["lay"] is not None and q[(v, "MOSAIC (1x NFE)")]["lay"] is not None]
                row["layout_delta_mosaic1x_minus_this"] = float(np.mean(dl)) if dl else None
                if x in FIX:
                    it = FIX[x]
                    row.update({kk: it[kk] for kk in ("pool", "pool_n", "cap", "method", "deployable") if kk in it})
                rows[x] = row
            rec[v] = rows
        res["per_k"][str(k)] = dict(views=rec, pools=poolinfo, target_full_sample=float(acc1[L].mean() - 0.02))
        print(f"[bo] k={k} done {time.time() - t0:.0f}s", flush=True)
    prov.stamp(res, __file__)
    json.dump(res, open(os.path.join(OUT, "baselines.json"), "w"), indent=1, default=float)
    write_md(res)


def fmt_d(row, ref):
    d = row["delta"].get(f"{ref} - this")
    if not d:
        return "--"
    sig = "**" if (d["ci"][0] > 0 or d["ci"][1] < 0) else ""
    return f"{sig}{d['cov']:+.2f} ± {d['se']:.2f} [{d['ci'][0]:+.2f}, {d['ci'][1]:+.2f}]{sig}"


def write_md(res):
    L_ = res["L"]
    lines = [f"# Offline baselines at the accuracy target: {res['bench']}, L = {L_} (P = {res['P']})", "",
             "Protocol of final.json (analysis_final.py head exec'd unchanged): choices on the selection half, evaluated on the other half, "
             "50 halvings; ± = bootstrap SE over prompts, [ ] = 95% paired prompt bootstrap CI (B x H halvings, all choices re-made). "
             "Δ columns = REFERENCE − row (positive = the reference is ahead); bold = CI excludes 0. View a: grid acc >= tuned − 2 pts "
             "on the selection half; 'meets' = share of the 50 selection halves on which the row meets it (fixed rows are reported even when "
             "they miss it: then the contrast is not at matched accuracy). NFE = network evaluations per shown image / 80. "
             "Layout = distinct correct with the colour part of the key removed (choices still under the main definition).", ""]
    for k, R in res["per_k"].items():
        lines += [f"## k = {k}", "", "Pools (seeds per prompt): " + ", ".join(f"{m} n={p['n']}{'' if p['owl'] else ' (no OWL filter verdicts: oracle only)'}"
                                                                               for m, p in R["pools"].items()), ""]
        for v in ("a", "u"):
            rows = R["views"][v]
            refs = [r for r in ("MOSAIC (1x NFE)", "MOSAIC (final)", res["pv"]) if r in rows]
            lines += [f"### view {v}" + (" (accuracy target)" if v == "a" else " (no constraint)"), "",
                      "| row | distinct correct ± SE | grid acc | layout-only | NFE | meets | " + " | ".join(f"Δ {r} − row" for r in refs) + " | modal choice |",
                      "|---" * (6 + len(refs) + 1) + "|"]
            for x, row in rows.items():
                cells = [x, f"{row['cov']:.2f} ± {row['cov_se']:.2f}" if row["cov_se"] is not None else f"{row['cov']:.2f}",
                         f"{100 * row['acc']:.1f}%", f"{row['layout']:.2f}" if row["layout"] is not None else "--", f"{row['nfe']:.2f}x",
                         f"{100 * row['feasible']:.0f}%"] + [fmt_d(row, r) if r != x else "--" for r in refs] + [row["choice"].replace(L_, "L")]
                lines.append("| " + " | ".join(cells) + " |")
            lines.append("")
    open(os.path.join(OUT, "baselines.md"), "w").write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
