"""Analysis of one (family, bench, S, C) pair: pass@k, best / held-out split, oracle, coverage, scheduler.

python -m mosaic.analyze --family sd35m --bench geneval200 --S geneval_kl --C base --score geneval \
       [--third tsw:geneval_kl|s=8] [--out results/pilot/geneval200__geneval_kl] [--emb dinov2]

Reads results/<family>/<member>/<bench>/{scores_<score>.jsonl, emb_<emb>.npz, scores_quality.jsonl}.
Writes <out>/summary.json, <out>/table.md, <out>/passk.png, <out>/coverage.png.
Only prompts with the same n images for every member are used; images are paired by index j.
"""
from __future__ import annotations

import argparse
import json
import os
from collections import defaultdict

import numpy as np

from . import coverage as cv
from . import passk as pk
from . import schedule as sch
from .embed import load_emb
from .io import load_prompts, read_jsonl
from .paths import RESULTS, run_dir
from .tags import member_tag


# ------------------------------------------------------------------ loading
def load_scores(family, member, bench, score, tag=""):
    p = os.path.join(run_dir(family, member_tag(member), bench, tag), f"scores_{score}.jsonl")
    rows = read_jsonl(p) if os.path.exists(p) else []
    d = {}
    for r in rows:
        d[(r["id"], r["j"])] = r
    return d


def load_quality(family, member, bench, tag=""):
    p = os.path.join(run_dir(family, member_tag(member), bench, tag), "scores_quality.jsonl")
    return {(r["id"], r["j"]): r for r in read_jsonl(p)} if os.path.exists(p) else {}


def align(score_maps, n=None):
    """-> ids, js (common index set), per member list of row-lists [P][n]."""
    per = []
    for d in score_maps:
        g = defaultdict(dict)
        for (i, j), r in d.items():
            g[i][j] = r
        per.append(g)
    ids = sorted(set.intersection(*[set(g) for g in per]))
    out_ids, js_by = [], {}
    for i in ids:
        common = sorted(set.intersection(*[set(g[i]) for g in per]))
        if n:
            common = common[:n]
        js_by[i] = common
    nmin = n or (min(len(v) for v in js_by.values()) if js_by else 0)
    for i in ids:
        if len(js_by[i]) >= nmin:
            out_ids.append(i)
            js_by[i] = js_by[i][:nmin]
    rows = [[[g[i][j] for j in js_by[i]] for i in out_ids] for g in per]
    return out_ids, js_by, rows, nmin


# ------------------------------------------------------------------ best-of-N by reward
def best_of_n(cor, rew, N):
    """Exact expected correctness of the top-reward image among a random N-subset of the n images."""
    from scipy.special import comb
    cor = np.asarray(cor, float); rew = np.asarray(rew, float)
    n = len(cor)
    order = np.argsort(rew, kind="stable")
    lower = np.empty(n); lower[order] = np.arange(n)
    w = comb(lower, N - 1) / comb(n, N)
    return float((w * cor).sum())


# ------------------------------------------------------------------ main analysis
def analyze(family, bench, S, C, score, third=None, emb="dinov2", tau=None, n=None, tag="",
            R=200, n_rep=50):
    members = [S, C] + ([third] if third else [])
    smaps = [load_scores(family, m, bench, score, tag) for m in members]
    for m, d in zip(members, smaps):
        if not d:
            raise SystemExit(f"no scores_{score} for {family}/{m}/{bench}")
    ids, js_by, rows, n = align(smaps, n)
    P = len(ids)
    cor = [np.array([[bool(r["correct"]) for r in rr] for rr in mm]) for mm in rows]   # each (P, n)
    cnt = [c.sum(1) for c in cor]
    K = [k for k in pk.dyadic(n)]
    res = dict(family=family, bench=bench, S=S, C=C, third=third, score=score, n=n, P=P, K=K)

    # ---- pass@k, splits, oracle
    tab = {}
    for k in K:
        pS = float(pk.pass_at_k(n, cnt[0], k).mean()); pC = float(pk.pass_at_k(n, cnt[1], k).mean())
        best, a = pk.best_split(n, cnt[0], n, cnt[1], k)
        ho = pk.heldout_split(n, cnt[0], n, cnt[1], k, n_rep=n_rep)
        orc = pk.oracle_best_of_two(n, cnt[0], n, cnt[1], k)
        cf = pk.crossfit_oracle(cor[0], cor[1], k) if k <= n // 2 else None
        curve = pk.portfolio_curve(n, cnt[0], n, cnt[1], k)
        # bootstrap CI of in-sample gain of the best split over the best endpoint
        def stat(idx, k=k, a=a):
            v = pk.portfolio_pass(n, cnt[0][idx], a, n, cnt[1][idx], k - a).mean()
            return v - max(pk.pass_at_k(n, cnt[0][idx], k).mean(), pk.pass_at_k(n, cnt[1][idx], k).mean())
        ci = pk.bootstrap_ci(stat, P, n_boot=500)
        row = dict(pass_S=pS, pass_C=pC, best=best, a_best=a, f_best=a / k, gain_insample=best - max(pS, pC),
                   gain_insample_ci=ci, heldout_gain=ho["gain"], heldout_gain_sd=ho["gain_sd"],
                   heldout_value=ho["value"], oracle_endpoint=orc, oracle_crossfit=cf, curve=curve.tolist())
        if third:
            v3, bud = pk.best_split_multi([n, n, n], cnt, k)
            row.update(pass_T=float(pk.pass_at_k(n, cnt[2], k).mean()), best3=v3, bud3=list(bud),
                       frac_T_beats_both=float(np.mean((pk.pass_at_k(n, cnt[2], k) > pk.pass_at_k(n, cnt[0], k) + 1e-9) &
                                                       (pk.pass_at_k(n, cnt[2], k) > pk.pass_at_k(n, cnt[1], k) + 1e-9))))
        tab[k] = row
    res["passk"] = tab
    ks_fit = [k for k in K if k >= 2]
    if len(ks_fit) >= 2:
        res["finf_c"] = pk.fit_finf_c(ks_fit, [tab[k]["f_best"] for k in ks_fit])
    # per category
    tags = [rows[0][i][0].get("tag", "all") for i in range(P)]
    cats = {}
    for t in sorted(set(tags)):
        idx = np.array([x == t for x in tags])
        cats[t] = {}
        for k in K:
            best, a = pk.best_split(n, cnt[0][idx], n, cnt[1][idx], k)
            cats[t][k] = dict(P=int(idx.sum()), pass_S=float(pk.pass_at_k(n, cnt[0][idx], k).mean()),
                              pass_C=float(pk.pass_at_k(n, cnt[1][idx], k).mean()), best=best, a_best=a)
    res["per_category"] = cats

    # ---- diversity + coverage (mode protocol v1, configs/modes.yaml)
    from . import modes as md
    res["modes_sha256"] = md.modes_hash()
    tau = tau if tau is not None else md.load_tau(bench)
    res["tau"] = tau
    embs = [load_emb(family, m, bench, emb, tag) for m in members[:2]]
    E = None
    if all(e is not None for e in embs):
        E = [np.stack([[e[(i, j)] for j in js_by[i]] for i in ids]) for e in embs]   # (P, n, d)
        res["mean_pairwise_cos_dist"] = {m: float(np.mean([1 - (x @ x.T)[np.triu_indices(n, 1)].mean() for x in Em]))
                                         for m, Em in zip(members[:2], E)}
        res["vendi_correct"] = {}
        for k in [k for k in K if k in (4, 8, 16)]:
            res["vendi_correct"][k] = {
                lab: float(np.mean([cv.vendi_correct_grid(E[0][i], cor[0][i], E[1][i], cor[1][i], a, k - a, R=50, seed=i)
                                    for i in range(P)]))
                for lab, a in (("S", k), ("C", 0), ("even", k // 2))}
    meta = {p["id"]: p for p in load_prompts(bench)}
    # correct-mode labels per prompt, for each mode definition available
    defs = {}
    if score == "geneval":
        defs["modes_v1_nobg"] = (lambda i, m, r: md.geneval_mode_key(meta[ids[i]], r), False)
    elif score == "ocr":
        if E is not None and tau is not None:
            defs["modes_v1"] = (lambda i, m, r: md.ocr_mode_key(r), True)
        defs["modes_v1_noDINO"] = (lambda i, m, r: md.ocr_mode_key(r), False)
    if E is not None and tau is not None:
        defs["dino_only"] = (lambda i, m, r: ("c" if r["correct"] else None), True)
    cov_all = {}
    for name, (keyf, use_emb) in defs.items():
        prom = []
        for i in range(P):
            keys = {m: [keyf(i, m, r) for r in rows[mi][i]] for mi, m in enumerate(members[:2])}
            lab = md.mode_labels(keys, {S: E[0][i], C: E[1][i]} if use_emb else None, tau)
            M = int(max(lab[S].max(initial=-1), lab[C].max(initial=-1)) + 1)
            prom.append(dict(id=ids[i], nS=n, nC=n, cntS=cv.mode_counts(lab[S], M), cntC=cv.mode_counts(lab[C], M), n_modes=M))
        cov_all[name] = {}
        nm = np.array([p["n_modes"] for p in prom], float)
        for k in K:
            T = cv.coverage_table(prom, k)
            mean = T.mean(0)
            frac = (T / np.maximum(nm, 1)[:, None]).mean(0)
            ho = cv.heldout_from_table(T, n_rep=n_rep)
            cov_all[name][k] = dict(cov_S=float(mean[k]), cov_C=float(mean[0]), best=float(mean.max()),
                                    a_best=int(mean.argmax()), frac_S=float(frac[k]), frac_C=float(frac[0]),
                                    frac_best=float(frac.max()), heldout_gain=ho["gain"], heldout_value=ho["value"],
                                    rel_gain_heldout=ho["gain"] / max(mean[k], mean[0], 1e-9), n_modes=float(nm.mean()))
    res["coverage"] = cov_all

    # ---- scheduler replay on label-free signatures (OCR string / scene signature / DINOv2 clusters)
    sigs = {}
    key = "sig" if score == "geneval" else "key"
    if key in rows[0][0][0]:
        sigs[key] = [{m: [r[key] for r in rows[mi][i]] for mi, m in enumerate(members[:2])} for i in range(P)]
    if E is not None and tau is not None:
        sigs["dino"] = None
    main_modes = next((x for x in ("modes_v1", "modes_v1_nobg", "dino_only") if x in defs), None)
    main_labels = []
    if main_modes:
        keyf, use_emb = defs[main_modes]
        for i in range(P):
            keys = {m: [keyf(i, m, r) for r in rows[mi][i]] for mi, m in enumerate(members[:2])}
            main_labels.append(md.mode_labels(keys, {S: E[0][i], C: E[1][i]} if use_emb else None, tau))
    if main_modes and any(k >= 4 for k in K):
        keyf, use_emb = defs[main_modes]
        res["scheduler"] = {}
        Ks = [k for k in K if k >= 4]
        for sname in sigs:
            sp = []
            for i in range(P):
                if sname == "dino":
                    la = md.mode_labels({S: ["a"] * n, C: ["a"] * n}, {S: E[0][i], C: E[1][i]}, tau)
                else:
                    la = md.mode_labels(sigs[sname][i])
                lc = main_labels[i]
                sp.append((dict(cid=la[S], cor=cor[0][i], mode=lc[S]), dict(cid=la[C], cor=cor[1][i], mode=lc[C])))
            rep = sch.replay(sp, Ks, bsz=4, R=R)
            res["scheduler"][sname] = dict(K=Ks, modes=main_modes,
                                           rules={r: {kk: v.tolist() for kk, v in d.items()} for r, d in rep.items()})

    # ---- quality + best-of-N
    qs = [load_quality(family, m, bench, tag) for m in members[:2]]
    if all(qs):
        res["quality"], res["best_of_n"] = {}, {}
        for m, q in zip(members[:2], qs):
            ok = all((i, j) in q for i in ids for j in js_by[i])
            if not ok:
                continue
            res["quality"][m] = {name: float(np.mean([q[(i, j)][name] for i in ids for j in js_by[i]]))
                                 for name in ("pickscore", "imagereward", "hpsv21") if name in q[(ids[0], js_by[ids[0]][0])]}
            c = cor[members.index(m)]
            res["best_of_n"][m] = {}
            for name in ("imagereward", "pickscore"):
                if name not in q[(ids[0], js_by[ids[0]][0])]:
                    continue
                res["best_of_n"][m][name] = {N: float(np.mean([best_of_n(c[ii], [q[(i, j)][name] for j in js_by[i]], N)
                                                               for ii, i in enumerate(ids)])) for N in K}
            # grids of k shown images selected from N >= k by reward (top-k) or reward + DINOv2 diversity
            if main_labels and "imagereward" in q[(ids[0], js_by[ids[0]][0])]:
                from .selection import best_of_n_grid
                mi = members.index(m)
                res.setdefault("bon_grid", {})[m] = {}
                for k in [k for k in K if k <= 8]:
                    for mult in (2, 4):
                        N = mult * k
                        if N > n:
                            continue
                        for mode in ("topk", "diverse"):
                            if mode == "diverse" and (E is None or tau is None):
                                continue
                            vals = [best_of_n_grid(c[ii], [q[(i, j)]["imagereward"] for j in js_by[i]], main_labels[ii][m], k, N,
                                                   mode=mode, emb=E[mi][ii] if E is not None else None, tau=tau or 0.2, R=100, seed=ii)
                                    for ii, i in enumerate(ids)]
                            res["bon_grid"][m][f"k{k}_N{N}_{mode}"] = dict(k=k, N=N, mode=mode, succ=float(np.mean([v[0] for v in vals])),
                                                                         cov=float(np.mean([v[1] for v in vals])), modes=main_modes)
    return res


# ------------------------------------------------------------------ reporting
def to_markdown(res):
    L = [f"## {res['family']} / {res['bench']}: S = {res['S']}, C = {res['C']}  (P = {res['P']}, n = {res['n']})", ""]
    L.append("| k | pass S | pass C | best split (a) | in-sample gain [95% CI] | held-out gain ± sd | oracle (endpoint) | oracle (cross-fit) |")
    L.append("|---|---|---|---|---|---|---|---|")
    for k, r in res["passk"].items():
        cf = f"{r['oracle_crossfit']:.3f}" if r["oracle_crossfit"] is not None else "-"
        L.append(f"| {k} | {r['pass_S']:.3f} | {r['pass_C']:.3f} | {r['best']:.3f} ({r['a_best']}) | "
                 f"{100 * r['gain_insample']:+.2f} [{100 * r['gain_insample_ci'][0]:+.2f}, {100 * r['gain_insample_ci'][1]:+.2f}] | "
                 f"{100 * r['heldout_gain']:+.2f} ± {100 * r['heldout_gain_sd']:.2f} | {r['oracle_endpoint']:.3f} | {cf} |")
    if "finf_c" in res:
        L += ["", f"f*(k) fit: f_inf = {res['finf_c'][0]:.3f}, c = {res['finf_c'][1]:.3f}"]
    if res.get("third"):
        L += ["", f"third member {res['third']}:", "", "| k | pass T | best 3-split (a,b,c) | frac prompts T beats both |", "|---|---|---|---|"]
        for k, r in res["passk"].items():
            L.append(f"| {k} | {r['pass_T']:.3f} | {r['best3']:.3f} {tuple(r['bud3'])} | {r['frac_T_beats_both']:.3f} |")
    L += ["", "Per category (pass S / pass C / best split (a)) at k = 1, 4, 16:", ""]
    L.append("| category | P | k=1 | k=4 | k=16 |"); L.append("|---|---|---|---|---|")
    for t, d in res["per_category"].items():
        cells = []
        for k in (1, 4, 16):
            if k in d:
                r = d[k]; cells.append(f"{r['pass_S']:.2f} / {r['pass_C']:.2f} / {r['best']:.2f} ({r['a_best']})")
            else:
                cells.append("-")
        L.append(f"| {t} | {d[1]['P']} | " + " | ".join(cells) + " |")
    if "mean_pairwise_cos_dist" in res:
        L += ["", "Mean pairwise DINOv2 cosine distance: " + ", ".join(f"{m}: {v:.3f}" for m, v in res["mean_pairwise_cos_dist"].items())]
    if res.get("vendi_correct"):
        L += ["", "Vendi score of the correct images in a random grid (DINOv2): " + "; ".join(
            f"k={k}: S {v['S']:.2f}, C {v['C']:.2f}, even split {v['even']:.2f}" for k, v in res["vendi_correct"].items())]
    L += ["", f"Mode protocol sha256 {res.get('modes_sha256', '?')[:12]}, DINOv2 tau = {res.get('tau')}"]
    for name, d in res.get("coverage", {}).items():
        L += ["", f"Correct-mode coverage, {name} (mean modes per prompt in the pooled set: {list(d.values())[0]['n_modes']:.1f}):", ""]
        L.append("| k | cov S | cov C | best (a) | % modes S / C / best | held-out gain (rel.) |"); L.append("|---|---|---|---|---|---|")
        for k, r in d.items():
            L.append(f"| {k} | {r['cov_S']:.2f} | {r['cov_C']:.2f} | {r['best']:.2f} ({r['a_best']}) | "
                     f"{100 * r['frac_S']:.0f} / {100 * r['frac_C']:.0f} / {100 * r['frac_best']:.0f} | "
                     f"{r['heldout_gain']:+.3f} ({100 * r['rel_gain_heldout']:+.1f}%) |")
    for sname, d in res.get("scheduler", {}).items():
        L += ["", f"Scheduler replay (novelty on {sname}; coverage in {d['modes']}; blocks of 4; success / coverage / frac S):", ""]
        L.append("| rule | " + " | ".join(f"k={k}" for k in d["K"]) + " |"); L.append("|---|" + "---|" * len(d["K"]))
        for r, v in d["rules"].items():
            L.append(f"| {r} | " + " | ".join(f"{s:.3f} / {c:.2f} / {f:.2f}" for s, c, f in zip(v["succ"], v["cov"], v["fracS"])) + " |")
        L.append("| best fixed split (pass) | " + " | ".join(f"{res['passk'][k]['best']:.3f}" for k in d["K"]) + " |")
    if res.get("best_of_n"):
        L += ["", "Best-of-N by reward (expected correctness of the top-reward image among N):", ""]
        for m, dd in res["best_of_n"].items():
            for name, v in dd.items():
                L.append(f"- {m} / {name}: " + ", ".join(f"N={N}: {x:.3f}" for N, x in v.items()))
        for m, d in res.get("bon_grid", {}).items():
            L += ["", f"Best-of-N grids for {m} (ImageReward; success / correct modes covered):", ""]
            L.append("| k | N | top-k | diverse top-k |"); L.append("|---|---|---|---|")
            for key, v in d.items():
                if v["mode"] == "topk":
                    dv = d.get(key.replace("topk", "diverse"))
                    L.append(f"| {v['k']} | {v['N']} | {v['succ']:.3f} / {v['cov']:.2f} | " + (f"{dv['succ']:.3f} / {dv['cov']:.2f}" if dv else "-") + " |")
        L += ["", "Mean quality: " + "; ".join(f"{m}: " + ", ".join(f"{k}={v:.3f}" for k, v in q.items()) for m, q in res["quality"].items())]
    return "\n".join(L) + "\n"


def plot(res, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    K = res["K"]; t = res["passk"]
    fig, ax = plt.subplots(1, 3, figsize=(13, 3.6))
    ax[0].plot(K, [t[k]["pass_S"] for k in K], "o-", label=f"S: {res['S']}")
    ax[0].plot(K, [t[k]["pass_C"] for k in K], "s-", label=f"C: {res['C']}")
    ax[0].plot(K, [t[k]["best"] for k in K], "^-", label="best split")
    ax[0].plot(K, [t[k]["heldout_value"] for k in K], "v--", label="held-out split")
    ax[0].plot(K, [t[k]["oracle_endpoint"] for k in K], ":", c="gray", label="oracle")
    ax[0].set_xscale("log", base=2); ax[0].set_xlabel("k"); ax[0].set_ylabel("pass@k"); ax[0].legend(fontsize=7)
    ax[1].plot(K, [t[k]["f_best"] for k in K], "o-"); ax[1].set_xscale("log", base=2)
    ax[1].set_ylim(-0.05, 1.05); ax[1].set_xlabel("k"); ax[1].set_ylabel("f*(k) (share from S)")
    if res.get("coverage"):
        name = sorted(res["coverage"])[0] if "modes_v1" not in res["coverage"] else "modes_v1"
        c = res["coverage"][name]; thr = name
        ax[2].plot(K, [c[k]["cov_S"] for k in K], "o-", label="S"); ax[2].plot(K, [c[k]["cov_C"] for k in K], "s-", label="C")
        ax[2].plot(K, [c[k]["best"] for k in K], "^-", label="best split")
        ax[2].set_xscale("log", base=2); ax[2].set_xlabel("k"); ax[2].set_ylabel(f"correct modes covered ({thr})")
        ax[2].legend(fontsize=7)
    fig.suptitle(f"{res['family']} {res['bench']}")
    fig.tight_layout(); fig.savefig(os.path.join(out, "passk.png"), dpi=130); plt.close(fig)


def _jsonable(o):
    if isinstance(o, dict):
        return {str(k): _jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_jsonable(v) for v in o]
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    return o


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--family", required=True)
    ap.add_argument("--bench", required=True)
    ap.add_argument("--S", required=True)
    ap.add_argument("--C", default="base")
    ap.add_argument("--third", default=None)
    ap.add_argument("--score", required=True, choices=["geneval", "ocr", "vqa_soft_tifa", "vqascore"])
    ap.add_argument("--emb", default="dinov2")
    ap.add_argument("--tau", type=float, default=None, help="DINOv2 threshold (default: configs/modes_calibrated.json)")
    ap.add_argument("--n", type=int, default=None)
    ap.add_argument("--tag", default="")
    ap.add_argument("--out", default=None)
    args = ap.parse_args(argv)
    res = analyze(args.family, args.bench, args.S, args.C, args.score, third=args.third, emb=args.emb,
                  tau=args.tau, n=args.n, tag=args.tag)
    out = args.out or os.path.join(RESULTS, "analysis", f"{args.family}__{args.bench}__{member_tag(args.S)}__vs__{member_tag(args.C)}")
    os.makedirs(out, exist_ok=True)
    json.dump(_jsonable(res), open(os.path.join(out, "summary.json"), "w"), indent=1)
    md = to_markdown(res)
    open(os.path.join(out, "table.md"), "w").write(md)
    plot(res, out)
    print(md)


if __name__ == "__main__":
    main()
