"""Teaser right panel: the accuracy-variety plane at k = 8 (CPU, mosaic env). Workstream A, author-approved reframe 2026-10-28.

python scripts/analysis_teaser_plane.py [--k 8] [--min_base 8]      -> MOSAIC/figures/teaser_plane.json

Prompt set: GenEval150 prompts on which the base has >= min_base correct images among its extra seeds (results/sd35m/base/geneval150_e2;
j < 64 when complete, else j < 32), so the base's correct-image distribution is estimated exactly up to k images (variety-debt set).
  ideal line   the base's correct-image distribution tilted to accuracy level lambda (KL-tilt optimum, T1: p(x) = lam p_B / (1 + p_B (lam-1)),
               pi(.|correct) = pi_B(.|correct)); y = E_{N~Bin(k,p(x))} D^B_N(x) (hypergeometric, base seeds), x = mean p(x); lam swept 1 .. 1e4.
  ideal@tuned  same with p(x) = the tuned model's per-prompt accuracy (debt definition, results/debt/REPORT.md).
  LoRA-strength paths  alpha 0 (base, n = 16) .. 1.25: full-sample accuracy and distinct correct images at k (descriptive, n = 16 pools).
  held-out points (shared rule, same prompt set): results/e2/geneval200__<L>/final_r8.json (analysis_final.py --restrict_base_k 8).
95% CIs: paired prompt bootstrap (B = 1000) for the path points, the ideal and the debt.
"""
import argparse
import json
import os
import sys
from math import comb

import numpy as np
from scipy.stats import binom

ap = argparse.ArgumentParser()
ap.add_argument("--k", type=int, default=8)
ap.add_argument("--min_base", type=int, default=8)
ap.add_argument("--B", type=int, default=1000)
a_ = ap.parse_args()
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
sys.path.insert(0, HERE)
import analysis_provenance as prov  # noqa: E402
from mosaic import modes as md  # noqa: E402
from mosaic.io import load_prompts, read_jsonl  # noqa: E402
from mosaic.paths import RESULTS, ROOT, run_dir  # noqa: E402

k = a_.k
src = open(os.path.join(HERE, "analysis_portfolio.py")).read().split("res = dict(family=FAMILY, bench=args.bench")[0]


def head(L):
    a0 = list(sys.argv)
    sys.argv = ["analysis_portfolio.py", "--skip_ablation", "--L", L, "--ks", str(k)]
    g = {"__file__": os.path.join(HERE, "analysis_portfolio.py"), "__name__": "portfolio_lib"}
    exec(compile(src, "analysis_portfolio.py(head)", "exec"), g)
    sys.argv = a0
    return g


def D(c, j):
    N = int(np.sum(c))
    j = min(j, N)
    return 0.0 if j <= 0 else float(sum(1 - comb(N - ci, j) / comb(N, j) for ci in c if ci))


def cov(c, n, kk):
    return float(sum(1 - comb(n - ci, kk) / comb(n, kk) for ci in c if ci))


def ideal_pp(cB, p):
    return np.array([sum(binom.pmf(j, k, pp) * D(c, j) for j in range(k + 1)) for c, pp in zip(cB, p)])


def ci(x):
    r = np.random.default_rng(0)
    x = np.asarray(x, float)
    b = [x[r.integers(0, len(x), len(x))].mean() for _ in range(a_.B)]
    return [float(np.quantile(b, 0.025)), float(np.quantile(b, 0.975))]


def se(x):   # bootstrap SE with the same draws as ci(x)
    r = np.random.default_rng(0)
    x = np.asarray(x, float)
    b = [x[r.integers(0, len(x), len(x))].mean() for _ in range(a_.B)]
    return float(np.std(b, ddof=1))


meta = {p["id"]: p for p in load_prompts("geneval200")}
ext = {(r["id"], r["j"]): r for r in read_jsonl(os.path.join(run_dir("sd35m", "base", "geneval150_e2"), "scores_geneval.jsonl"))}
out = dict(k=k, min_base=a_.min_base, paths={})
for L in ("geneval_nokl", "geneval_kl"):
    g = head(L)
    ids, cnts, cor, n = g["ids"], g["cnts"], g["cor"], g["n"]
    nb = next(x for x in (64, 32, 16) if all((pid, j) in ext for pid in ids for j in range(x)))
    cB, pB = [], []
    for pid in ids:
        keys = [md.geneval_mode_key(meta[pid], ext[(pid, j)]) for j in range(nb)]
        lut = {}
        lab = [lut.setdefault(kk, len(lut)) for kk in keys if kk is not None]
        cB.append(np.bincount(lab, minlength=len(lut)) if lab else np.zeros(0, int))
        pB.append(np.mean([bool(ext[(pid, j)]["correct"]) for j in range(nb)]))
    cB, pB = cB, np.array(pB)
    SUB = np.array([i for i in range(len(ids)) if np.sum(cB[i]) >= a_.min_base])
    cBs, pBs = [cB[i] for i in SUB], pB[SUB]
    rec = dict(P=len(ids), P_sub=len(SUB), base_seeds=nb, ids_sub=[ids[i] for i in SUB])
    if L == "geneval_nokl":   # the ideal line depends only on the base
        line = []
        for lam in np.concatenate([[1.0], np.logspace(0.02, 4, 40)]):
            p = lam * pBs / (1 + pBs * (lam - 1))
            line.append(dict(lam=float(lam), acc=float(p.mean()), cov=float(ideal_pp(cBs, p).mean())))
        out["ideal_line"] = line
        out["base_seeds"], out["P_sub"], out["ids_sub"] = nb, len(SUB), rec["ids_sub"]
    path = {}
    for a in (0.0, 0.25, 0.5, 0.75, 1.0, 1.25):
        m = g["Bm"] if a == 0 else (L if a == 1.0 else f"{L}|a={a}")
        if m not in cnts:
            continue
        c = np.array([cov(cnts[m][i], n, k) for i in SUB])
        acc = cor[m][SUB].mean(1)
        path[str(a)] = dict(acc=float(acc.mean()), acc_ci=ci(acc), cov=float(c.mean()), cov_ci=ci(c))
    rec["alpha_path"] = path
    pT = cor[L][SUB].mean(1)
    idl = ideal_pp(cBs, pT)
    tun = np.array([cov(cnts[L][i], n, k) for i in SUB])
    rec["ideal_at_tuned"] = dict(acc=float(pT.mean()), cov=float(idl.mean()), cov_ci=ci(idl), debt=float((idl - tun).mean()),
                                 debt_ci=ci(idl - tun), debt_se=se(idl - tun), tuned=float(tun.mean()), debt_pct=float(100 * (idl - tun).mean() / idl.mean()))
    F = os.path.join(RESULTS, "e2", f"geneval200__{L}", "final_r8.json")
    if os.path.exists(F):
        Fd = json.load(open(F))
        assert Fd["subset"]["ids"] == rec["ids_sub"], "final_r8 prompt set differs"
        rec["heldout"] = {v: Fd["per_k"][str(k)][v]["points"] for v in ("u", "a")}
        rec["heldout_contrasts"] = {v: Fd["per_k"][str(k)][v]["contrasts"] for v in ("u", "a")}
        rec["heldout_code_sha"] = Fd.get("code_sha")
    out["paths"][L] = rec
    print(f"[plane] {L}: P_sub {len(SUB)}/{len(ids)} (base >= {a_.min_base} of {nb}); ideal@tuned {rec['ideal_at_tuned']}", flush=True)
prov.stamp(out, __file__)
json.dump(out, open(os.path.join(ROOT, "MOSAIC", "figures", "teaser_plane.json"), "w"), indent=1)
print("[plane] wrote MOSAIC/figures/teaser_plane.json")
