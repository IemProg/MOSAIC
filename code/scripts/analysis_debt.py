"""Variety debt, dose-response along the LoRA strength, the turn-down rule and MOSAIC's share of debt repaid (CPU, mosaic env).
Workstream A, lead request 2026-10-28 (IDEAS_v1.md E1/E2/M-a). Definitions (IDEAS_v1.md T3; to be aligned with results/ideas/THEORY_tilt.md):

  D^X_j(x)   variety among j correct images of model X: expected number of distinct modes among j images drawn without replacement from
             X's correct images of prompt x (hypergeometric, unbiased for j <= N_X(x) = number of correct pool images).
  ideal_k(x) = E_{N ~ Bin(k, p_T(x))} [ D^B_N(x) ]: distinct correct images of a grid of k drawn from the base's correct-image
             distribution, scaled to the tuned model's per-prompt accuracy p_T(x) (the KL-tilt optimum keeps pi_B(.|correct), T1).
             Where N_B(x) < j, D^B_{N_B(x)} is used (CONSERVATIVE: underestimates the ideal, hence the debt).
  tuned_k(x) = coverage@k of the tuned model (unbiased);  debt_k = ideal_k - tuned_k;  debt% = debt / ideal.
  Two prompt sets: ALL prompts (conservative estimator) and RESTRICTED = prompts with N_B(x) >= k (exact; count reported).
Mode keys pooled over base and tuned per prompt (the pair's main definition: GenEval layout x colour, OCR keys + DINOv2, preference
VLM attributes). Judges: the pair's verifier (GenEval detector / OCR / Soft-TIFA for preference pairs) and, for GenEval pairs, the held-out
Soft-TIFA judge (same v1 keys, correctness by Soft-TIFA). 95% CIs: paired prompt bootstrap (B = 1000).

python scripts/analysis_debt.py [--B 1000] [--nC auto]     -> results/debt/{debt.json, alpha.json, REPORT.md}
--nC auto: base pools with more seeds (results/sd35m/base/geneval150_e2, j < 64 when WS-B's cv-b-xseedpost-ge lands) are used for the
ideal of the GenEval detector pairs; otherwise j < 16 (as the audit).
"""
import argparse
import json
import os
import sys
from math import comb

import numpy as np
from scipy.stats import binom

ap = argparse.ArgumentParser()
ap.add_argument("--B", type=int, default=1000)
ap.add_argument("--nC", default="auto")
ap.add_argument("--ks", default="4,8,16")
ap.add_argument("--with_se", action="store_true", help="append the bootstrap SE (same draws) as a 3rd element of every CI list")
ap.add_argument("--out", default="", help="output dir (default results/debt); e.g. results/debt/leaderboard_1104 so the paper inputs are not touched")
a_ = ap.parse_args()
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
sys.path.insert(0, HERE)
import analysis_provenance as prov  # noqa: E402
from mosaic import analyze  # noqa: E402
from mosaic import modes as md  # noqa: E402
from mosaic.backbones import audit as A  # noqa: E402
from mosaic.backbones import vlm_attrs as va  # noqa: E402
from mosaic.io import load_prompts, read_jsonl  # noqa: E402
from mosaic.paths import RESULTS, run_dir  # noqa: E402

KS = [int(x) for x in a_.ks.split(",")]
OUT = os.path.abspath(a_.out) if a_.out else os.path.join(RESULTS, "debt")
os.makedirs(OUT, exist_ok=True)
os.makedirs(OUT, exist_ok=True)
rng0 = np.random.default_rng(0)


# ------------------------------------------------------------------ estimators
def D(c, j):
    """expected distinct modes among j draws w/o replacement from the correct images with mode counts c (j clipped to N)."""
    c = np.asarray(c, int)
    N = int(c.sum())
    j = min(j, N)
    if j <= 0:
        return 0.0
    return float(np.sum([1 - comb(N - ci, j) / comb(N, j) for ci in c if ci]))


def cov(c, n, k):
    c = np.asarray(c, int)
    return float(np.sum([1 - comb(n - ci, k) / comb(n, k) for ci in c if ci]))


def ideal(cB, pT, k):
    return float(sum(binom.pmf(j, k, pT) * D(cB, j) for j in range(k + 1)))


def boot(x, B=None):
    x = np.asarray(x, float)
    B = B or a_.B
    r = np.random.default_rng(0)
    bs = [x[r.integers(0, len(x), len(x))].mean() for _ in range(B)]
    return [float(np.quantile(bs, 0.025)), float(np.quantile(bs, 0.975))] + ([float(np.std(bs, ddof=1))] if a_.with_se else [])


def boot_ratio(num, den, B=None):
    num, den = np.asarray(num, float), np.asarray(den, float)
    B = B or a_.B
    r = np.random.default_rng(0)
    bs = []
    for _ in range(B):
        i = r.integers(0, len(num), len(num))
        bs.append(num[i].mean() / den[i].mean())
    return [float(np.quantile(bs, 0.025)), float(np.quantile(bs, 0.975))] + ([float(np.std(bs, ddof=1))] if a_.with_se else [])


def debt_block(cS, nS, cC, pS, k):
    """per-prompt arrays -> summary dict for ALL and RESTRICTED (N_B >= k)."""
    NB = np.array([int(np.sum(c)) for c in cC])
    idl = np.array([ideal(c, p, k) for c, p in zip(cC, pS)])
    tun = np.array([cov(c, nS, k) for c in cS])
    out = {}
    for nm, msk in (("all", np.ones(len(NB), bool)), ("restricted", NB >= k)):
        if msk.sum() < 10:
            out[nm] = dict(P=int(msk.sum()))
            continue
        d = idl[msk] - tun[msk]
        out[nm] = dict(P=int(msk.sum()), ideal=float(idl[msk].mean()), ideal_ci=boot(idl[msk]), tuned=float(tun[msk].mean()),
                       debt=float(d.mean()), debt_ci=boot(d), debt_pct=float(100 * d.mean() / idl[msk].mean()),
                       debt_pct_ci=[100 * x for x in boot_ratio(d, idl[msk])])
    return out, idl, tun


# ------------------------------------------------------------------ (1) debt per audit pair
def pair_data(name, judge):
    spec = A.PAIRS[name]
    fam, ver = spec["family"], spec["ver"]
    mem = {r: A.load_member(fam, *spec[r], ver) for r in ("S", "C")}
    if not all(mem[r]["sc"] for r in ("S", "C")):
        return None
    meta = {p["id"]: p for p in load_prompts(spec["meta"])}
    keep = {p["id"] for p in load_prompts(spec["ids"])} if spec["ids"] else set(meta)
    js = list(range(A.N))
    ids = sorted(i for i in keep if all((i, j) in mem[r]["sc"] for r in ("S", "C") for j in js))
    rows = {r: [[mem[r]["sc"][(i, j)] for j in js] for i in ids] for r in ("S", "C")}
    nC = A.N
    if judge == "softtifa":
        if ver != "geneval":
            return None
        hv = {r: A.heldout_verifier(fam, *spec[r]) for r in ("S", "C")}
        if not all(all((i, j) in hv[r] for i in ids for j in js) for r in ("S", "C")):
            return None
        cor = {r: np.array([[bool(hv[r][(i, j)]["correct"]) for j in js] for i in ids]) for r in ("S", "C")}
    else:
        cor = {r: np.array([[bool(x["correct"]) for x in rr] for rr in rows[r]]) for r in ("S", "C")}
        # more base seeds for the ideal (GenEval detector pairs on GenEval150)
        if ver == "geneval" and spec["C"][0] == "base" and a_.nC == "auto" and spec["family"] == "sd35m":
            p_ = os.path.join(run_dir("sd35m", "base", A.G150), "scores_geneval.jsonl")
            if os.path.exists(p_):
                ext = {(r["id"], r["j"]): r for r in read_jsonl(p_)}
                for n_try in (64, 32):
                    if all((i, j) in ext for i in ids for j in range(n_try)):
                        nC = n_try
                        rows["C"] = [[ext[(i, j)] for j in range(nC)] for i in ids]
                        cor["C"] = np.array([[bool(x["correct"]) for x in rr] for rr in rows["C"]])
                        break
    E = None
    if ver == "ocr":
        if mem["S"]["emb"] is None or mem["C"]["emb"] is None or nC != A.N:
            return None
        E = {r: np.stack([[mem[r]["emb"][(i, j)] for j in js] for i in ids]) for r in ("S", "C")}
    cS, cC = [], []
    for ii, i in enumerate(ids):
        if ver == "geneval":
            kb = {r: [md.geneval_mode_key(meta[i], dict(x, correct=bool(c))) for x, c in zip(rows[r][ii], cor[r][ii])] for r in ("S", "C")}
            eb, tau = None, None
        elif ver == "ocr":
            kb = {r: [md.ocr_mode_key(dict(x, correct=bool(c))) if c else None for x, c in zip(rows[r][ii], cor[r][ii])] for r in ("S", "C")}
            eb, tau = {r: E[r][ii] for r in ("S", "C")}, A.TAU_OCR
        else:
            if not all((i, j) in mem[r]["attrs"] for r in ("S", "C") for j in js):
                return None
            kb = {r: [va.mode_key(mem[r]["attrs"][(i, j)], va.ATTRS_MAIN) if cor[r][ii, j] else None for j in js] for r in ("S", "C")}
            eb, tau = None, None
        lab = md.mode_labels(kb, eb, tau)
        M = int(max(lab["S"].max(initial=-1), lab["C"].max(initial=-1)) + 1)
        cS.append(np.bincount(lab["S"][lab["S"] >= 0], minlength=M)); cC.append(np.bincount(lab["C"][lab["C"] >= 0], minlength=M))
    return dict(ids=ids, cS=cS, cC=cC, pS=cor["S"].mean(1), pC=cor["C"].mean(1), nS=A.N, nC=nC, spec=spec)


debt = {}
for name in sorted(A.PAIRS):
    if not os.path.exists(os.path.join(A.AUDIT, name, "summary.json")):
        continue
    for judge in ("main", "softtifa"):
        d = pair_data(name, judge)
        if d is None:
            continue
        rec = dict(P=len(d["ids"]), nC=d["nC"], acc_tuned=float(d["pS"].mean()), acc_base=float(d["pC"].mean()),
                   secondary=bool(d["spec"].get("secondary")), verifier=d["spec"]["ver"] if judge == "main" else "softtifa_qwen3vl",
                   backbone=d["spec"]["backbone"], reward=d["spec"]["reward"], method=d["spec"]["method"], per_k={})
        for k in KS:
            rec["per_k"][str(k)], _, _ = debt_block(d["cS"], d["nS"], d["cC"], d["pS"], k)
        debt[f"{name}|{judge}"] = rec
        print(f"[debt] {name} {judge}: P={rec['P']} nC={d['nC']} k=8 restricted {rec['per_k']['8'].get('restricted', {}).get('debt')}", flush=True)


# ------------------------------------------------------------------ (2)(3)(4) alpha paths from the E2 pools (portfolio head)
src = open(os.path.join(HERE, "analysis_portfolio.py")).read().split("res = dict(family=FAMILY, bench=args.bench")[0]
_orig = analyze.load_scores


def head(argv, judge):
    if judge == "softtifa":
        from mosaic.metrics.verifier_analysis import load_v

        def patched(family, member, bench, score, tag=""):
            d = _orig(family, member, bench, score, tag)
            if score != "geneval" or not d:
                return d
            v = load_v(family, member, bench, "softtifa_qwen3vl")
            return {k: dict(r, correct=bool(v[k]["correct"])) for k, r in d.items() if k in v} if v else {}
        analyze.load_scores = patched
    else:
        analyze.load_scores = _orig
    a0 = list(sys.argv)
    sys.argv = ["analysis_portfolio.py", "--skip_ablation"] + argv
    g = {"__file__": os.path.join(HERE, "analysis_portfolio.py"), "__name__": "portfolio_lib"}
    exec(compile(src, "analysis_portfolio.py(head)", "exec"), g)
    sys.argv = a0
    analyze.load_scores = _orig
    return g


PATHS = [("GenEval no-KL", ["--L", "geneval_nokl"], "geneval_nokl", [0.25, 0.5, 0.75, 1.0, 1.25], ("geneval", "softtifa")),
         ("GenEval KL", ["--L", "geneval_kl"], "geneval_kl", [0.25, 0.5, 0.75, 1.0, 1.25], ("geneval", "softtifa")),
         ("PickScore KL", ["--pair", "sd35-pick-kl"], "pickscore_kl", [0.25, 0.5, 0.75, 1.0], ("main",))]
alpha = {}
for title, argv, L, alphas, judges in PATHS:
    for judge in judges:
        try:
            g = head(argv, judge)
        except SystemExit as e:
            print(f"[alpha] {title} {judge}: skipped ({e})")
            continue
        n, P, cnts, cor = g["n"], g["P"], g["cnts"], g["cor"]
        mems = {0.0: g["Bm"]}
        for a in alphas:
            m = L if a == 1.0 else f"{L}|a={a}"
            if m in cnts:
                mems[a] = m
        rec = dict(P=P, members=mems, points={}, contrasts={})
        # extra base seeds for the ideal (WS-B: base j < 64 on GenEval150 and diversity_v3_100), same judge and mode keys as the path
        ids_ = g["ids"]
        cB = [cnts[mems[0.0]][p] for p in range(P)]
        pB = cor[mems[0.0]].mean(1)
        nb_used = g["n"]
        if judge in ("geneval", "main"):
            bench_ = "geneval150_e2" if "geneval" in title.lower() else "diversity_v3_100"
            fn = "scores_geneval.jsonl" if bench_ == "geneval150_e2" else "scores_vqa_soft_tifa.jsonl"
            pth = os.path.join(run_dir("sd35m", "base", bench_), fn)
            if os.path.exists(pth):
                ext = {(r["id"], r["j"]): r for r in read_jsonl(pth)}
                attr = {}
                if bench_ == "diversity_v3_100":
                    attr = {(r["id"], r["j"]): r for r in read_jsonl(os.path.join(run_dir("sd35m", "base", bench_), "scores_vlmattr.jsonl"))}
                for nb in (64, 32):
                    if all((pid, j) in ext for pid in ids_ for j in range(nb)) and (not attr or all((pid, j) in attr for pid in ids_ for j in range(nb))):
                        cB, pB = [], []
                        meta_ = g["meta"]
                        for pid in ids_:
                            keys = []
                            for j in range(nb):
                                r = ext[(pid, j)]
                                c_ = bool(r["correct"])
                                if bench_ == "geneval150_e2":
                                    keys.append(md.geneval_mode_key(meta_[pid], dict(r, correct=c_)))
                                else:
                                    keys.append(va.mode_key(attr[(pid, j)], va.ATTRS_MAIN) if c_ else None)
                            lut = {}
                            lab = [lut.setdefault(kk, len(lut)) for kk in keys if kk is not None]
                            cB.append(np.bincount(lab, minlength=len(lut)) if lab else np.zeros(0, int))
                            pB.append(np.mean([bool(ext[(pid, j)]["correct"]) for j in range(nb)]))
                        pB = np.array(pB)
                        nb_used = nb
                        break
        rec["base_seeds_ideal"] = nb_used
        # D_j on prompts where every member of the path has >= j correct
        for j in (2, 4, 8):
            ok = [p for p in range(P) if all(cnts[m][p].sum() >= j for m in mems.values())]
            rec.setdefault("Dj_P", {})[str(j)] = len(ok)
            for a, m in mems.items():
                x = np.array([D(cnts[m][p], j) for p in ok])
                rec["points"].setdefault(str(a), {})[f"D{j}"] = (float(x.mean()), boot(x, 500)) if len(ok) >= 10 else None
        for a, m in mems.items():
            pt = rec["points"].setdefault(str(a), {})
            pt["acc"] = (float(cor[m].mean()), boot(cor[m].mean(1), 500))
            for k in KS:
                c = np.array([cov(cnts[m][p], n, k) for p in range(P)])
                pt[f"cov{k}"] = (float(c.mean()), boot(c, 500))
                if a > 0:   # debt of this strength at its own accuracy (base pool n = 16, conservative, all prompts)
                    idl = np.array([ideal(cB[p], cor[m][p].mean(), k) for p in range(P)])
                    dd = idl - c
                    pt[f"debt{k}"] = (float(dd.mean()), boot(dd, 500), float(100 * dd.mean() / idl.mean()))
        # turn-down rule: alpha 0.75 vs 1.0 (paired)
        if 0.75 in mems and 1.0 in mems:
            m75, m1 = mems[0.75], mems[1.0]
            da = cor[m75].mean(1) - cor[m1].mean(1)
            rec["contrasts"]["acc"] = (float(da.mean()), boot(da))
            for k in KS:
                dc = np.array([cov(cnts[m75][p], n, k) - cov(cnts[m1][p], n, k) for p in range(P)])
                rec["contrasts"][f"cov{k}"] = (float(dc.mean()), boot(dc))
        # ideal line (T1 tilt of the base, swept over lambda = e^{(1 - r_wrong)/beta}; conservative D^B, base n = 16)
        curve = []
        for lam in np.concatenate([[1.0], np.logspace(0.05, 3, 24)]):
            pt_ = lam * pB / (1 + pB * (lam - 1))
            curve.append(dict(lam=float(lam), acc=float(pt_.mean()), cov8=float(np.mean([ideal(cB[p], pt_[p], 8) for p in range(P)]))))
        rec["ideal_curve_k8"] = curve
        alpha[f"{title}|{judge}"] = rec
        print(f"[alpha] {title} {judge}: P={P}, members {list(mems)}", flush=True)


# ------------------------------------------------------------------ (4) % of debt repaid by MOSAIC at the tuned accuracy (view a), per menu
def repaid(Ltag, finalp, pairkey):
    """debt source: the audit pair (same prompts, all prompts, conservative, most base seeds) when it uses the same prompt set as
    the MOSAIC run (GenEval150); otherwise the alpha path (E2b pools, base n = 16)."""
    F = json.load(open(finalp)) if os.path.exists(finalp) else None
    rec = alpha.get(Ltag)
    if F is None or rec is None:
        return None
    out = {}
    for k in KS:
        pa = F["per_k"].get(str(k), {}).get("a", {}).get("points", {})
        if pairkey and pairkey in debt and "debt" in debt[pairkey]["per_k"][str(k)].get("all", {}):
            b_ = debt[pairkey]["per_k"][str(k)]["all"]
            dt, tuned, srcd = (b_["debt"],), b_["tuned"], f"audit {pairkey} (all prompts, base n={debt[pairkey]['nC']})"
        else:
            dt = rec["points"]["1.0"].get(f"debt{k}")
            tuned, srcd = rec["points"]["1.0"][f"cov{k}"][0], "alpha path (base n=16)"
        if not dt or dt[0] <= 0:
            continue
        o = dict(debt=dt[0], tuned=tuned, debt_source=srcd)
        for nm in ("MOSAIC (19 settings)", "MOSAIC (1x NFE)", "MOSAIC (final)", "best single setting", "prompt variants alone"):
            if nm in pa:
                o[nm] = dict(cov=pa[nm]["cov"], acc=pa[nm]["acc"], nfe=pa[nm]["nfe"], pct_repaid=float(100 * (pa[nm]["cov"] - tuned) / dt[0]))
        out[str(k)] = o
    return out


rep = {}
for Ltag, d_, pk_ in (("GenEval no-KL|geneval", "e2/geneval200__geneval_nokl/final.json", "sd35-geneval-nokl|main"),
                      ("GenEval no-KL|softtifa", "e2/geneval200__geneval_nokl/final_softtifa.json", "sd35-geneval-nokl|softtifa"),
                      ("GenEval KL|geneval", "e2/geneval200__geneval_kl/final.json", "sd35-geneval-kl|main"),
                      ("GenEval KL|softtifa", "e2/geneval200__geneval_kl/final_softtifa.json", None),
                      ("PickScore KL|main", "e2b/sd35-pick-kl/final.json", None)):
    r_ = repaid(Ltag, os.path.join(RESULTS, d_), pk_)
    if r_:
        rep[Ltag] = r_

res = dict(debt=debt, alpha=alpha, repaid=rep, definitions=__doc__)
prov.stamp(res, __file__)
json.dump(res, open(os.path.join(OUT, "debt.json"), "w"), indent=1, default=float)
print("[debt] wrote results/debt/debt.json")
