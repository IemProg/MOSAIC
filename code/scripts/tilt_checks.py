"""Numerical checks for the tilt-invariance / variety-debt theory (results/ideas/THEORY_tilt.md). CPU only.

C0  synthetic checks of T1 (tilt invariance), T2 (deletion / suppression cost), T3 (estimator unbiasedness, k=2 identity),
    T4 (graded-reward distortion bound).
C1  reward assumption on the pools: is the Flow-GRPO soft GenEval reward equal to 1 on every GenEval-correct image?
C2  correct-conditional variety D_j along the LoRA-strength path (GenEval150, n=16, protocol v1 modes), both judges.
C3  variety debt Debt_k = R_k - Cov_k (unbiased R_k on prompts whose base pool has >= k correct images; conservative
    all-prompt lower bound), paired prompt bootstrap B=1000; known-answer test on the base (split seeds: debt ~ 0).
C4  MOSAIC: share of the tuned model's debt repaid at grid accuracy >= tuned - 2 pts (view a), choices made held out with
    a re-implementation of the paper's Lagrangian greedy on the 19-setting menu (50 halvings; CI: bootstrap B=500 x H=1
    halving, every choice re-made); residual debt of the MOSAIC grid.
C5  PickScore (graded reward): effective sample size of the tilt exp(A/beta) among the base's correct images (released
    Flow-GRPO recipe: r = PickScore/26, per-prompt mean, global std, beta = 0.01).

python3 code/scripts/tilt_checks.py [--quick]  ->  results/ideas/tilt_checks.{json,md}
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time

import numpy as np
from scipy.optimize import minimize
from scipy.special import comb

ROOT = os.environ.get("MOSAIC_ROOT", os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
sys.path.insert(0, os.path.join(ROOT, "code"))
from mosaic.compose import grid_eval as ge                      # noqa: E402
from mosaic.compose.splits import geneval150                   # noqa: E402
from mosaic.analyze import load_scores                         # noqa: E402
from mosaic.io import read_jsonl                               # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--quick", action="store_true")
ap.add_argument("--out", default=os.path.join(ROOT, "results/ideas"))
args = ap.parse_args()
os.makedirs(args.out, exist_ok=True)
B_BOOT = 200 if args.quick else 1000
H_HALV = 10 if args.quick else 50
B_MOS = 50 if args.quick else 500
OUT, MD = {}, []
rng0 = np.random.default_rng(2027)


def sha(paths):
    h = hashlib.sha256()
    for p in paths:
        h.update(open(p, "rb").read())
    return h.hexdigest()[:16]


CODE = [__file__, ge.__file__, os.path.join(ROOT, "code/mosaic/modes.py"), os.path.join(ROOT, "code/mosaic/passk.py")]
OUT["code_sha"] = sha(CODE)
OUT["command"] = " ".join(sys.argv)


def boot(x, B=B_BOOT, seed=0):
    x = np.asarray(x, float)
    r = np.random.default_rng(seed)
    bs = np.array([x[r.integers(0, len(x), len(x))].mean() for _ in range(B)])
    return float(x.mean()), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))


def fmt(t, d=2):
    return f"{t[0]:+.{d}f} [{t[1]:+.{d}f}, {t[2]:+.{d}f}]"


# =====================================================================================================================
# C0 synthetic
# =====================================================================================================================
def c0():
    r = np.random.default_rng(0)
    res = {}
    # T1: discrete image space, 40 images, 12 correct in 5 modes; reward = 1 on correct, graded in [0,1) elsewhere
    worst_cond, worst_cov, worst_debt = 0.0, np.inf, 0.0
    for trial in range(200):
        Y = 40
        p0 = r.dirichlet(np.ones(Y) * 0.5)
        corr = np.zeros(Y, bool); corr[r.choice(Y, 12, replace=False)] = True
        mode = np.full(Y, -1); mode[corr] = r.integers(0, 5, corr.sum())
        rew = np.where(corr, 1.0, r.uniform(0, 0.99, Y))
        for beta in (0.01, 0.1, 1.0, 10.0):
            w = p0 * np.exp((rew - rew.max()) / beta); pi = w / w.sum()
            cond0 = p0[corr] / p0[corr].sum(); condp = pi[corr] / pi[corr].sum()
            worst_cond = max(worst_cond, np.abs(cond0 - condp).max())
            q0 = np.array([p0[mode == m].sum() for m in range(5)]); qp = np.array([pi[mode == m].sum() for m in range(5)])
            for k in (1, 2, 4, 8, 16):
                c0_, cp = np.sum(1 - (1 - q0) ** k), np.sum(1 - (1 - qp) ** k)
                worst_cov = min(worst_cov, cp - c0_)
                p = qp.sum(); rho0 = q0 / q0.sum()
                Rk = np.sum(1 - (1 - p * rho0) ** k)
                worst_debt = max(worst_debt, abs(Rk - cp))
    res["T1"] = dict(max_abs_cond_diff=worst_cond, min_cov_gain_vs_base=worst_cov, max_abs_debt_of_optimum=worst_debt)
    # T2: min KL(pi||p0) s.t. pi(S)=t equals kl(t||s)
    worst = 0.0
    for trial in range(50):
        Y = 12
        p0 = r.dirichlet(np.ones(Y)); S = np.zeros(Y, bool); S[:4] = True
        s = p0[S].sum(); t = r.uniform(0.01, 0.99) * s
        def kl(z):
            pi = np.exp(z) / np.exp(z).sum()
            return np.sum(pi * np.log(pi / p0)) + 1e3 * (pi[S].sum() - t) ** 2
        best = min(minimize(kl, r.normal(size=Y), method="L-BFGS-B").fun for _ in range(3))
        form = t * np.log(t / s) + (1 - t) * np.log((1 - t) / (1 - s))
        worst = max(worst, abs(best - form))
    res["T2"] = dict(max_abs_err_numeric_vs_kl_t_s=worst,
                     deletion_cost_nats={str(s): float(np.log(1 / (1 - s))) for s in (0.25, 0.5, 0.75, 0.9, 0.99)})
    # T3: unbiasedness of R_hat (hypergeometric pmf x hypergeometric D) by Monte Carlo; k=2 identity
    M = 6; rho0 = r.dirichlet(np.ones(M)); p0c = 0.6; pL = 0.9; n = 16; k = 4
    q0 = p0c * rho0
    truth = np.sum(1 - (1 - pL * rho0) ** k)
    est = []
    for _ in range(40000):
        lab0 = r.choice(M + 1, n, p=np.r_[q0, 1 - p0c])
        c0v = np.bincount(lab0[lab0 < M], minlength=M); N0 = c0v.sum()
        X = r.binomial(n, pL)
        if N0 < k:
            continue
        pmf = np.array([comb(X, j) * comb(n - X, k - j) / comb(n, k) for j in range(k + 1)])
        D = np.array([0.0] + [np.sum(1 - comb(N0 - c0v, j) / comb(N0, j)) for j in range(1, k + 1)])
        est.append(pmf @ D)
    est = np.array(est)
    res["T3"] = dict(truth=float(truth), mc_mean=float(est.mean()), mc_se=float(est.std() / np.sqrt(len(est))),
                     note="conditional on N0>=k the estimator is unbiased for R_k (prompt-level selection only)")
    rhoL = r.dirichlet(np.ones(M))
    d2 = np.sum(1 - (1 - pL * rho0) ** 2) - np.sum(1 - (1 - pL * rhoL) ** 2)
    res["T3_k2_identity_err"] = float(abs(d2 - pL ** 2 * (np.sum(rhoL ** 2) - np.sum(rho0 ** 2))))
    # T4: graded reward on the correct set: conditional density ratio in [e^{-Delta/beta}, e^{Delta/beta}]
    viol = 0
    for trial in range(200):
        Y = 30; p0 = r.dirichlet(np.ones(Y)); corr = np.zeros(Y, bool); corr[:10] = True
        rew = np.where(corr, r.uniform(0.8, 1.0, Y), r.uniform(0, 0.8, Y)); Dl = rew[corr].max() - rew[corr].min()
        for beta in (0.05, 0.5, 5):
            pi = p0 * np.exp(rew / beta); pi /= pi.sum()
            ratio = (pi[corr] / pi[corr].sum()) / (p0[corr] / p0[corr].sum())
            viol += int(ratio.min() < np.exp(-Dl / beta) - 1e-12 or ratio.max() > np.exp(Dl / beta) + 1e-12)
    res["T4_violations"] = viol
    return res


t0 = time.time()
OUT["C0"] = c0()
MD += ["# Tilt-theory numerical checks (code/scripts/tilt_checks.py)", "",
       f"code_sha {OUT['code_sha']}; command `{OUT['command']}`; B={B_BOOT} paired prompt bootstrap; halvings H={H_HALV}.", "",
       "## C0 synthetic", "```", json.dumps(OUT["C0"], indent=1), "```", ""]

# =====================================================================================================================
# pools
# =====================================================================================================================
IDS = [p["id"] for p in geneval150()]
N = 16
_orig_load = ge.load_scores


def softtifa_patch():
    from mosaic.metrics.verifier_analysis import load_v

    def patched(family, member, bench, score, tag=""):
        d = _orig_load(family, member, bench, score, tag)
        v = load_v(family, member, bench, "softtifa_qwen3vl")
        if not v:
            raise SystemExit(f"no softtifa scores for {member}")
        return {k: dict(rr, correct=bool(v[k]["correct"])) for k, rr in d.items() if k in v}
    return patched


def menu(L):
    return [L, "base", f"{L}|a=0.25", f"{L}|a=0.5", f"{L}|a=0.75", f"{L}|a=1.25", f"tsw:{L}|tau=0.2", f"tsw:{L}|tau=0.4",
            f"tsw:{L}|tau=0.6", f"tsw:{L}|tau=0.2,rev=1", f"tsw:{L}|tau=0.4,rev=1", f"tsw:{L}|tau=0.6,rev=1", f"{L}|pg=0.02",
            f"{L}|pg=0.05", f"{L}|cads=0.1", f"{L}|ig=0.2-0.8", f"{L}|cfg=3", f"{L}|cfg=7", f"{L}|eta=0.8"]


def counts(P, m, js=None):
    """per prompt: per-mode correct counts (len M[pi]) over seeds js."""
    out = []
    for pi in range(len(P.ids)):
        lab, cor = P.lab[m][pi], P.cor[m][pi]
        if js is not None:
            lab, cor = lab[js], cor[js]
        out.append(np.bincount(lab[(lab >= 0) & cor], minlength=P.M[pi])[: P.M[pi]] if P.M[pi] else np.zeros(0, int))
    return out


def cov_u(c, n, k):
    return float(np.sum(1 - comb(n - c, k) / comb(n, k))) if len(c) else 0.0


def Dhat(c0, j):
    N0 = int(c0.sum())
    if j == 0 or N0 == 0:
        return 0.0
    j = min(j, N0)
    return float(np.sum(1 - comb(N0 - c0, j) / comb(N0, j)))


def pmf_hat(X, n, a):
    """unbiased estimate of the Bin(a, p) pmf from X ~ Bin(n, p) correct images (a <= n)."""
    return np.array([comb(X, j) * comb(n - X, a - j) / comb(n, a) for j in range(a + 1)])


def R_hat(c0, pmfs):
    """R = sum_j P(N=j) D0_j; pmfs = list of per-setting pmf estimates (independent pools) -> convolution."""
    pm = np.array([1.0])
    for q in pmfs:
        pm = np.convolve(pm, q)
    return float(sum(pm[j] * Dhat(c0, j) for j in range(len(pm))))


# =====================================================================================================================
# C1 reward assumption
# =====================================================================================================================
c1 = {}
for m in ["base", "geneval_nokl", "geneval_kl", "geneval_nokl|a=0.5"]:
    sc = load_scores("sd35m", m, "geneval200", "geneval")
    rows = [r for (i, j), r in sc.items() if i in set(IDS)]
    cor = [r for r in rows if r.get("correct")]
    c1[m] = dict(n_images=len(rows), n_correct=len(cor), J1_equals_strict=bool(all((r.get("score", 0) >= 1 - 1e-9) == bool(r.get("strict_correct")) for r in rows)), share_correct_with_soft_reward_lt_1=float(np.mean([r.get("score", 1) < 1 - 1e-9 for r in cor])),
                 share_incorrect_with_soft_reward_eq_1=float(np.mean([r.get("score", 0) >= 1 - 1e-9 for r in rows if not r.get("correct")] or [0])))
OUT["C1"] = c1
MD += ["## C1 reward assumption (soft GenEval reward J on GenEval150 pools)", "",
       "| member | images | correct | J=1 iff strict-correct | correct with J<1 | incorrect with J=1 |", "|---|---|---|---|---|---|"]
MD += [f"| {m} | {v['n_images']} | {v['n_correct']} | {v['J1_equals_strict']} | {v['share_correct_with_soft_reward_lt_1']:.4f} | {v['share_incorrect_with_soft_reward_eq_1']:.4f} |" for m, v in c1.items()]
MD += [""]

# =====================================================================================================================
# C2-C4 per pair and judge
# =====================================================================================================================
def greedy_candidates(T, accj, k, lams, sel):
    """T: (J, P, Mmax, k+1) per-setting miss tables; accj (J, P); sel: prompt index array.
    Returns list of (shares tuple, sel cov, sel acc)."""
    J = T.shape[0]
    Ts = T[:, sel]
    acc_s = accj[:, sel].mean(1)
    cands = {}
    for j in range(J):
        a = np.zeros(J, int); a[j] = k
        cands[tuple(a)] = None
    for lam in lams:
        a = np.zeros(J, int)
        prod = np.ones(Ts.shape[1:3])
        for step in range(k):
            # ratio T[j, a_j+1]/T[j, a_j] (0 where the denominator is 0: product already 0)
            num = Ts[np.arange(J), :, :, a + 1]
            den = Ts[np.arange(J), :, :, a]
            ratio = np.divide(num, den, out=np.zeros_like(num), where=den > 0)
            newcov = (1 - prod[None] * ratio).sum(2).mean(1)
            obj = newcov + lam * acc_s   # one more image of j raises k*A by acc_j
            j = int(np.argmax(obj))
            prod = prod * ratio[j]; a[j] += 1
        cands[tuple(a)] = None
    out = []
    for a in cands:
        out.append((a, grid_cov(Ts, np.array(a)).mean(), float((np.array(a) * acc_s).sum() / k)))
    return out


def grid_cov(Tsub, a):
    prod = np.ones(Tsub.shape[1:3])
    for j in np.nonzero(a)[0]:
        prod = prod * Tsub[j, :, :, a[j]]
    mask = Tsub[0, :, :, 0] > 0          # valid mode slots (padded slots have T = 0 everywhere)
    return ((1 - prod) * mask).sum(1)


def run_pair(L, judge):
    tag = f"{L}/{judge}"
    if judge == "softtifa":
        ge.load_scores = softtifa_patch()
    elif judge == "strict":      # the training reward's maximal set: soft GenEval reward J = 1  <=>  strict_correct (C1)
        ge.load_scores = lambda f, m, b, sc, tag="": {kk: dict(rr, correct=bool(rr.get("strict_correct"))) for kk, rr in _orig_load(f, m, b, sc, tag).items()}
    else:
        ge.load_scores = _orig_load
    mem = menu(L)
    # Soft-TIFA KL shard-5 verdicts are pending (WS-M): keep only prompts complete for every member (P reported)
    P = ge.Pools(mem, IDS, n=N, min_frac=(0.5 if judge == "softtifa" else 1.0))
    assert len(P.members) == len(mem), f"missing members: {set(mem) - set(P.members)}"
    Pn = len(P.ids)
    C = {m: counts(P, m) for m in mem}
    X = {m: P.cor[m].sum(1) for m in mem}
    res = {"P": Pn}
    path = ["base", f"{L}|a=0.25", f"{L}|a=0.5", f"{L}|a=0.75", L, f"{L}|a=1.25"]
    # ---- C2 conditional variety D_j on prompts where every path member has >= j correct images
    res["D"] = {}
    for j in (2, 4, 8):
        ok = [pi for pi in range(Pn) if all(C[m][pi].sum() >= j for m in path)]
        vals = {m: np.array([Dhat(C[m][pi], j) for pi in ok]) for m in path}
        res["D"][j] = dict(P=len(ok), mean={m: float(vals[m].mean()) for m in path},
                           L_minus_base=boot(vals[L] - vals["base"]),
                           monotone_point_estimates=bool(np.all(np.diff([vals[m].mean() for m in path[:5]]) <= 0)))
    # ---- C3 debt
    res["debt"] = {}
    for k in (2, 4, 8, 16):
        restr = [pi for pi in range(Pn) if C["base"][pi].sum() >= k]
        row = {"P_restricted": len(restr)}
        for m in path[1:]:
            Rr = np.array([R_hat(C["base"][pi], [pmf_hat(X[m][pi], N, k)]) for pi in restr])
            Cr = np.array([cov_u(C[m][pi], N, k) for pi in restr])
            Ra = np.array([R_hat(C["base"][pi], [pmf_hat(X[m][pi], N, k)]) for pi in range(Pn)])   # conservative
            Ca = np.array([cov_u(C[m][pi], N, k) for pi in range(Pn)])
            row[m] = dict(R=float(Rr.mean()), cov=float(Cr.mean()), debt=boot(Rr - Cr), debt_pct=float((Rr - Cr).mean() / Rr.mean() * 100),
                          debt_lower_bound_all_prompts=boot(Ra - Ca))
        res["debt"][k] = row
    # known-answer: base vs itself on split seeds (A: j<8 for accuracy/coverage, B: j>=8 for D0), k <= 4, both directions
    ka = {}
    A_js, B_js = np.arange(8), np.arange(8, 16)
    for k in (2, 4):
        d = []
        for (ja, jb) in ((A_js, B_js), (B_js, A_js)):
            cA, cB = counts(P, "base", ja), counts(P, "base", jb)
            for pi in range(Pn):
                if cB[pi].sum() >= k:
                    d.append(R_hat(cB[pi], [pmf_hat(int(cA[pi].sum()), 8, k)]) - cov_u(cA[pi], 8, k))
        ka[k] = boot(d)
    res["known_answer_base_debt"] = ka
    # ---- C4 MOSAIC held out
    Mmax = max(P.M) if max(P.M) else 1
    res["mosaic"] = {}
    for k in (4, 8):
        T = np.zeros((len(mem), Pn, Mmax, k + 2))
        for jj, m in enumerate(mem):
            for pi in range(Pn):
                c = C[m][pi]
                for a in range(k + 2):
                    if len(c):
                        T[jj, pi, : len(c), a] = comb(N - c, a) / comb(N, a)
        accj = np.array([X[m] / N for m in mem])
        lams = np.r_[0.0, np.logspace(-2, 1.5, 24)]
        iL = mem.index(L)

        def one_halving(perm, prompts_eval_weights=None):
            sel, ev = perm[: Pn // 2], perm[Pn // 2:]
            target = accj[iL, sel].mean() - 0.02
            cands = greedy_candidates(T, accj, k, lams, sel)
            feas = [c for c in cands if c[2] >= target - 1e-12]
            a = np.array(max(feas, key=lambda c: c[1])[0])
            return a, sel, ev

        def evaluate(a, ev):
            ev_r = [pi for pi in ev if C["base"][pi].sum() >= k]
            covG = grid_cov(T[:, ev_r], a)
            covL = np.array([cov_u(C[L][pi], N, k) for pi in ev_r])
            debtL = np.array([R_hat(C["base"][pi], [pmf_hat(X[L][pi], N, k)]) for pi in ev_r]) - covL
            RG = np.array([R_hat(C["base"][pi], [pmf_hat(X[mem[j]][pi], N, int(a[j])) for j in np.nonzero(a)[0]]) for pi in ev_r])
            accG = float((a[:, None] * accj[:, ev_r]).sum(0).mean() / k)
            return covG, covL, debtL, RG, accG, ev_r

        rr = np.random.default_rng(7)
        nums, dens, resid, accs, accL, shares = [], [], [], [], [], []
        for h in range(H_HALV):
            perm = rr.permutation(Pn)
            a, sel, ev = one_halving(perm)
            covG, covL, debtL, RG, accG, ev_r = evaluate(a, ev)
            nums.append((covG - covL).mean()); dens.append(debtL.mean()); resid.append((RG - covG).mean())
            accs.append(accG); accL.append(accj[iL, ev_r].mean()); shares.append(tuple(a))
        # bootstrap: resample prompts, one halving per resample, choice re-made
        bs = []
        for b in range(B_MOS):
            idx = rr.integers(0, Pn, Pn)
            perm = idx[rr.permutation(Pn)]
            a, sel, ev = one_halving(perm)
            covG, covL, debtL, RG, accG, ev_r = evaluate(a, ev)
            bs.append((covG - covL).mean() / debtL.mean() if debtL.mean() > 0 else np.nan)
        bs = np.array(bs)
        frac = float(np.mean(nums) / np.mean(dens))
        from collections import Counter
        modal = Counter(shares).most_common(1)[0]
        res["mosaic"][k] = dict(gain_over_L=float(np.mean(nums)), debt_L=float(np.mean(dens)), share_repaid=frac,
                                share_repaid_ci=[float(np.nanpercentile(bs, 2.5)), float(np.nanpercentile(bs, 97.5))],
                                residual_debt_mosaic=float(np.mean(resid)), grid_acc_mosaic=float(np.mean(accs)),
                                grid_acc_L=float(np.mean(accL)),
                                modal_shares={mem[j]: int(v) for j, v in enumerate(modal[0]) if v}, modal_freq=modal[1] / H_HALV)
    ge.load_scores = _orig_load
    return res


OUT["pairs"] = {}
for L in ["geneval_nokl", "geneval_kl"]:
    for judge in ["strict", "geneval", "softtifa"]:
        t1 = time.time()
        r = run_pair(L, judge)
        OUT["pairs"][f"{L}/{judge}"] = r
        print(f"[tilt_checks] {L}/{judge} done in {time.time() - t1:.0f}s", flush=True)
        json.dump(OUT, open(os.path.join(args.out, "tilt_checks.json"), "w"), indent=1, default=str)

for key, r in OUT["pairs"].items():
    L = key.split("/")[0]
    path = ["base", f"{L}|a=0.25", f"{L}|a=0.5", f"{L}|a=0.75", L, f"{L}|a=1.25"]
    MD += [f"## {key} (GenEval150, n=16, protocol v1 modes; judge = {key.split('/')[1]})", "",
           "### C2 variety among j correct images D_j (prompts where every path member has >= j correct)", "",
           "| j | P | " + " | ".join(["base", "a=.25", "a=.5", "a=.75", "a=1", "a=1.25"]) + " | tuned - base [95% CI] | monotone a<=1 |",
           "|---|---|---|---|---|---|---|---|---|---|"]
    for j, d in r["D"].items():
        MD.append(f"| {j} | {d['P']} | " + " | ".join(f"{d['mean'][m]:.2f}" for m in path) + f" | {fmt(d['L_minus_base'])} | {d['monotone_point_estimates']} |")
    MD += ["", "### C3 variety debt R_k - Cov_k (restricted: base pool has >= k correct; lower bound: all prompts, conservative D)", "",
           "| k | P restr. | member | R_k (ideal) | Cov_k | debt [95% CI] | debt % | lower bound, all prompts |", "|---|---|---|---|---|---|---|---|"]
    for k, row in r["debt"].items():
        for m in path[1:]:
            v = row[m]
            MD.append(f"| {k} | {row['P_restricted']} | {m} | {v['R']:.2f} | {v['cov']:.2f} | {fmt(v['debt'])} | {v['debt_pct']:.0f}% | {fmt(v['debt_lower_bound_all_prompts'])} |")
    MD += ["", "Known-answer test (base against itself, split seeds 0-7 / 8-15, both directions; expected 0): " +
           "; ".join(f"k={k}: {fmt(v, 3)}" for k, v in r["known_answer_base_debt"].items()), "",
           "### C4 MOSAIC at grid accuracy >= tuned - 2 pts (held out; share of the tuned model's debt repaid)", "",
           "| k | MOSAIC - tuned | tuned debt | share repaid [95% CI] | residual debt of MOSAIC | grid acc MOSAIC / tuned | modal shares (freq) |",
           "|---|---|---|---|---|---|---|"]
    for k, v in r["mosaic"].items():
        MD.append(f"| {k} | {v['gain_over_L']:+.2f} | {v['debt_L']:.2f} | {100 * v['share_repaid']:.0f}% [{100 * v['share_repaid_ci'][0]:.0f}%, {100 * v['share_repaid_ci'][1]:.0f}%] | "
                  f"{v['residual_debt_mosaic']:+.2f} | {100 * v['grid_acc_mosaic']:.1f}% / {100 * v['grid_acc_L']:.1f}% | {v['modal_shares']} ({v['modal_freq']:.2f}) |")
    MD.append("")

# =====================================================================================================================
# C5 PickScore tilt ESS
# =====================================================================================================================
def c5():
    fam, bench = "sd35m", "diversity_v3_100"
    base_dir = os.path.join(ROOT, "results", fam, "base", bench)
    q = {(r["id"], r["j"]): r for r in read_jsonl(os.path.join(base_dir, "scores_quality.jsonl"))}
    v = {(r["id"], r["j"]): r for r in read_jsonl(os.path.join(base_dir, "scores_vqa_soft_tifa.jsonl"))}
    keys = [kk for kk in q if kk in v and kk[1] < 16]
    rr = np.array([q[kk]["pickscore"] / 26.0 for kk in keys])
    sig = rr.std()
    by = {}
    for kk, x in zip(keys, rr):
        by.setdefault(kk[0], []).append((x, bool(v[kk]["correct"])))
    out = {"sigma_global_r": float(sig), "P": len(by)}
    for beta in (0.01, 0.1, 1.0, 10.0):
        ess_rel, lnratio = [], []
        for pid, lst in by.items():
            x = np.array([a for a, c in lst]); c = np.array([cc for a, cc in lst])
            if c.sum() < 2:
                continue
            A = (x - x.mean()) / sig
            w = np.exp((A[c] - A[c].max()) / beta)
            ess_rel.append((w.sum() ** 2 / (w ** 2).sum()) / c.sum())
            lnratio.append((A[c].max() - A[c].min()) / beta)
        out[str(beta)] = dict(median_ess_over_Ncorrect=float(np.median(ess_rel)), q10=float(np.percentile(ess_rel, 10)),
                              median_Delta_over_beta=float(np.median(lnratio)), n_prompts=len(ess_rel))
    return out


try:
    OUT["C5"] = c5()
    MD += ["## C5 PickScore (graded reward): how much does the objective's own tilt concentrate the base's correct images?", "",
           f"r = PickScore/26, A = (r - prompt mean)/global std (sigma = {OUT['C5']['sigma_global_r']:.4f}), tilt exp(A/beta) over the base's "
           "Soft-TIFA-correct images of each prompt (diversity_v3_100, 16 seeds). ESS/N = 1 means no concentration; 1/N means one image.", "",
           "| beta | median ESS / N_correct | 10th pct | median Delta_A / beta (log of the T4 distortion bound) | prompts |", "|---|---|---|---|---|"]
    for beta in ("0.01", "0.1", "1.0", "10.0"):
        d = OUT["C5"][beta]
        MD.append(f"| {beta} | {d['median_ess_over_Ncorrect']:.3f} | {d['q10']:.3f} | {d['median_Delta_over_beta']:.1f} | {d['n_prompts']} |")
    MD.append("")
except Exception as e:  # report, do not hide
    OUT["C5_error"] = repr(e)
    MD += ["## C5 PickScore: FAILED " + repr(e), ""]

OUT["runtime_s"] = time.time() - t0
json.dump(OUT, open(os.path.join(args.out, "tilt_checks.json"), "w"), indent=1, default=str)
open(os.path.join(args.out, "tilt_checks.md"), "w").write("\n".join(MD) + "\n")
print("\n".join(MD))
