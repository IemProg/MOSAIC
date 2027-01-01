"""Reviewer check C5 (2026-11-13): the 'ideal by rejection' and its cost. CPU only, mosaic env:
  PYTHONNOUSERSITE=1 python code/scripts/review_checks/rejection_ideal.py
-> results/review_checks/rejection_ideal.json
Rejection-sample the BASE with the verifier from the existing base pool (n = 64 seeds; SD3.5-M GenEval150: results/sd35m/base/geneval150_e2,
detector = training verifier = evaluation judge; SD3.5-M diversity_v3_100: Soft-TIFA = evaluation judge, NOT the PickScore training reward,
so that row is an oracle) in random order, without replacement:
  (A) accuracy-matched (= the variety-debt ideal): per prompt draw N ~ Bin(k, p_T(x)) (p_T = tuned per-prompt accuracy, 16 seeds), keep the
      first N correct base images and k - N rejected (incorrect) ones; distinct correct = E_N D^B_N (hypergeometric, exact);
      draws = position at which both N correct and k - N incorrect have been seen (Monte Carlo over R = 4000 random orders of the pool);
      if the pool runs out (C < N or n - C < k - N) all n draws are spent and the shortfall is shown as is.
      Cost = E[draws] / k sampler calls per shown image (verifier calls extra, one per draw).
  (B) all-correct: N = k (100% accuracy target).
Same mode keys and pools as analysis_final.py --restrict_base_k (exec'd unchanged via protocol.py). Prompt sets: restricted (base >= 8 of 64
correct; = final_r8.json / the debt figure) and all prompts. MOSAIC (1x) for comparison is read from final_r8.json / final.json (view a).
"""
import hashlib
import json
import os
import sys
from math import comb

import numpy as np
from scipy.stats import binom

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import protocol  # noqa: E402

K = 8


def D(c, j):
    N_ = int(np.sum(c))
    j = min(j, N_)
    return 0.0 if j <= 0 else float(sum(1 - comb(N_ - ci, j) / comb(N_, j) for ci in c if ci))


RNG = np.random.default_rng(0)
_CACHE = {}


def draws_needed(C, n, need_c, need_i):
    """E[draws until need_c correct and need_i incorrect], random order of a pool with C correct of n; capped at n."""
    key = (C, n)
    if key not in _CACHE:
        lab = np.zeros(n, bool); lab[:C] = True
        perms = np.array([RNG.permutation(lab) for _ in range(4000)])
        cc, ci = np.cumsum(perms, 1), np.cumsum(~perms, 1)
        _CACHE[key] = (cc, ci)
    cc, ci = _CACHE[key]
    ok = (cc >= need_c) & (ci >= need_i)
    pos = np.where(ok.any(1), ok.argmax(1) + 1, n)
    return float(pos.mean())


def rows(G, P_idx, pT_of, nseeds, counts):
    cost_a, dist_a, acc_a, cost_b, dist_b, acc_b, exh = [], [], [], [], [], [], []
    for p in P_idx:
        c = counts[p]
        C = int(np.sum(c))
        pT = pT_of[p]
        ca = da = aa = 0.0
        for N in range(K + 1):
            w = binom.pmf(N, K, pT)
            ca += w * draws_needed(C, nseeds, N, K - N)
            da += w * D(c, min(N, C))
            aa += w * min(N, C) / K
        cost_a.append(ca / K); dist_a.append(da); acc_a.append(aa)
        cost_b.append(draws_needed(C, nseeds, K, 0) / K); dist_b.append(D(c, min(K, C))); acc_b.append(min(K, C) / K)
        exh.append(C < K)
    f = lambda x: float(np.mean(x))  # noqa: E731
    return dict(prompts=len(P_idx), accuracy_matched=dict(distinct_correct=f(dist_a), acc=f(acc_a), calls_per_image=f(cost_a),
                                                          calls_per_image_median=float(np.median(cost_a)), calls_per_image_p90=float(np.quantile(cost_a, 0.9))),
                all_correct=dict(distinct_correct=f(dist_b), acc=f(acc_b), calls_per_image=f(cost_b), calls_per_image_median=float(np.median(cost_b)),
                                 calls_per_image_p90=float(np.quantile(cost_b, 0.9)), prompts_pool_exhausted=int(np.sum(exh))),
                tuned_acc=float(np.mean([pT_of[p] for p in P_idx])))


def main():
    out = []
    for pair, judge in (("sd35-geneval-nokl", "GenEval detector (training verifier)"), ("sd35-geneval-kl", "GenEval detector (training verifier)"),
                        ("sd35-pick-kl", "Soft-TIFA (evaluation judge; oracle, not the PickScore training reward)")):
        G = protocol.load(pair, ks=str(K), extra_args=["--restrict_base_k", "8"])
        BR, SUB, P, L = G["BASE_RESTRICT"], G["SUB"], G["P"], G["L"]
        pT = G["acc1"][L]
        r = dict(pair=pair, verifier=judge, base_seeds=BR["seeds"])
        r["restricted"] = rows(G, list(SUB), pT, BR["seeds"], BR["counts"])
        r["all"] = rows(G, list(range(P)), pT, BR["seeds"], BR["counts"])
        r["base_acc_64"] = float(np.mean([np.sum(BR["counts"][p]) / BR["seeds"] for p in range(P)]))
        fd = protocol.final_dir(pair)
        for tag, fn in (("restricted", "final_r8.json"), ("all", "final.json")):
            fj = os.path.join(fd, fn)
            if os.path.exists(fj):
                F = json.load(open(fj))["per_k"]["8"]
                m = F["a"]["points"]["MOSAIC (1x NFE)"]
                r[tag]["MOSAIC_1x_view_a"] = dict(cov=m["cov"], acc=m["acc"], choice=m["choice"], calls_per_image=m.get("nfe", 1.0), source=os.path.relpath(fj, protocol.ROOT))
                r[tag]["tuned_heldout"] = dict(cov=F["a"]["points"]["tuned"]["cov"], acc=F["a"]["points"]["tuned"]["acc"])
                if "debt_restricted" in F:
                    r[tag]["debt_ideal_final_r8"] = F["debt_restricted"]["ideal"]
        out.append(r)
        print(json.dumps(r, indent=1), flush=True)
    here = os.path.abspath(__file__)
    sha = {os.path.relpath(f, protocol.ROOT): hashlib.sha256(open(f, "rb").read()).hexdigest()
           for f in (here, os.path.join(os.path.dirname(here), "protocol.py"), os.path.join(protocol.SCRIPTS, "analysis_final.py"))}
    json.dump(dict(results=out, k=K, code_sha=sha, command="PYTHONNOUSERSITE=1 python code/scripts/review_checks/rejection_ideal.py"),
              open(os.path.join(protocol.RES, "review_checks", "rejection_ideal.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
