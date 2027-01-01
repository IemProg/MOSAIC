"""Label-free visual novelty scheduler, replayed on stored images.

For one prompt, every member M has n stored images with
  cid  : cluster id of each image among ALL images of the prompt (pooled over members, label-free:
         DINOv2 clusters, OCR strings, or detector scene signatures)
  cor  : verifier outcome (used only for evaluation, never by the rules)
  mode : correct-mode label (-1 if incorrect) for coverage evaluation
A rule draws images one block at a time (block = bsz images from one member, without replacement).
After k images we record success (any correct) and correct-mode coverage. Averaging over R random
orders of each member's pool gives the rule's expected value under the empirical pool; for fixed
splits this equals the unbiased estimators in passk.py / coverage.py.

Rules (the ICML impossibility remark: a rule that only sees verifier outcomes is a fixed split, so
these use the images' cluster ids only):
  fixed_a   : a images from S then k - a from C (reference)
  alt       : alternate blocks S, C, S, C ...
  gt_w      : Good-Turing missing mass. After one block from each member, the next block goes to
              argmax_M  w_M (N1_M + 1) / (n_M + 2), N1_M = clusters seen exactly once in M's own draws
  union_w   : union novelty. Rate of draws of M that produced a cluster never seen from any member.
"""
from __future__ import annotations

import numpy as np


def _gt_rule(w):
    def rule(st):
        gS = (st["N1"][0] + 1) / (st["n"][0] + 2)
        gC = w * (st["N1"][1] + 1) / (st["n"][1] + 2)
        return gS >= gC
    return rule


def _union_rule(w):
    def rule(st):
        gS = (st["nov"][0] + 1) / (st["n"][0] + 2)
        gC = w * (st["nov"][1] + 1) / (st["n"][1] + 2)
        return gS >= gC
    return rule


RULES = {"alt": None}
for _w in (0.5, 1.0, 2.0):
    RULES[f"gt_w{_w}"] = _gt_rule(_w)
    RULES[f"union_w{_w}"] = _union_rule(_w)


def replay_prompt(S, C, K, rule_name, bsz=4, R=200, seed=0, warm=True):
    """S, C: dict(cid (n,), cor (n,), mode (n,)). Returns dict(succ (len K,), cov (len K,), fracS (len K,))."""
    rng = np.random.default_rng(seed)
    kmax = max(K)
    pools = [S, C]
    n = [len(S["cid"]), len(C["cid"])]
    perm = [np.argsort(rng.random((R, n[m])), 1) for m in range(2)]
    ncl = int(max(S["cid"].max(initial=-1), C["cid"].max(initial=-1)) + 1)
    nmode = int(max(S["mode"].max(initial=-1), C["mode"].max(initial=-1)) + 1)
    cnt = [np.zeros((R, ncl + 1), np.int32) for _ in range(2)]
    seen = np.zeros((R, ncl + 1), bool)
    covered = np.zeros((R, nmode + 1), bool)
    st = dict(n=[np.zeros(R, int), np.zeros(R, int)], N1=[np.zeros(R, int), np.zeros(R, int)],
              nov=[np.zeros(R, int), np.zeros(R, int)])
    succ = np.zeros(R, bool)
    ar = np.arange(R)
    out_s, out_c, out_f = [], [], []
    rule = RULES[rule_name]
    t, blk = 0, 0
    useS = np.ones(R, bool)
    while t < kmax:
        if t % bsz == 0:
            if rule_name == "alt":
                useS = np.full(R, blk % 2 == 0)
            elif warm and blk == 0:
                useS = np.ones(R, bool)
            elif warm and blk == 1:
                useS = np.zeros(R, bool)
            else:
                useS = rule(st)
            # never exceed a pool
            useS = np.where(st["n"][0] >= n[0], False, useS)
            useS = np.where(st["n"][1] >= n[1], True, useS)
            blk += 1
        for m, msk in ((0, useS), (1, ~useS)):
            r = ar[msk]
            if r.size == 0:
                continue
            i = perm[m][r, st["n"][m][r]]
            c = pools[m]["cid"][i]
            ci = np.where(c < 0, ncl, c)
            old = cnt[m][r, ci]
            cnt[m][r, ci] += 1
            valid = c >= 0
            st["N1"][m][r] += np.where(valid, (old == 0).astype(int) - (old == 1).astype(int), 0)
            st["nov"][m][r] += (~seen[r, ci]) & valid
            seen[r, ci] = True
            succ[r] |= pools[m]["cor"][i].astype(bool)
            md = pools[m]["mode"][i]
            covered[r, np.where(md < 0, nmode, md)] = True
            st["n"][m][r] += 1
        t += 1
        if t in K:
            out_s.append(succ.mean())
            out_c.append(covered[:, :nmode].sum(1).mean())
            out_f.append((st["n"][0] / t).mean())
    return dict(succ=np.array(out_s), cov=np.array(out_c), fracS=np.array(out_f))


def replay(prompts, K, rules=None, bsz=4, R=200, seed=0):
    """prompts: list of (S, C) dicts. Returns {rule: dict(succ, cov, fracS) averaged over prompts}."""
    rules = rules or list(RULES)
    out = {}
    for rn in rules:
        acc = [replay_prompt(S, C, K, rn, bsz=bsz, R=R, seed=seed + i) for i, (S, C) in enumerate(prompts)]
        out[rn] = {k: np.mean([a[k] for a in acc], 0) for k in ("succ", "cov", "fracS")}
    return out
