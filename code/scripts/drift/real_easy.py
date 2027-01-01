"""B1 follow-up on real data: is the collapse directed at the EASY layout (high base accuracy), i.e. a deterministic
"easy-mode" bias of shared-parameter policy gradients?  CPU only, existing pools.

Layout of an image = the layout part of the protocol-v1 mode key (relation + size ratio for >= 2 named classes,
3x3 position + size for one), computed for EVERY image (correct or not) whose named classes are all detected.  Then
  acc0(l)  = P(correct | layout l) on base seeds 16-31,
  rho_0(l), rho_L(l) = layout shares among correct images on seeds 0-15 (base, tuned),
disjoint seed blocks, so acc0 is independent of the shares.  Caveat: failures with a missing object have no layout and
are excluded (acc0 is accuracy given that every named object is detected).

E1  within prompt: Spearman(acc0(l), rho_L(l) - rho_0(l)) over layouts seen in both blocks (>= 3 layouts), mean over
    prompts, prompt bootstrap.
E2  global per GenEval tag: layouts pooled over prompts; weighted correlation of acc0(l) with log(rho_L/rho_0).
E3  share-weighted base accuracy of the layouts among correct images, sum_l rho(l) acc0(l): base vs tuned (if the
    tuned model moves mass to easy layouts this rises).  Per prompt, paired difference.

python3 code/scripts/drift/real_easy.py [outdir] -> real_easy.{json,md}
"""
from __future__ import annotations

import collections
import hashlib
import json
import os
import sys

import numpy as np
from scipy.stats import spearmanr

ROOT = os.environ.get("MOSAIC_ROOT", os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..")))
sys.path.insert(0, os.path.join(ROOT, "code"))
from mosaic import modes as md                                  # noqa: E402
from mosaic.analyze import load_scores                          # noqa: E402
from mosaic.compose.splits import geneval150                    # noqa: E402
from mosaic.io import load_prompts                              # noqa: E402

OUTD = sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, "results/ideas/drift")
B = 1000
CODE_SHA = hashlib.sha256(open(__file__, "rb").read() + open(md.__file__, "rb").read()).hexdigest()[:16]
META = {p["id"]: p for p in load_prompts("geneval200")}
G150 = [p["id"] for p in geneval150()]
MEM = {"base": ("base", "geneval150_e2", 32), "kl": ("geneval_kl", "geneval200", 32), "nokl": ("geneval_nokl", "geneval200", 32),
       "nft": ("nft_multi|cfg=1.0", "geneval150_e2", 16)}
SC = {k: load_scores("sd35m", m, b, "geneval") for k, (m, b, n) in MEM.items()}
SEL, EST = np.arange(16, 32), np.arange(0, 16)


def layout(meta, row, W=512, H=512):
    named = list(dict.fromkeys(r["class"] for r in meta.get("include", [])))
    dets = row.get("dets", {})
    if not named or not all(c in dets and dets[c] for c in named):
        return None
    if len(named) >= 2:
        ba, bb = dets[named[0]][0], dets[named[1]][0]
        rel = "+".join(sorted(md._relative_position(ba, bb))) or "overlap"
        r = md._area(ba) / max(md._area(bb), 1e-6)
        return f"{rel}|" + ("<0.5" if r < 0.5 else (">2" if r > 2 else "0.5-2"))
    bx = dets[named[0]][0]
    cx, cy = (bx[0] + bx[2]) / 2, (bx[1] + bx[3]) / 2
    fr = md._area(bx) / (W * H)
    return f"{md._grid3(cx, cy, W, H)}|" + ("<0.1" if fr < 0.1 else (">0.35" if fr > 0.35 else "0.1-0.35"))


def boot(x, seed=0):
    x = np.asarray(x, float); x = x[~np.isnan(x)]
    r = np.random.default_rng(seed)
    bs = [x[r.integers(0, len(x), len(x))].mean() for _ in range(B)]
    return [float(x.mean()), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5)), int(len(x))]


def fmt(t, d=3):
    return f"{t[0]:+.{d}f} [{t[1]:+.{d}f}, {t[2]:+.{d}f}] (P={t[3]})"


L = {k: {pid: [layout(META[pid], SC[k][(pid, j)]) if (pid, j) in SC[k] else None for j in range(n)] for pid in G150}
     for k, (m, b, n) in MEM.items()}
C = {k: {pid: [bool(SC[k][(pid, j)]["correct"]) if (pid, j) in SC[k] else False for j in range(n)] for pid in G150}
     for k, (m, b, n) in MEM.items()}

res = dict(code_sha=CODE_SHA)
mdl = ["# B1 follow-up: easy-layout bias (code/scripts/drift/real_easy.py)", "", f"code_sha {CODE_SHA}; official GenEval judge; acc0 on base seeds 16-31, shares on seeds 0-15; B={B}.", ""]


def acc0_of(pid):
    a = collections.defaultdict(lambda: [0, 0])
    for j in SEL:
        l = L["base"][pid][j]
        if l is not None:
            a[l][0] += C["base"][pid][j]; a[l][1] += 1
    return {l: v[0] / v[1] for l, v in a.items()}, {l: v[1] for l, v in a.items()}


def shares_of(k, pid):
    c = collections.Counter(L[k][pid][j] for j in EST if C[k][pid][j] and L[k][pid][j] is not None)
    t = sum(c.values())
    return {l: v / t for l, v in c.items()} if t else None


for t in ("kl", "nokl", "nft"):
    sp, e3 = [], []
    for pid in G150:
        acc, cnt = acc0_of(pid)
        s0, sL = shares_of("base", pid), shares_of(t, pid)
        if s0 is None or sL is None:
            continue
        ls = [l for l in acc if cnt[l] >= 1]
        # E3: share-weighted acc0 over layouts with an acc0 estimate (renormalised over those layouts)
        w0 = np.array([s0.get(l, 0) for l in ls]); wL = np.array([sL.get(l, 0) for l in ls]); a = np.array([acc[l] for l in ls])
        if w0.sum() > 0 and wL.sum() > 0:
            e3.append(float((wL / wL.sum()) @ a - (w0 / w0.sum()) @ a))
        if len(ls) >= 3:
            d = np.array([sL.get(l, 0) - s0.get(l, 0) for l in ls])
            if np.ptp(a) > 0 and np.ptp(d) > 0:
                sp.append(spearmanr(a, d).correlation)
    # E2 global per tag
    e2 = {}
    for tag in sorted({META[p]["tag"] for p in G150}):
        acc_g = collections.defaultdict(lambda: [0, 0]); c0 = collections.Counter(); cL = collections.Counter()
        for pid in G150:
            if META[pid]["tag"] != tag:
                continue
            for j in SEL:
                l = L["base"][pid][j]
                if l is not None:
                    acc_g[l][0] += C["base"][pid][j]; acc_g[l][1] += 1
            for j in EST:
                if C["base"][pid][j] and L["base"][pid][j]:
                    c0[L["base"][pid][j]] += 1
                if j < len(C[t][pid]) and C[t][pid][j] and L[t][pid][j]:
                    cL[L[t][pid][j]] += 1
        ls = [l for l in acc_g if acc_g[l][1] >= 10 and (c0[l] + cL[l]) > 0]
        if len(ls) < 3:
            continue
        n0, nL = sum(c0.values()), sum(cL.values())
        a = np.array([acc_g[l][0] / acc_g[l][1] for l in ls])
        lr = np.array([np.log((cL[l] + 0.5) / (nL + 0.5 * len(ls))) - np.log((c0[l] + 0.5) / (n0 + 0.5 * len(ls))) for l in ls])
        w = np.array([c0[l] + cL[l] for l in ls], float)
        ma, ml = np.average(a, weights=w), np.average(lr, weights=w)
        r = np.sum(w * (a - ma) * (lr - ml)) / np.sqrt(np.sum(w * (a - ma) ** 2) * np.sum(w * (lr - ml) ** 2))
        order = np.argsort(-w)[:6]
        e2[tag] = dict(n_layouts=len(ls), weighted_corr=float(r),
                       top=[dict(layout=ls[i], acc0=float(a[i]), share0=c0[ls[i]] / n0, shareL=cL[ls[i]] / nL) for i in order])
    res[t] = dict(E1=boot(sp), E3=boot(e3), E2=e2)

mdl += ["## E1 / E3 (per prompt)", "", "| tuned | E1 mean Spearman(acc0, share change) | E3 change in share-weighted acc0 of correct layouts |", "|---|---|---|"]
for t in ("kl", "nokl", "nft"):
    mdl.append(f"| {t} | {fmt(res[t]['E1'])} | {fmt(res[t]['E3'])} |")
mdl += ["", "## E2 global per tag (layouts pooled over prompts; weighted corr of acc0 with log share ratio)", ""]
for t in ("kl", "nokl", "nft"):
    mdl += [f"### {t}", "", "| tag | layouts | corr | most common layouts: acc0, share base -> tuned |", "|---|---|---|---|"]
    for tag, v in res[t]["E2"].items():
        tops = "; ".join(f"{x['layout']}: {x['acc0']:.2f}, {x['share0']:.2f}->{x['shareL']:.2f}" for x in v["top"])
        mdl.append(f"| {tag} | {v['n_layouts']} | {v['weighted_corr']:+.2f} | {tops} |")
    mdl.append("")
json.dump(res, open(os.path.join(OUTD, "real_easy.json"), "w"), indent=1)
open(os.path.join(OUTD, "real_easy.md"), "w").write("\n".join(mdl) + "\n")
print("\n".join(mdl))

# =====================================================================================================================
# E4 global (cross-prompt) majority vs per-prompt majority.  Per (prompt, layout): share change d = rho_L - rho_0
# (seeds 0-15) regressed on the prompt's own base share s_p (seeds 16-31) and the leave-one-prompt-out base share of
# that layout over the other prompts of the same layout family (seeds 16-31):  d = a + b s_p + c s_glob.
# Per-prompt rich-get-richer: b > 0.  Cross-prompt (shared-parameter) preferential attachment: c > 0.  Neutral drift:
# b = c = 0.  CI: prompt (cluster) bootstrap.
# =====================================================================================================================
FAM = {"multi": ("two_object", "color_attr", "position"), "single": ("single_object", "colors", "counting")}


def base_counts(pid, js):
    return collections.Counter(L["base"][pid][j] for j in js if C["base"][pid][j] and L["base"][pid][j] is not None)


res["E4"] = {}
mdl += ["## E4 per-prompt vs cross-prompt (global) base share as predictors of the share change", "",
        "d = a + b * (prompt's own base share) + c * (leave-one-out base share of the layout over the other prompts of the family)", "",
        "| tuned | family | rows (prompts) | b (own share) [CI] | c (global share) [CI] |", "|---|---|---|---|---|"]
for t in ("kl", "nokl", "nft"):
    for fam, tags in FAM.items():
        pids = [p for p in G150 if META[p]["tag"] in tags]
        cs = {p: base_counts(p, SEL) for p in pids}
        tot = collections.Counter()
        for p in pids:
            tot.update({k: v / max(sum(cs[p].values()), 1) for k, v in cs[p].items()})   # prompt-averaged shares
        rows = []
        for p in pids:
            s0, sL = shares_of("base", p), shares_of(t, p)
            ns = sum(cs[p].values())
            if s0 is None or sL is None or ns == 0:
                continue
            own = {k: v / ns for k, v in cs[p].items()}
            lay = set(own) | set(s0) | set(sL)
            for l in lay:
                g = (tot.get(l, 0) - own.get(l, 0)) / (len(pids) - 1)
                rows.append((p, sL.get(l, 0) - s0.get(l, 0), own.get(l, 0), g))
        P_ = sorted({r[0] for r in rows})
        byp = {p: np.array([r[1:] for r in rows if r[0] == p]) for p in P_}

        def fit(ps):
            X = np.concatenate([byp[p] for p in ps])
            A = np.c_[np.ones(len(X)), X[:, 1], X[:, 2]]
            return np.linalg.lstsq(A, X[:, 0], rcond=None)[0]

        est = fit(P_)
        rng = np.random.default_rng(0)
        bs = np.array([fit([P_[i] for i in rng.integers(0, len(P_), len(P_))]) for _ in range(B)])
        ci = lambda k: [float(est[k]), float(np.percentile(bs[:, k], 2.5)), float(np.percentile(bs[:, k], 97.5)), len(P_)]
        res["E4"][f"{t}|{fam}"] = dict(b=ci(1), c=ci(2), rows=len(rows))
        mdl.append(f"| {t} | {fam} | {len(rows)} ({len(P_)}) | {fmt(ci(1))} | {fmt(ci(2))} |")
json.dump(res, open(os.path.join(OUTD, "real_easy.json"), "w"), indent=1)
open(os.path.join(OUTD, "real_easy.md"), "w").write("\n".join(mdl) + "\n")
print("\n".join(mdl[-9:]))
