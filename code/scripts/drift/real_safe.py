"""B1 follow-up on real data: WHICH modes do the tuned GenEval models collapse onto?  CPU only, existing pools.

H-safe ("margin" / basin bias): policy-gradient updates with a smooth (shared-parameter, multi-step) model favour the
correct modes that sit far from failures (robustly verified), because the negative advantages of nearby failures also
push down the correct images that share their features.  Proxy for a mode's margin, measured on BASE images only:
the detector confidence of the required objects (min over the named classes of the top box score), and the share of
base images with extra low-confidence detections of the named classes (near-miss counts).

M1  per prompt, across modes: Spearman correlation between a mode's base margin (selection seed block) and its share
    change rho_L - rho_0 (disjoint estimation blocks), averaged over prompts with >= 3 base modes.
M2  pooled over prompts: share change by base-margin tercile within prompt.
M3  descriptive: layout part of the mode key (position / size bins, relation), base vs tuned, correct images.

python3 code/scripts/drift/real_safe.py -> results/ideas/drift/real_safe.{json,md}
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


def margin(meta, row):
    named = list(dict.fromkeys(r["class"] for r in meta.get("include", [])))
    dets = row.get("dets", {})
    confs = [dets[c][0][4] for c in named if c in dets and dets[c]]
    return min(confs) if confs else np.nan


def boot(x, seed=0):
    x = np.asarray(x, float); x = x[~np.isnan(x)]
    r = np.random.default_rng(seed)
    bs = [x[r.integers(0, len(x), len(x))].mean() for _ in range(B)]
    return [float(x.mean()), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5)), int(len(x))]


def fmt(t, d=3):
    return f"{t[0]:+.{d}f} [{t[1]:+.{d}f}, {t[2]:+.{d}f}] (P={t[3]})"


res = dict(code_sha=CODE_SHA)
mdl = ["# B1 follow-up: which modes do tuned models collapse onto? (code/scripts/drift/real_safe.py)", "", f"code_sha {CODE_SHA}; judge official GenEval; B={B}.", ""]
# labels and margins
lab, mar = {k: {} for k in MEM}, {}
for pid in G150:
    lut = {}
    for k, (m, b, n) in MEM.items():
        if not all((pid, j) in SC[k] for j in range(n)):
            continue
        keys = [md.geneval_mode_key(META[pid], SC[k][(pid, j)]) for j in range(n)]
        lab[k][pid] = np.array([-1 if x is None else lut.setdefault(x, len(lut)) for x in keys])
        if k == "base":
            mar[pid] = np.array([margin(META[pid], SC[k][(pid, j)]) for j in range(n)])
    for k in MEM:
        if pid in lab[k]:
            lab[k][pid] = (lab[k][pid], len(lut), {v: kk for kk, v in lut.items()})

S_blk, E_blk = np.arange(16, 32), np.arange(0, 16)     # margin on base seeds 16-31, shares on seeds 0-15 (disjoint)
for t in ("kl", "nokl", "nft"):
    rho_sp, terc = [], {0: [], 1: [], 2: []}
    for pid in G150:
        if pid not in lab[t] or pid not in lab["base"]:
            continue
        l0, M, _ = lab["base"][pid]; lL = lab[t][pid][0]
        ls, ms = l0[S_blk], mar[pid][S_blk]
        modes = [m for m in range(M) if (ls == m).sum() >= 1]
        if len(modes) < 3:
            continue
        mm = np.array([np.nanmean(ms[ls == m]) for m in modes])
        e0, eL = l0[E_blk], lL[E_blk]
        if (e0 >= 0).sum() == 0 or (eL >= 0).sum() == 0:
            continue
        r0 = np.array([(e0 == m).sum() for m in modes]) / (e0 >= 0).sum()
        rL = np.array([(eL == m).sum() for m in modes]) / (eL >= 0).sum()
        d = rL - r0
        if np.all(np.isnan(mm)) or np.ptp(mm) == 0 or np.ptp(d) == 0:
            continue
        rho_sp.append(spearmanr(mm, d).correlation)
        q = np.argsort(np.argsort(mm)) * 3 // len(mm)
        for g in range(3):
            terc[g].append(d[q == g].sum())
    res[t] = dict(M1_spearman=boot(rho_sp), M2={g: boot(v) for g, v in terc.items()})
mdl += ["## M1/M2 share change vs the base's detector margin of each mode (modes seen in base seeds 16-31; shares on seeds 0-15)", "",
        "| tuned | M1 mean within-prompt Spearman(margin, rho_L - rho_0) | low-margin tercile | mid | high-margin tercile |", "|---|---|---|---|---|"]
for t in ("kl", "nokl", "nft"):
    v = res[t]
    mdl.append(f"| {t} | {fmt(v['M1_spearman'])} | {fmt(v['M2'][0])} | {fmt(v['M2'][1])} | {fmt(v['M2'][2])} |")

# M3 descriptive layout
def layout(key):
    return key.split("L:")[1].split("|")[0] if key and "L:" in key else "?"

for kind in ("single_object", "two_object", "position", "colors", "counting", "color_attr"):
    tab = {}
    for k in MEM:
        c = collections.Counter()
        for pid in G150:
            if META[pid]["tag"] != kind or pid not in lab[k]:
                continue
            l, M, inv = lab[k][pid]
            for x in l[:16]:
                if x >= 0:
                    key = inv[x]
                    c[layout(key) + "|" + key.split("|")[1] if key.count("|") >= 1 and key.startswith("L:") else layout(key)] += 1
        tot = sum(c.values())
        tab[k] = {kk: v / tot for kk, v in c.most_common()} if tot else {}
    res.setdefault("M3", {})[kind] = tab
    top = sorted(set().union(*[set(list(tab[k])[:4]) for k in tab]), key=lambda z: -tab["base"].get(z, 0))
    mdl += ["", f"### M3 {kind}: share of correct images (seeds 0-15) by layout bin", "", "| layout | " + " | ".join(MEM) + " |", "|---" * (len(MEM) + 1) + "|"]
    for z in top[:8]:
        mdl.append(f"| {z} | " + " | ".join(f"{tab[k].get(z, 0):.3f}" for k in MEM) + " |")

# mean margin of correct images overall (descriptive)
mm = {}
for k, (m, b, n) in MEM.items():
    v = [margin(META[pid], SC[k][(pid, j)]) for pid in G150 for j in range(min(n, 16)) if (pid, j) in SC[k] and SC[k][(pid, j)]["correct"]]
    mm[k] = float(np.nanmean(v))
res["mean_margin_correct"] = mm
mdl += ["", "Mean detector margin (min top-box score of the named classes) of correct images: " + ", ".join(f"{k} {v:.3f}" for k, v in mm.items()), ""]
json.dump(res, open(os.path.join(OUTD, "real_safe.json"), "w"), indent=1)
open(os.path.join(OUTD, "real_safe.md"), "w").write("\n".join(mdl) + "\n")
print("\n".join(mdl))
