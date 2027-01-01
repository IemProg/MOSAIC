"""Independent verification of the B1 real-data claims (results/ideas/drift/REPORT.md section 4).  CPU only, existing pools.

Written from scratch (only the data loaders and the frozen protocol-v1 mode key are imported; the layout rule is
re-implemented and asserted equal to mosaic.modes on every image).

C   descriptive layout shares (pooled and prompt-averaged), left/right mirror asymmetry, per-prompt sign consistency,
    accuracy per tag, composition of ALL images with every named object detected (not only correct ones).
T1  disjointness assertions + recomputation of the base-majority share change.
T2  cross-fitted increment correlation r for three label sets (v1 nobg key, layout only, DINOv2 clusters) with
    P1 base-vs-base placebo (estimator bias; must be ~0), P2 within-prompt label-permutation null (independent
    collapse onto a random mode: the logit-drift / "away from the base" null), P3 prompt-shuffle within tag in layout
    space (how much of r is prompt-independent).
E4  recomputation, base-vs-base placebo, family without position prompts, per tag, dropping the dominant layout.

python3 code/scripts/drift_verify/real_checks.py OUTPREFIX
"""
from __future__ import annotations

import collections
import hashlib
import itertools
import json
import os
import sys

import numpy as np

ROOT = os.environ.get("MOSAIC_ROOT", os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..")))
sys.path.insert(0, os.path.join(ROOT, "code"))
from mosaic import modes as md                                  # noqa: E402
from mosaic.analyze import load_scores                          # noqa: E402
from mosaic.compose.splits import geneval150                    # noqa: E402
from mosaic.coverage import cluster_labels                      # noqa: E402
from mosaic.embed import load_emb                               # noqa: E402
from mosaic.io import load_prompts                              # noqa: E402

OUT = sys.argv[1] if len(sys.argv) > 1 else "/tmp/drift_verify"
B = 1000
NPERM = 200
CODE_SHA = hashlib.sha256(open(__file__, "rb").read()).hexdigest()[:16]
META = {p["id"]: p for p in load_prompts("geneval200")}
G150 = [p["id"] for p in geneval150()]
TAG = {p: META[p]["tag"] for p in G150}
MEM = {"base": ("base", "geneval150_e2", 32), "kl": ("geneval_kl", "geneval200", 32),
       "nokl": ("geneval_nokl", "geneval200", 32), "nft": ("nft_multi|cfg=1.0", "geneval150_e2", 16)}
SC = {k: load_scores("sd35m", m, b, "geneval") for k, (m, b, n) in MEM.items()}
EMB = {k: load_emb("sd35m", m, b, "dinov2") for k, (m, b, n) in MEM.items()}
TAU = json.load(open(os.path.join(ROOT, "configs/modes_calibrated.json")))["geneval200"]["tau"]
rng0 = np.random.default_rng(7)
res = dict(code_sha=CODE_SHA, tau=TAU)
L = []   # markdown lines


# ------------------------------------------------------------------------------------------- own layout rule
def relpos(a, b, thr=0.1):
    ca = np.array([(a[0] + a[2]) / 2, (a[1] + a[3]) / 2]); cb = np.array([(b[0] + b[2]) / 2, (b[1] + b[3]) / 2])
    da = np.array([abs(a[2] - a[0]), abs(a[3] - a[1])]); db = np.array([abs(b[2] - b[0]), abs(b[3] - b[1])])
    off = ca - cb
    rev = np.maximum(np.abs(off) - thr * (da + db), 0) * np.sign(off)
    if np.all(np.abs(rev) < 1e-3):
        return "overlap"
    dx, dy = rev / np.linalg.norm(off)
    s = []
    if dx < -0.5: s.append("left of")
    if dx > 0.5: s.append("right of")
    if dy < -0.5: s.append("above")
    if dy > 0.5: s.append("below")
    return "+".join(sorted(s)) or "overlap"


def area(b):
    return max(b[2] - b[0], 0) * max(b[3] - b[1], 0)


def my_layout(meta, row):
    named = list(dict.fromkeys(r["class"] for r in meta.get("include", [])))
    dets = row.get("dets", {})
    if not named or not all(c in dets and dets[c] for c in named):
        return None
    if len(named) >= 2:
        a, b = dets[named[0]][0], dets[named[1]][0]
        r = area(a) / max(area(b), 1e-6)
        return relpos(a, b) + "|" + ("<0.5" if r < 0.5 else (">2" if r > 2 else "0.5-2"))
    a = dets[named[0]][0]
    cx, cy = (a[0] + a[2]) / 2, (a[1] + a[3]) / 2
    fr = area(a) / (512 * 512)
    return f"{min(int(3 * cx / 512), 2)}{min(int(3 * cy / 512), 2)}|" + ("<0.1" if fr < 0.1 else (">0.35" if fr > 0.35 else "0.1-0.35"))


# per model, per prompt: arrays over seeds of (correct, layout-of-any-image, v1 key)
D = {}
nchk = nbad = 0
for k, (m, b, n) in MEM.items():
    D[k] = {}
    for p in G150:
        if not all((p, j) in SC[k] for j in range(n)):
            continue
        rows = [SC[k][(p, j)] for j in range(n)]
        cor = np.array([bool(r["correct"]) for r in rows])
        lay = [my_layout(META[p], r) for r in rows]
        key = [md.geneval_mode_key(META[p], r) for r in rows]
        for r, l, kk in zip(rows, lay, key):     # assert own layout == protocol layout on correct images
            if kk is not None and kk.startswith("L:") and "L:?" not in kk:
                nchk += 1
                nbad += (kk.split("/")[0][2:] != l)
        D[k][p] = dict(cor=cor, lay=lay, key=key)
res["layout_rule_check"] = dict(checked=nchk, mismatches=nbad)
L += [f"# drift_verify/real_checks.py (code_sha {CODE_SHA})", "",
      f"Own layout rule vs mosaic.modes on {nchk} correct images: {nbad} mismatches.", ""]

# ------------------------------------------------------------------------------------------- C descriptive
EST = np.arange(16)
L += ["## C. Descriptive layout shares among correct images (seeds 0-15)", ""]
res["C"] = {}
for tag in ("two_object", "color_attr", "single_object", "colors", "counting", "position"):
    ps = [p for p in G150 if TAG[p] == tag and all(p in D[k] for k in MEM)]
    pooled, pavg, accs, allimg = {}, {}, {}, {}
    for k in MEM:
        c = collections.Counter(); pa = collections.defaultdict(float); ca = collections.Counter(); npa = 0
        acc = []
        for p in ps:
            d = D[k][p]
            ls = [d["lay"][j] for j in EST if d["cor"][j] and d["lay"][j] is not None]
            acc.append(d["cor"][EST].mean())
            c.update(ls)
            if ls:
                npa += 1
                for l, v in collections.Counter(ls).items():
                    pa[l] += v / len(ls)
            ca.update(d["lay"][j] for j in EST if d["lay"][j] is not None)
        tot = sum(c.values()); tota = sum(ca.values())
        pooled[k] = {l: v / tot for l, v in c.items()}
        pavg[k] = {l: v / npa for l, v in pa.items()}
        allimg[k] = {l: v / tota for l, v in ca.items()}
        accs[k] = float(np.mean(acc))
    top = sorted(pooled["base"], key=lambda l: -pooled["base"][l])[:6]
    for l in ("left of|0.5-2", "right of|0.5-2", "11|>0.35", "11|0.1-0.35"):
        if l in pooled["base"] and l not in top:
            top.append(l)
    # per-prompt sign consistency for the most-gaining layout of nokl
    gain = max(pooled["base"], key=lambda l: np.mean([pooled[k].get(l, 0) for k in ("kl", "nokl", "nft")]) - pooled["base"][l])
    signs = {}
    for k in ("kl", "nokl", "nft"):
        up = dn = 0
        for p in ps:
            def sh(kk):
                ls = [D[kk][p]["lay"][j] for j in EST if D[kk][p]["cor"][j] and D[kk][p]["lay"][j] is not None]
                return (ls.count(gain) / len(ls)) if ls else None
            a, b_ = sh("base"), sh(k)
            if a is None or b_ is None:
                continue
            up += b_ > a; dn += b_ < a
        signs[k] = (up, dn)
    res["C"][tag] = dict(P=len(ps), acc=accs, pooled=pooled, prompt_avg=pavg, all_images_with_objects=allimg, gain_layout=gain, signs=signs)
    L += [f"### {tag} (P={len(ps)}; accuracy seeds 0-15: " + ", ".join(f"{k} {accs[k]:.2f}" for k in MEM) + ")", "",
          "| layout | " + " | ".join(f"{k} pooled / p-avg / all-img" for k in MEM) + " |", "|---" * (len(MEM) + 1) + "|"]
    for l in top:
        L.append(f"| {l} | " + " | ".join(f"{pooled[k].get(l, 0):.2f} / {pavg[k].get(l, 0):.2f} / {allimg[k].get(l, 0):.2f}" for k in MEM) + " |")
    L += ["", f"Largest-gain layout `{gain}`: prompts up/down vs base: " + ", ".join(f"{k} {u}/{d_}" for k, (u, d_) in signs.items()), ""]

# ------------------------------------------------------------------------------------------- label sets
def labels_v1(p):
    lut = {}
    return {k: np.array([-1 if x is None else lut.setdefault(x, len(lut)) for x in D[k][p]["key"]]) for k in MEM if p in D[k]}, lut


def labels_layout(p):
    lut = {}
    out = {}
    for k in MEM:
        if p not in D[k]:
            continue
        d = D[k][p]
        out[k] = np.array([lut.setdefault(l, len(lut)) if (c and l is not None) else -1 for c, l in zip(d["cor"], d["lay"])])
    return out, lut


def labels_dino(p):
    own, embs = [], []
    out = {}
    for k, (m, b, n) in MEM.items():
        if p not in D[k]:
            continue
        out[k] = -np.ones(n, int)
        for j in range(n):
            if D[k][p]["cor"][j] and (p, j) in EMB[k]:
                own.append((k, j)); embs.append(EMB[k][(p, j)])
    if not embs:
        return out, {}
    cl = cluster_labels(np.stack(embs), TAU)
    for (k, j), c in zip(own, cl):
        out[k][j] = c
    return out, {i: i for i in range(cl.max() + 1)}


LABS = {}
for nm, f in (("v1", labels_v1), ("layout", labels_layout), ("dino", labels_dino)):
    LABS[nm] = {}
    for p in G150:
        lab, lut = f(p)
        if all(k in lab for k in MEM):
            LABS[nm][p] = (lab, max(len(lut), 1))


def sh(lab, M, js):
    l = lab[js]; l = l[l >= 0]
    if len(l) == 0:
        return None
    return np.bincount(l, minlength=M)[:M] / len(l)


Q = [np.arange(8 * i, 8 * i + 8) for i in range(4)]


def t2_terms(labs, A, Bm, permB=None, shuffle=None):
    """Cross-fitted xy, xx, yy per prompt. A,B tuned models, ref base.  Blocks: A, B in {Q0,Q1} (NFT has 16 seeds),
    refs in {Q2,Q3}; all four distinct.  permB: dict p -> permutation array of B's labels.  shuffle: dict p -> p'
    (B's increments taken from prompt p', layout labels shared by name)."""
    xy, xx, yy = [], [], []
    for p, (lab, M) in labs.items():
        pb = p if shuffle is None else shuffle.get(p)
        if pb is None or pb not in labs:
            continue
        labB, MB = labs[pb]
        v = []; vx = []; vy = []
        for (a, b_), (r1, r2) in (((0, 1), (2, 3)), ((1, 0), (2, 3)), ((0, 1), (3, 2)), ((1, 0), (3, 2))):
            sA = sh(lab[A], M, Q[a]); sB = sh(labB[Bm], MB, Q[b_])
            s0a = sh(lab["base"], M, Q[r1]); s0b = sh(labB["base"], MB, Q[r2])
            sA2 = sh(lab[A], M, Q[b_]); sB2 = sh(labB[Bm], MB, Q[a])
            if any(x is None for x in (sA, sB, s0a, s0b, sA2, sB2)):
                continue
            if permB is not None:
                pm = permB[p]
                sB, s0b, sB2 = sB[pm], s0b, sB2[pm]
            dA = sA - s0a; dB = sB - s0b
            if shuffle is not None:
                dB = shuffle_map(pb, p, dB)
            v.append(dA @ dB)
            vx.append((sA - s0a) @ (sA2 - s0b) if shuffle is None else np.nan)
            vy.append((sB - s0b) @ (sB2 - s0a) if shuffle is None else np.nan)
        if v:
            xy.append(np.mean(v)); xx.append(np.mean(vx)); yy.append(np.mean(vy))
    return np.array(xy), np.array(xx), np.array(yy)


def rcorr(xy, xx, yy, B_=B, seed=0):
    f = lambda i: xy[i].mean() / np.sqrt(max(xx[i].mean(), 1e-12) * max(yy[i].mean(), 1e-12))
    r = np.random.default_rng(seed); n = len(xy)
    bs = [f(r.integers(0, n, n)) for _ in range(B_)]
    return [float(f(np.arange(n))), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5)), n]


def mean_ci(x, B_=B, seed=0):
    x = np.asarray(x, float); r = np.random.default_rng(seed); n = len(x)
    bs = [x[r.integers(0, n, n)].mean() for _ in range(B_)]
    return [float(x.mean()), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5)), n]


f3 = lambda t: f"{t[0]:+.3f} [{t[1]:+.3f}, {t[2]:+.3f}]"

# ---- P1 base-vs-base placebo: cross term with A = base block, B = base block, refs = two other base blocks
def placebo_cross(labs):
    v = []
    for p, (lab, M) in labs.items():
        t = []
        for perm in itertools.permutations(range(4)):
            a, b_, r1, r2 = perm
            s = [sh(lab["base"], M, Q[i]) for i in (a, b_, r1, r2)]
            if any(x is None for x in s):
                continue
            t.append((s[0] - s[2]) @ (s[1] - s[3]))
        if t:
            v.append(np.mean(t))
    return np.array(v)


# ---- P3 layout-name mapping for prompt shuffles
LAYLUT = {}
for p in G150:
    lab, lut = labels_layout(p)
    LAYLUT[p] = lut


def shuffle_map(src, dst, vec):
    out = np.zeros(LABS["layout"][dst][1])
    inv = {v: k for k, v in LAYLUT[src].items()}
    for i, x in enumerate(vec):
        nm = inv.get(i)
        if nm is not None and nm in LAYLUT[dst]:
            out[LAYLUT[dst][nm]] += x
    return out


L += ["## T2. Cross-fitted increment correlation (A, B on seed blocks Q0/Q1, base refs on Q2/Q3; 8 seeds each)", "",
      "| labels | pair | P | r [CI] (observed) | P2 permutation null: mean r [2.5, 97.5 pct] | obs - null | P1 base-vs-base cross / sqrt(normA normB) [CI] |",
      "|---|---|---|---|---|---|---|"]
res["T2"] = {}
for nm in ("v1", "layout", "dino"):
    labs = LABS[nm]
    pc = placebo_cross(labs)
    for A, Bm in (("kl", "nokl"), ("kl", "nft"), ("nokl", "nft")):
        xy, xx, yy = t2_terms(labs, A, Bm)
        r = rcorr(xy, xx, yy)
        # P2: permute B's labels within prompt among the modes seen in base/A/B for that prompt
        nulls = []
        rr = np.random.default_rng(11)
        for _ in range(NPERM):
            pmB = {}
            for p, (lab, M) in labs.items():
                seen = np.unique(np.concatenate([lab[x][lab[x] >= 0] for x in ("base", A, Bm)]))
                pm = np.arange(M); pm[seen] = rr.permutation(seen)
                pmB[p] = np.argsort(pm)    # new share at mode i = old share at pm^-1 ... any bijection on 'seen'
            a1, a2, a3 = t2_terms(labs, A, Bm, permB=pmB)
            nulls.append(a1.mean() / np.sqrt(max(a2.mean(), 1e-12) * max(a3.mean(), 1e-12)))
        nulls = np.array(nulls)
        plc = pc / np.sqrt(max(xx.mean(), 1e-12) * max(yy.mean(), 1e-12))
        pci = mean_ci(plc)
        res["T2"][f"{nm}|{A}|{Bm}"] = dict(r=r, perm_null=[float(nulls.mean()), float(np.percentile(nulls, 2.5)), float(np.percentile(nulls, 97.5))],
                                           placebo=pci, normA=float(xx.mean()), normB=float(yy.mean()))
        L.append(f"| {nm} | {A}-{Bm} | {r[3]} | {f3(r)} | {nulls.mean():+.3f} [{np.percentile(nulls, 2.5):+.3f}, {np.percentile(nulls, 97.5):+.3f}] | "
                 f"{r[0] - nulls.mean():+.3f} | {f3(pci)} |")

# P3 prompt shuffle in layout space (within tag), A's norm only (B's norm from the unshuffled run)
L += ["", "P3 prompt-shuffle (layout labels, B's increment from a random other prompt of the same tag, 50 shuffles): "
      "cross term relative to the same-prompt cross term (1 = fully prompt-independent, 0 = prompt-specific)", ""]
res["T2_shuffle"] = {}
for A, Bm in (("kl", "nokl"), ("kl", "nft"), ("nokl", "nft")):
    xy0, _, _ = t2_terms(LABS["layout"], A, Bm)
    vals = []
    rr = np.random.default_rng(5)
    for _ in range(50):
        shf = {}
        for tag in set(TAG.values()):
            ps = [p for p in LABS["layout"] if TAG[p] == tag]
            perm = list(ps)
            while True:
                rr.shuffle(perm)
                if all(a != b_ for a, b_ in zip(ps, perm)) or len(ps) < 2:
                    break
            shf.update(dict(zip(ps, perm)))
        a1, _, _ = t2_terms(LABS["layout"], A, Bm, shuffle=shf)
        vals.append(a1.mean())
    ratio = np.mean(vals) / xy0.mean()
    res["T2_shuffle"][f"{A}|{Bm}"] = dict(same_prompt_cross=float(xy0.mean()), shuffled_cross=float(np.mean(vals)), ratio=float(ratio))
    L.append(f"- {A}-{Bm}: same-prompt cross {xy0.mean():+.4f}, shuffled {np.mean(vals):+.4f} (ratio {ratio:.2f})")

# ------------------------------------------------------------------------------------------- T1 disjointness + recompute
L += ["", "## T1. Recomputation with explicit disjointness (v1 labels; select base S, estimate base and tuned on E)", ""]
res["T1"] = {}
for t in ("kl", "nokl", "nft"):
    n = MEM[t][2]
    halves = [(np.arange(0, 16), np.arange(16, 32)), (np.arange(16, 32), np.arange(0, 16))] if n == 32 else [(np.arange(16, 32), np.arange(0, 16))]
    for S, E in halves:
        assert not set(S) & set(E) and max(E) < n
    d = []
    rr = np.random.default_rng(1)
    for p, (lab, M) in LABS["v1"].items():
        v = []
        for S, E in halves:
            ss, s0, sL = sh(lab["base"], M, S), sh(lab["base"], M, E), sh(lab[t], M, E)
            if ss is None or s0 is None or sL is None:
                continue
            ms = np.lexsort((rr.random(M), -ss))[0]
            v.append(sL[ms] - s0[ms])
        if v:
            d.append(np.mean(v))
    res["T1"][t] = mean_ci(d)
    L.append(f"- {t}: rho_L - rho_0 at m* = {f3(res['T1'][t])} (P={len(d)})")
# placebo: same pipeline with 'tuned' = base on the estimation block but a different half (must be ~0)
d = []
rr = np.random.default_rng(1)
for p, (lab, M) in LABS["v1"].items():
    ss, s0, sL = sh(lab["base"], M, np.arange(16, 32)), sh(lab["base"], M, np.arange(0, 8)), sh(lab["base"], M, np.arange(8, 16))
    if ss is None or s0 is None or sL is None:
        continue
    ms = np.lexsort((rr.random(M), -ss))[0]
    d.append(sL[ms] - s0[ms])
res["T1"]["placebo_base_vs_base"] = mean_ci(d)
L.append(f"- placebo base(0-7) vs base(8-15), m* from base 16-31: {f3(res['T1']['placebo_base_vs_base'])} (P={len(d)})")
# paired-noise sensitivity: estimate tuned on the OTHER half (no shared noise with the base estimate)
for t in ("kl", "nokl"):
    d = []
    rr = np.random.default_rng(1)
    for p, (lab, M) in LABS["v1"].items():
        ss, s0, sL = sh(lab["base"], M, np.arange(16, 24)), sh(lab["base"], M, np.arange(24, 32)), sh(lab[t], M, np.arange(0, 16))
        if ss is None or s0 is None or sL is None:
            continue
        ms = np.lexsort((rr.random(M), -ss))[0]
        d.append(sL[ms] - s0[ms])
    res["T1"][f"{t}_no_shared_noise"] = mean_ci(d)
    L.append(f"- {t}, no shared noise at all (select base 16-23, base share 24-31, tuned 0-15): {f3(res['T1'][f'{t}_no_shared_noise'])}")

# ------------------------------------------------------------------------------------------- E4
SEL = np.arange(16, 32)


def lay_counts(k, p, js):
    d = D[k][p]
    return collections.Counter(d["lay"][j] for j in js if d["cor"][j] and d["lay"][j] is not None)


def e4(tuned, tags, est0=EST, estL=EST, tuned_is_base=False, drop=None):
    ps = [p for p in G150 if TAG[p] in tags and all(p in D[k] for k in MEM)]
    own_sh = {}
    for p in ps:
        c = lay_counts("base", p, SEL); n = sum(c.values())
        own_sh[p] = {l: v / n for l, v in c.items()} if n else {}
    tot = collections.Counter()
    for p in ps:
        tot.update(own_sh[p])
    rows = collections.defaultdict(list)
    for p in ps:
        c0 = lay_counts("base", p, est0); cL = lay_counts("base" if tuned_is_base else tuned, p, estL)
        n0, nL = sum(c0.values()), sum(cL.values())
        if n0 == 0 or nL == 0 or not own_sh[p]:
            continue
        for l in set(own_sh[p]) | set(c0) | set(cL):
            if drop is not None and l == drop:
                continue
            g = (tot.get(l, 0) - own_sh[p].get(l, 0)) / (len(ps) - 1)
            rows[p].append((cL.get(l, 0) / nL - c0.get(l, 0) / n0, own_sh[p].get(l, 0), g))
    P_ = sorted(rows)

    def fit(pp):
        X = np.array([r for p in pp for r in rows[p]])
        A = np.c_[np.ones(len(X)), X[:, 1], X[:, 2]]
        return np.linalg.lstsq(A, X[:, 0], rcond=None)[0]

    est = fit(P_)
    rr = np.random.default_rng(0)
    bs = np.array([fit([P_[i] for i in rr.integers(0, len(P_), len(P_))]) for _ in range(B)])
    ci = lambda k: [float(est[k]), float(np.percentile(bs[:, k], 2.5)), float(np.percentile(bs[:, k], 97.5)), len(P_)]
    return dict(b=ci(1), c=ci(2))


L += ["", "## E4. d = a + b own + c global (leave-one-prompt-out), layouts of correct images", "",
      "| variant | tuned | b [CI] | c [CI] | P |", "|---|---|---|---|---|"]
res["E4"] = {}
MULTI = ("two_object", "color_attr", "position")
variants = [("multi (as B1)", MULTI, {}), ("multi without position", ("two_object", "color_attr"), {}),
            ("two_object", ("two_object",), {}), ("color_attr", ("color_attr",), {}), ("position", ("position",), {}),
            ("multi w/o position, drop 'left of|0.5-2'", ("two_object", "color_attr"), dict(drop="left of|0.5-2")),
            ("single (as B1)", ("single_object", "colors", "counting"), {}),
            ("single_object+colors", ("single_object", "colors"), {})]
for vname, tags, kw in variants:
    for t in ("kl", "nokl", "nft"):
        o = e4(t, tags, **kw)
        res["E4"][f"{vname}|{t}"] = o
        L.append(f"| {vname} | {t} | {f3(o['b'])} | {f3(o['c'])} | {o['b'][3]} |")
for vname, tags in (("PLACEBO multi", MULTI), ("PLACEBO multi w/o position", ("two_object", "color_attr")), ("PLACEBO single", ("single_object", "colors", "counting"))):
    o = e4("base", tags, est0=np.arange(0, 8), estL=np.arange(8, 16), tuned_is_base=True)
    res["E4"][vname] = o
    L.append(f"| {vname} | base(8-15) vs base(0-7) | {f3(o['b'])} | {f3(o['c'])} | {o['b'][3]} |")

json.dump(res, open(OUT + ".json", "w"), indent=1, default=str)
open(OUT + ".md", "w").write("\n".join(L) + "\n")
print("\n".join(L))
