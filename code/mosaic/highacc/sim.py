"""CPU Monte-Carlo evaluation of seed selection (H1) and independent-verifier filtering (H2) from extended paired-seed
pools, with the reference knobs / compositions, on WS-C's fixed GenEval150 dev/test split (shared selection rule).

Why simulation is exact: every method here only decides WHICH seeds are finished and shown. A finished seed runs its
own ODE trajectory, so the shown image is the pool image of that seed (the online sampler, mosaic.highacc.preview
online, reproduces pool images up to bf16 batch-composition noise; checked in the smoke test). Grid metrics are then
computed exactly on the pool's verdicts / modes; R Monte-Carlo draws of the candidate seeds per prompt give the
expected value (per-prompt means), and CIs are paired bootstraps over test prompts (B = 1000).

Grid of k tiles, per verifier V in {geneval (detector), softtifa (held-out Qwen3-VL-8B)}:
  coverage = number of distinct correct modes (frozen protocol v1 keys, modes_v1_nobg), accuracy = share of correct
  tiles, pass = any correct. With V = softtifa the correctness gate is Soft-TIFA and the mode keys are still protocol v1.
Seeds of different members in one grid are disjoint (no two tiles share an initial noise).

Methods (part = one member with a budget; a config = one or more parts):
  plain    b random seeds
  sel      H1: block-prefix farthest-point selection of b among m*b candidates on a feature
           (dino@p, lat8@p = preview after p steps; owl@p = OWLv2/SigLIP layout-colour feature of the preview;
           dinoF / owlF = of the finished image (all candidates finished: NFE 80 m b); geF = EVALUATION detector
           feature of the finished image: a non-deployable CEILING, reported apart). qw > 0 adds qw * OWL soft verdict
           of the preview to the objective (quality-aware selection).
  filt     H2: best-of-m per slot by the independent verifier (OWLv2 + SigLIP soft verdict) + beta * novelty
           (min distance to tiles already in the grid, feature dinoF or owlF). On L this is the filtered best-of-N LoRA.
  selfilt  H1+H2: per block, preview-select f*|b| of m*|b| candidates, finish them, keep |b| by verifier + novelty.
NFE (S = 40 steps, CFG = 2 evaluations per step): plain 80 b; sel 2 p m b + 2 (S - p) b (finals: 80 m b);
filt 80 m b; selfilt 2 p m b + 2 (S - p) f b. Preview decodes and verifier calls are counted apart ("aux").

python -m mosaic.highacc.sim --L geneval_nokl --exp sim_nokl [--R 200] [--quick]
-> results/highacc/<exp>/{summary.json, perprompt_test.npz, REPORT_<exp>.md}
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from multiprocessing import Pool

import numpy as np

from .. import modes as md
from ..analyze import load_scores
from ..compose.grid_eval import boot_ci
from ..compose.splits import split_ids
from ..embed import load_emb
from ..io import load_prompts, read_jsonl
from ..metrics.verifier_analysis import load_v
from ..paths import RESULTS, ROOT
from ..tags import member_tag
from . import select as S
from .verifier_owl import load_owl

KS = (4, 8, 16)
STEPS = 40
VERIFIERS = ("geneval", "softtifa")


def pools_for(L):
    """member -> list of (bench tag, j_lo, j_hi) of its paired-seed images."""
    return {
        L: [("", 0, 32), ("ha", 32, 64)],
        "base": [("", 0, 32)],
        f"tsw:{L}|tau=0.2": [("", 0, 16), ("ha", 16, 32)],
        f"{L}|a=0.5": [("", 0, 16), ("ha", 16, 32)],
    }


def knob_members(L):
    """E2 single-model members (n = 16, j < 16) used as references (best knob, {X, L})."""
    ks = [f"{L}|a=0.25", f"{L}|a=0.5", f"{L}|a=0.75", f"{L}|cads=0.1", f"{L}|pg=0.02", f"{L}|pg=0.05", f"{L}|eta=0.8",
          f"{L}|cfg=3", f"{L}|cfg=7", f"{L}|ig=0.2-0.8", f"tsw:{L}|tau=0.2", f"tsw:{L}|tau=0.4,rev=1", f"tsw:{L}|tau=0.2,rev=1",
          f"vmix:{L}|a=0.5", f"tsw:{L}|tau=0.4", f"tsw:{L}|tau=0.6", f"tsw:{L}|tau=0.6,rev=1", f"{L}|a=1.25"]
    return ks


def preview_source(member, L, p):
    """Previews of time-switch tiles at p <= switch step are the base sampler's previews of the same seed."""
    if member.startswith("tsw:") and "rev" not in member and p <= int(round(float(member.split("tau=")[1]) * STEPS)):
        return "base"
    return member


# ====================================================================== data
class MemberPrompt:
    __slots__ = ("js", "cor", "lab", "owl_cor", "owl_soft", "dinoF", "owlF", "geF", "prev")


class Data:
    def __init__(self, L, ids, members: dict, P=(4, 8, 12, 16), bench="geneval200", family="sd35m", log=print):
        from .preview import load_previews
        self.L, self.ids, self.P = L, list(ids), tuple(P)
        meta = {p["id"]: p for p in load_prompts(bench)}
        self.meta = meta
        self.mp = {}                # (member, prompt index) -> MemberPrompt
        self.avail = {}             # member -> set of available fields
        luts = {v: [dict() for _ in ids] for v in VERIFIERS}
        prev_cache = {}
        for m, ranges in members.items():
            ge, st, owl, emb = {}, {}, {}, {}
            for tag, lo, hi in ranges:
                g = load_scores(family, m, bench, "geneval", tag)
                s = load_v(family, m, bench + (f"__{tag}" if tag else ""), "softtifa_qwen3vl")
                o = load_owl(family, m, bench, tag)
                e = load_emb(family, m, bench, "dinov2", tag) or {}
                for d_src, d_dst in ((g, ge), (s, st), (o, owl), (e, emb)):
                    d_dst.update({k: v for k, v in d_src.items() if lo <= k[1] < hi})
            js = [j for tag, lo, hi in ranges for j in range(lo, hi)]
            need = [(pid, j) for pid in ids for j in js]
            have = {f: all(k in d for k in need) for f, d in (("geneval", ge), ("softtifa", st), ("owl", owl), ("dinoF", emb))}
            if not have["geneval"]:
                # fall back to the largest complete prefix of seeds (e.g. extension not sampled yet)
                js2 = [j for j in js if all((pid, j) in ge for pid in ids)]
                cut = 0
                while cut < len(js2) and js2[cut] == js[cut]:
                    cut += 1
                js = js[:cut]
                need = [(pid, j) for pid in ids for j in js]
                have = {f: all(k in d for k in need) for f, d in (("geneval", ge), ("softtifa", st), ("owl", owl), ("dinoF", emb))}
                log(f"[sim] {m}: geneval verdicts complete only for j < {cut}; using n = {len(js)}")
            if not js:
                log(f"[sim] {m}: no complete pool, skipped")
                continue
            fields = {f for f, ok in have.items() if ok}
            # previews (per p): dino / lat8 from npz, OWL verdict + layout from scores_owl_p<p>
            prev = {}
            for p in self.P:
                src = member_tag(preview_source(m, L, p))
                if src not in prev_cache:
                    prev_cache[src] = load_previews(src, bench)
                pv, _ = prev_cache[src]
                if all(k in pv and p in pv[k]["P"] for k in need):
                    prev[p] = {"dino": pv, "lat8": pv}
                    fields |= {f"dino@{p}", f"lat8@{p}"}
                op = os.path.join(RESULTS, "highacc", "verifier_owl", "previews", src, bench, f"scores_owl_p{p}.jsonl")
                if os.path.exists(op):
                    ow = {(r["id"], r["j"]): r for r in read_jsonl(op)}
                    if all(k in ow for k in need):
                        prev.setdefault(p, {})["owl"] = ow
                        fields.add(f"owl@{p}")
            self.avail[m] = fields
            for pi, pid in enumerate(ids):
                x = MemberPrompt()
                x.js = np.array(js)
                x.cor, x.lab = {}, {}
                for v, src in (("geneval", ge), ("softtifa", st)):
                    if v not in fields:
                        continue
                    cor, lab = [], []
                    for j in js:
                        r = ge[(pid, j)]
                        c = bool(src[(pid, j)]["correct"])
                        key = md.geneval_mode_key(meta[pid], dict(r, correct=c))
                        cor.append(c)
                        lab.append(-1 if key is None else luts[v][pi].setdefault(key, len(luts[v][pi])))
                    x.cor[v], x.lab[v] = np.array(cor), np.array(lab)
                if "owl" in fields:
                    x.owl_cor = np.array([bool(owl[(pid, j)]["correct"]) for j in js])
                    x.owl_soft = np.array([float(owl[(pid, j)]["soft"]) for j in js])
                    x.owlF = np.stack([S.layout_feature(meta[pid], owl[(pid, j)]["top"], owl[(pid, j)].get("colp")) for j in js])
                if "dinoF" in fields:
                    E = np.stack([emb[(pid, j)].astype(np.float64) for j in js])
                    x.dinoF = E / np.linalg.norm(E, axis=1, keepdims=True)
                x.geF = np.stack([S.layout_feature(meta[pid], {c: v[0] for c, v in ge[(pid, j)].get("dets", {}).items()},
                                                   md._sig_colours(ge[(pid, j)].get("sig", ""))) for j in js])
                x.prev = {}
                for p, d in prev.items():
                    e = {}
                    if "dino" in d:
                        e["dino"] = np.stack([d["dino"][(pid, j)]["dino"][d["dino"][(pid, j)]["P"].index(p)].astype(np.float64) for j in js])
                        e["lat8"] = np.stack([d["lat8"][(pid, j)]["lat8"][d["lat8"][(pid, j)]["P"].index(p)].astype(np.float64) for j in js])
                    if "owl" in d:
                        ow = d["owl"]
                        e["owl"] = np.stack([S.layout_feature(meta[pid], ow[(pid, j)]["top"], ow[(pid, j)].get("colp")) for j in js])
                        e["owlq"] = np.array([float(ow[(pid, j)]["soft"]) for j in js])
                    x.prev[p] = e
                self.mp[(m, pi)] = x
            log(f"[sim] {m}: n = {len(js)}, fields = {sorted(fields)}")

    def n(self, m):
        return len(self.mp[(m, 0)].js)


# ====================================================================== features and pickers
def feature(x: MemberPrompt, feat: str):
    """-> (matrix (n, d), distance kind 'cos' | 'euc')"""
    if feat == "dinoF":
        return x.dinoF, "cos"
    if feat == "owlF":
        return x.owlF, "euc"
    if feat == "geF":
        return x.geF, "euc"
    name, p = feat.split("@")
    p = int(p)
    return x.prev[p][name], ("euc" if name == "owl" else "cos")


def feat_p(feat):
    return int(feat.split("@")[1]) if "@" in feat else None


def min_dist(Xc, R, kind):
    if R is None or len(R) == 0:
        return np.full(len(Xc), np.inf)
    if kind == "cos":
        A = Xc / (np.linalg.norm(Xc, axis=1, keepdims=True) + 1e-12)
        B = R / (np.linalg.norm(R, axis=1, keepdims=True) + 1e-12)
        return (1.0 - A @ B.T).min(1)
    return np.linalg.norm(Xc[:, None, :] - R[None], axis=-1).min(1)


def greedy(Xc, n_pick, R, kind, score=None, beta=1.0):
    """Greedy picks maximising score + beta * min distance to R (+ earlier picks); empty R -> first by score / index 0."""
    n = len(Xc)
    if n_pick >= n:
        return list(range(n))
    md_ = min_dist(Xc, R, kind)
    picked, avail = [], np.ones(n, bool)
    for _ in range(n_pick):
        if not np.isfinite(md_).any():
            obj = np.asarray(score, float).copy() if score is not None else -np.arange(n, dtype=float)
        else:
            d = np.where(np.isfinite(md_), md_, 0.0)
            obj = beta * d if score is None else np.asarray(score, float) + beta * d
        obj = np.where(avail, obj, -np.inf)
        i = int(np.argmax(obj))
        picked.append(i)
        avail[i] = False
        md_ = np.minimum(md_, min_dist(Xc, Xc[i:i + 1], kind))
    return picked


# ====================================================================== configs
def part_nfe(part, b):
    meth, m = part["method"], part.get("m", 1)
    if meth == "plain" or b == 0:
        return 2 * STEPS * b
    if meth == "sel":
        p = feat_p(part["feat"])
        return 2 * STEPS * m * b if p is None else 2 * (p * m * b + (STEPS - p) * b)
    if meth == "filt":
        return 2 * STEPS * m * b
    if meth == "selfilt":
        p = feat_p(part["feat"])
        return 2 * (p * m * b + (STEPS - p) * part["f"] * b)
    raise ValueError(meth)


def part_aux(part, b):
    meth, m = part["method"], part.get("m", 1)
    if meth == "plain":
        return 0
    if meth == "sel":
        return m * b
    if meth == "filt":
        return m * b
    return m * b + part["f"] * b


def cfg_nfe(cfg, k):
    return sum(part_nfe(pt, b) for pt, b in zip(cfg["parts"], cfg["budget"][k]))


def cfg_needs(cfg):
    need = []
    for pt in cfg["parts"]:
        if "feat" in pt:
            need.append((pt["member"], pt["feat"] if pt["feat"] not in ("geF",) else "geneval"))
        if pt.get("featF"):
            need.append((pt["member"], pt["featF"]))
        if pt["method"] in ("filt", "selfilt") or pt.get("qw", 0) > 0:
            need.append((pt["member"], "owl" if pt["method"] != "sel" else f"owl@{feat_p(pt['feat'])}"))
        need.append((pt["member"], "geneval"))
    return need


def cfg_name(cfg):
    out = []
    for pt, in zip(cfg["parts"]):
        s = f"{pt['method']}:{pt['member']}"
        for key in ("feat", "m", "f", "beta", "qw", "featF"):
            if key in pt and pt[key] not in (None, 0, 0.0) and not (key == "m" and pt[key] == 1):
                s += f",{key}={pt[key]}"
        out.append(s)
    b = cfg.get("budget_name", "")
    return " + ".join(out) + (f" [{b}]" if b else "")


# ====================================================================== realisation
def run_part(x: MemberPrompt, part, b, chosen_feats, used_js, rng):
    """Fill b slots of one part. chosen_feats: dict feat -> list of vectors of tiles already in the grid (any member).
    Returns local pool indices of the chosen tiles (in order)."""
    meth, m = part["method"], part.get("m", 1)
    free = np.array([i for i in range(len(x.js)) if x.js[i] not in used_js])
    if meth == "plain" or b == 0:
        need = b
    elif meth in ("sel", "filt", "selfilt"):
        need = m * b
    if need > len(free):
        return None
    cand = rng.permutation(free)[:need]
    if meth == "plain" or b == 0:
        return list(cand)
    if meth == "sel":
        X, kind = feature(x, part["feat"])
        R = np.array(chosen_feats.get(part["feat"], [])) if chosen_feats.get(part["feat"]) else None
        score = None
        if part.get("qw", 0) > 0:
            score = part["qw"] * x.prev[feat_p(part["feat"])]["owlq"][cand]
        loc = greedy(X[cand], b, R, kind, score=score, beta=1.0)
        return [int(cand[i]) for i in loc]
    if meth == "filt":
        Xf, kind = feature(x, part.get("featF", "dinoF"))
        out = []
        R = list(chosen_feats.get(part.get("featF", "dinoF"), []))
        for s in range(b):
            c = cand[s * m:(s + 1) * m]
            d = min_dist(Xf[c], np.array(R) if R else None, kind)
            d = np.where(np.isfinite(d), d, 0.0)
            i = int(c[int(np.argmax(x.owl_soft[c] + part.get("beta", 0.0) * d))])
            out.append(i)
            R.append(Xf[i])
        return out
    if meth == "selfilt":
        X, kind = feature(x, part["feat"])
        Xf, kindf = feature(x, part.get("featF", "dinoF"))
        f = part["f"]
        R = np.array(chosen_feats[part["feat"]]) if chosen_feats.get(part["feat"]) else None
        loc = greedy(X[cand], f * b, R, kind)
        fin = cand[loc]
        RF = np.array(chosen_feats[part.get("featF", "dinoF")]) if chosen_feats.get(part.get("featF", "dinoF")) else None
        loc2 = greedy(Xf[fin], b, RF, kindf, score=x.owl_soft[fin], beta=part.get("beta", 0.0))
        return [int(fin[i]) for i in loc2]
    raise ValueError(meth)


def grid_metrics(D, pi, tiles, v):
    labs, cors = [], []
    for m, i in tiles:
        x = D.mp[(m, pi)]
        labs.append(x.lab[v][i]); cors.append(x.cor[v][i])
    cors = np.array(cors)
    labs = np.array(labs)
    return len(set(labs[cors & (labs >= 0)])), float(cors.mean()), float(cors.any())


FEATS_TRACK = ("dinoF", "owlF", "geF") + tuple(f"{a}@{p}" for a in ("dino", "lat8", "owl") for p in (4, 8, 12, 16))


def realise(D, pi, cfg, rng):
    """-> {k: tiles [(member, local idx)]} or None if infeasible. Single prefix-capable part: one realisation serves
    every k (blocks); otherwise one realisation per k."""
    out = {}
    prefix = len(cfg["parts"]) == 1 and cfg.get("prefix", True)
    if prefix:
        pt = cfg["parts"][0]
        x = D.mp[(pt["member"], pi)]
        tiles, feats, used = [], {}, set()
        for k_cum, bsz in zip((4, 8, 16), S.BLOCKS):
            loc = run_part(x, pt, bsz, feats, used, rng)
            if loc is None:
                break
            for i in loc:
                tiles.append((pt["member"], i))
                used.add(int(x.js[i]))
                for f in FEATS_TRACK:
                    try:
                        feats.setdefault(f, []).append(feature(x, f)[0][i])
                    except (KeyError, TypeError, AttributeError, ValueError):
                        pass
            out[k_cum] = list(tiles)
        return out
    for k in KS:
        bud = cfg["budget"].get(k)
        if bud is None:
            continue
        tiles, feats, used, ok = [], {}, set(), True
        for pt, b in zip(cfg["parts"], bud):
            x = D.mp[(pt["member"], pi)]
            loc = run_part(x, pt, b, feats, used, rng)
            if loc is None:
                ok = False
                break
            for i in loc:
                tiles.append((pt["member"], i))
                used.add(int(x.js[i]))
                for f in FEATS_TRACK:
                    try:
                        feats.setdefault(f, []).append(feature(x, f)[0][i])
                    except (KeyError, TypeError, AttributeError, ValueError):
                        pass
        if ok:
            out[k] = tiles
    return out


_D = None


def _eval_cfg(args):
    cfg, R, seed = args
    D = _D
    P = len(D.ids)
    res = {v: {k: np.zeros((P, 3)) for k in KS} for v in VERIFIERS}
    okk = {k: True for k in KS}
    h = int(hashlib.sha256(cfg_name(cfg).encode()).hexdigest()[:8], 16)
    for pi in range(P):
        rng = np.random.default_rng([seed, h, pi])
        acc = {v: {k: [] for k in KS} for v in VERIFIERS}
        for _ in range(R):
            g = realise(D, pi, cfg, rng)
            for k in KS:
                if k not in g:
                    okk[k] = False
                    continue
                for v in VERIFIERS:
                    if all(v in D.mp[(pt["member"], pi)].cor for pt in cfg["parts"]):
                        acc[v][k].append(grid_metrics(D, pi, g[k], v))
        for v in VERIFIERS:
            for k in KS:
                if acc[v][k]:
                    res[v][k][pi] = np.mean(acc[v][k], 0)
                else:
                    res[v][k][pi] = np.nan
    return cfg_name(cfg), {v: {k: (res[v][k] if okk[k] and not np.isnan(res[v][k]).any() else None) for k in KS} for v in VERIFIERS}


# ====================================================================== config menu
def single(member, method="plain", family=None, **kw):
    pt = dict(member=member, method=method, **kw)
    return dict(parts=[pt], budget={k: (k,) for k in KS}, family=family)


def mix(parts, budgets: dict, family, name=""):
    return dict(parts=parts, budget=budgets, family=family, prefix=False, budget_name=name)


def extra_menu(D, L, extras, family):
    """New sampled members (early window / prompt variants): alone, {extra, L} and {extra, sel L} grids."""
    cfgs = []
    for x in extras:
        if x not in D.avail:
            continue
        cfgs.append(single(x, family=family))
        for a in range(1, 4):
            bud = {k: (k * a // 4, k - k * a // 4) for k in KS}
            cfgs.append(mix([dict(member=x, method="plain"), dict(member=L, method="plain")], bud, f"{family} + L", f"{a}/4 X"))
            for fl in ("owl@16", "owl@8"):
                if fl in D.avail.get(L, set()):
                    cfgs.append(mix([dict(member=x, method="plain"), dict(member=L, method="sel", feat=fl, m=2)], bud,
                                    f"{family} + sel L", f"{a}/4 X"))
                    break
    return cfgs


def compositions4(n_members):
    """Quarter shares summing to 4 over n_members (each >= 1)."""
    from itertools import product
    return [c for c in product(range(1, 5), repeat=n_members) if sum(c) == 4]


def mosaic_menu(D, L, h_parts=()):
    """Naive mixing {L, B}; MOSAIC = accuracy-targeted corridor portfolio (<= 3 plain corridor members, quarter shares,
    the WS-A menu restricted to what is sampled here); MOSAIC + H = an H member (preview selection) as an extra menu item."""
    from itertools import combinations
    corridor = [m for m in (f"{L}|a=0.25", f"{L}|a=0.5", f"{L}|a=0.75", L, "base", f"tsw:{L}|tau=0.2", f"tsw:{L}|tau=0.4",
                            f"tsw:{L}|tau=0.6", f"tsw:{L}|tau=0.2,rev=1", f"tsw:{L}|tau=0.4,rev=1", f"tsw:{L}|tau=0.6,rev=1",
                            f"{L}|a=1.25") if m in D.avail]
    cfgs = []

    def bud(shares):
        out = {}
        for k in KS:
            b = [k * s // 4 for s in shares]
            b[-1] += k - sum(b)
            out[k] = tuple(b)
        return out
    for a in range(1, 4):
        cfgs.append(mix([dict(member="base", method="plain"), dict(member=L, method="plain")], bud((a, 4 - a)), "naive mixing {L,B}",
                        f"{a}/4 B"))
    for r in (2, 3):
        for ms in combinations(corridor, r):
            for sh in compositions4(r):
                cfgs.append(mix([dict(member=m, method="plain") for m in ms], bud(sh), "MOSAIC (corridor portfolio)",
                                "/".join(map(str, sh))))
    for hp in h_parts:
        for r in (1, 2):
            for ms in combinations([m for m in corridor if m != hp["member"]], r):
                for sh in compositions4(r + 1):
                    parts = [dict(hp)] + [dict(member=m, method="plain") for m in ms]
                    cfgs.append(mix(parts, bud(sh), "MOSAIC + H (H member in the menu)", "/".join(map(str, sh))))
    return cfgs


def menu(D, L, quick=False, exclude=()):
    T = f"tsw:{L}|tau=0.2"
    A5 = f"{L}|a=0.5"
    cfgs = []
    Ps = (8, 16) if quick else (4, 8, 12, 16)
    # references: every single member plain (L, knobs, base, T0.2, a0.5)
    for m in D.avail:
        if m in exclude:
            continue
        cfgs.append(single(m, family="knob" if m not in ("base",) else "base"))
    # {X, L} plain mixes (WS-A's best high-accuracy composition) and hybrid {L, T0.2}
    for X in [m for m in D.avail if m not in (L, "base") and m not in exclude]:
        for a in range(1, 4):
            bud = {k: (k * a // 4, k - k * a // 4) for k in KS}
            cfgs.append(mix([dict(member=X, method="plain"), dict(member=L, method="plain")], bud, "{X,L}", f"{a}/4 X"))
    # H1: preview selection on L / T0.2 / a0.5
    for m in [L, T, A5]:
        if m not in D.avail:
            continue
        for feat in ["dino", "lat8", "owl"]:
            for p in Ps:
                if m == T and p > 8:
                    continue
                f = f"{feat}@{p}"
                if f not in D.avail[m]:
                    continue
                for mm in (2, 4):
                    cfgs.append(single(m, "sel", family=f"H1 sel[{m}]", feat=f, m=mm))
                    if feat == "owl":
                        cfgs.append(single(m, "sel", family=f"H1 sel[{m}]", feat=f, m=mm, qw=1.0))
        for feat in ["dinoF", "owlF"]:
            if feat in D.avail[m] or (feat == "owlF" and "owl" in D.avail[m]):
                for mm in (2, 4):
                    cfgs.append(single(m, "sel", family=f"H1 final-sel[{m}] (full NFE)", feat=feat, m=mm))
        for mm in (2, 4):
            cfgs.append(single(m, "sel", family=f"CEILING eval-detector sel[{m}]", feat="geF", m=mm))
    # H2: independent-verifier filtering (best-of-m per slot) on L (= filtered BoN-LoRA), T0.2, a0.5, base
    for m in [L, T, A5, "base"]:
        if m not in D.avail or "owl" not in D.avail[m]:
            continue
        for mm in (2, 4):
            for beta in (0.0, 0.5, 1.0):
                for featF in ("dinoF", "owlF"):
                    if beta == 0 and featF == "owlF":
                        continue
                    cfgs.append(single(m, "filt", family=f"H2 filt[{m}]", m=mm, beta=beta, featF=featF))
    # H1+H2: preview select 2|b| of m|b|, finish, keep |b| by verifier + novelty
    for m in [L, T]:
        if m not in D.avail or "owl" not in D.avail[m]:
            continue
        for p in ((8, 16) if m == L else (8,)):
            for feat in ("owl", "dino"):
                f = f"{feat}@{p}"
                if f not in D.avail[m]:
                    continue
                for mm, ff in ((4, 2), (2, 1)):
                    cfgs.append(single(m, "selfilt", family=f"H1+H2 selfilt[{m}]", feat=f, m=mm, f=ff, beta=1.0, featF="owlF"))
    # mixes of H-methods: {sel-L, sel-T0.2} and {a0.5 / a0.25 plain, sel-L}
    for fl in ("owl@8", "owl@16", "dino@8"):
        if fl not in D.avail.get(L, set()):
            continue
        for ft in ("owl@8",):
            if T not in D.avail or ft not in D.avail[T]:
                continue
            for a in (1, 2):
                bud = {k: (k - k * a // 4, k * a // 4) for k in KS}
                cfgs.append(mix([dict(member=L, method="sel", feat=fl, m=2), dict(member=T, method="sel", feat=ft, m=2)], bud,
                                "H mix {sel L, sel T0.2}", f"{a}/4 T"))
        for X in (f"{L}|a=0.25", A5):
            if X not in D.avail:
                continue
            for a in (1, 2):
                bud = {k: (k * a // 4, k - k * a // 4) for k in KS}
                cfgs.append(mix([dict(member=X, method="plain"), dict(member=L, method="sel", feat=fl, m=2)], bud,
                                "H mix {X, sel L}", f"{a}/4 X"))
    # drop configs whose inputs are missing
    ok = []
    for c in cfgs:
        good = True
        for m, f in cfg_needs(c):
            if m not in D.avail:
                good = False
            elif f.startswith("owl@") or f.startswith("dino@") or f.startswith("lat8@"):
                good &= f in D.avail[m]
            elif f in ("owl", "owlF"):
                good &= "owl" in D.avail[m]
            elif f == "dinoF":
                good &= "dinoF" in D.avail[m]
        if good:
            ok.append(c)
    return ok


# ====================================================================== rule + report
def choose(T, fam_cfgs, dev, k, v, t):
    best, bv = None, -np.inf
    for c in fam_cfgs:
        X = T[c][v][k]
        if X is None:
            continue
        if X[dev, 1].mean() >= t - 1e-12 and X[dev, 0].mean() > bv:
            best, bv = c, X[dev, 0].mean()
    return best


def evaluate(T, fams, cfg_by, dev, test, L, B=1000, thresholds=(None, 0.86, 0.88, 0.90, 0.91, 0.92, 0.93, 0.94, 0.95)):
    out = {}
    Lname = cfg_name(single(L))
    for v in VERIFIERS:
        out[v] = {}
        for k in KS:
            if T[Lname][v][k] is None:
                continue
            accL = float(T[Lname][v][k][dev, 1].mean())
            rows = {}
            ts = list(thresholds) + [("L-1", accL - 0.01), ("L-2", accL - 0.02), ("L-3", accL - 0.03)]
            for t in ts:
                tname, tval = (t if isinstance(t, tuple) else (("u" if t is None else f"{t:.2f}"), (-1 if t is None else t)))
                ch = {f: choose(T, cs, dev, k, v, tval) for f, cs in fams.items()}
                refs = {}
                for f, c in ch.items():
                    if c is None:
                        continue
                    X = T[c][v][k]
                    refs[f] = X
                    rows.setdefault(tname, {})[f] = dict(choice=c, nfe=cfg_nfe(cfg_by[c], k), nfe_per_tile=cfg_nfe(cfg_by[c], k) / k,
                                                        cov=boot_ci(X[test, 0], B), acc=boot_ci(X[test, 1], B), pass_k=boot_ci(X[test, 2], B))
                for ref in ("L", "best knob", "{X,L}", "MOSAIC (corridor portfolio)", "naive mixing {L,B}"):
                    if ref not in refs:
                        continue
                    for f in refs:
                        if f in ("L", "knob", "base", ref):
                            continue
                        rows[tname][f][f"d_cov_vs_{ref}"] = boot_ci(refs[f][test, 0] - refs[ref][test, 0], B)
                        rows[tname][f][f"d_acc_vs_{ref}"] = boot_ci(refs[f][test, 1] - refs[ref][test, 1], B)
            out[v][str(k)] = dict(acc_L_dev=accL, by_threshold=rows)
    return out


def code_sha():
    files = sorted([os.path.join("mosaic", "highacc", f) for f in os.listdir(os.path.join(ROOT, "code", "mosaic", "highacc"))
                    if f.endswith(".py")] + ["mosaic/modes.py", "mosaic/compose/grid_eval.py", "mosaic/compose/splits.py",
                                             "mosaic/analyze.py", "mosaic/metrics/verifier_analysis.py"])
    h = hashlib.sha256()
    for f in files:
        h.update(f.encode())
        h.update(open(os.path.join(ROOT, "code", f), "rb").read())
    h.update(open(md.MODES_YAML, "rb").read())
    return h.hexdigest()[:16], files


def main(argv=None):
    global _D
    ap = argparse.ArgumentParser()
    ap.add_argument("--L", required=True)
    ap.add_argument("--exp", required=True)
    ap.add_argument("--R", type=int, default=200)
    ap.add_argument("--B", type=int, default=1000)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--no_knobs", action="store_true")
    ap.add_argument("--extra", default="", help="';'-separated extra sampled members (n = 16, j < 16)")
    ap.add_argument("--extra_family", default="H3 early-window")
    ap.add_argument("--only_extra", action="store_true", help="menu = references + extras only (skip H1/H2 configs)")
    ap.add_argument("--mosaic", action="store_true", help="add naive mixing, MOSAIC corridor portfolio and MOSAIC + H families")
    ap.add_argument("--eval_split", default="devtest", choices=["devtest", "dev"],
                    help="dev = screening on dev prompts only (members sampled on dev); choices reported in-sample")
    a = ap.parse_args(argv)
    t0 = time.time()
    sp = split_ids()
    if a.eval_split == "dev":
        ids = sp["dev"]
        dev = test = np.arange(len(ids))
    else:
        ids = sp["dev"] + sp["test"]
        dev, test = np.arange(len(sp["dev"])), np.arange(len(sp["dev"]), len(ids))
    members = pools_for(a.L)
    if not a.no_knobs:
        for m in knob_members(a.L):
            members.setdefault(m, [("", 0, 16)])
    extras = [x.strip() for x in a.extra.split(";") if x.strip()]
    for x in extras:
        members[x] = [("", 0, 16)]
    D = Data(a.L, ids, members)
    _D = D
    ex = set(extras)
    cfgs = [] if a.only_extra else menu(D, a.L, a.quick, ex)
    if a.only_extra:
        base_menu = menu(D, a.L, True, ex)
        cfgs += [c for c in base_menu if c["family"] in ("knob", "base", "{X,L}")]
        cfgs += [c for c in base_menu if c["family"].startswith("H1 sel[") and c["parts"][0]["member"] in (a.L, f"{a.L}|a=0.5")
                 and c["parts"][0]["feat"].startswith("owl")]
    cfgs += extra_menu(D, a.L, extras, a.extra_family)
    if a.mosaic:
        A5 = f"{a.L}|a=0.5"
        hps = [dict(member=A5, method="sel", feat="owl@16", m=4, qw=1.0), dict(member=A5, method="sel", feat="owl@16", m=2),
               dict(member=a.L, method="sel", feat="owl@16", m=2)]
        hps = [h for h in hps if h["member"] in D.avail and h["feat"] in D.avail[h["member"]]]
        cfgs += mosaic_menu(D, a.L, hps)
    cfg_by = {cfg_name(c): c for c in cfgs}
    print(f"[sim] {len(cfgs)} configs, R={a.R}", flush=True)
    with Pool(a.workers) as pool:
        T = dict(pool.map(_eval_cfg, [(c, a.R, 0) for c in cfg_by.values()], chunksize=1))
    fams = {}
    for nm, c in cfg_by.items():
        fams.setdefault(c["family"], []).append(nm)
    Lname = cfg_name(single(a.L))
    fams["L"] = [Lname]
    fams["best knob"] = [nm for nm, c in cfg_by.items() if c["family"] == "knob"]
    H = [nm for nm, c in cfg_by.items() if c["family"].startswith("H") and nm not in fams.get("knob", [])]
    fams["best H (deployable)"] = H
    fams["best H at <= 1.5x NFE"] = [nm for nm in H if all(cfg_nfe(cfg_by[nm], k) <= 1.5 * 80 * k for k in KS)]
    fams["best overall (H + knobs + {X,L})"] = H + fams["best knob"] + fams.get("{X,L}", [])
    if "MOSAIC (corridor portfolio)" in fams:
        fams["MOSAIC (corridor portfolio)"] += fams["best knob"] + fams.get("{X,L}", [])   # portfolio menu includes single points
        fams["MOSAIC + H (H member in the menu)"] = fams.get("MOSAIC + H (H member in the menu)", []) + fams["MOSAIC (corridor portfolio)"] + H
    sha, files = code_sha()
    res = dict(L=a.L, exp=a.exp, code_sha=sha, code_files=files, modes_sha256=md.modes_hash(),
               command="python -m mosaic.highacc.sim " + " ".join(argv or sys.argv[1:]), R=a.R, B=a.B,
               split=dict(dev=len(dev), test=len(test), eval_split=a.eval_split, note=("dev-only screening: test == dev, in-sample"
                                                                                        if a.eval_split == "dev" else "choices on dev, reported on test")), members={m: dict(n=D.n(m), fields=sorted(D.avail[m])) for m in D.avail},
               n_configs=len(cfgs), families={f: len(v) for f, v in fams.items()})
    res["results"] = evaluate(T, fams, cfg_by, dev, test, a.L, a.B)
    # WS-A interface: held-out operating points per family and k (geneval verifier): cov / acc / nfe
    menu_out = {}
    for f in fams:
        for k in KS:
            for tname, row in res["results"]["geneval"].get(str(k), {}).get("by_threshold", {}).items():
                if f in row:
                    r = row[f]
                    menu_out.setdefault(f, {}).setdefault(str(k), {})[tname] = dict(cov=r["cov"]["mean"], acc=r["acc"]["mean"],
                                                                                    nfe=r["nfe"], choice=r["choice"])
    res["menu"] = menu_out
    # dev means of every config (transparency) and per-prompt test vectors of every config
    res["dev_means"] = {nm: {v: {str(k): (None if T[nm][v][k] is None else [float(x) for x in T[nm][v][k][dev].mean(0)])
                                 for k in KS} for v in VERIFIERS} for nm in T}
    out = os.path.join(RESULTS, "highacc", a.exp)
    os.makedirs(out, exist_ok=True)
    np.savez_compressed(os.path.join(out, "perprompt.npz"), ids=np.array(ids), dev=dev, test=test,
                        **{f"{v}|{k}|{nm}": T[nm][v][k] for nm in T for v in VERIFIERS for k in KS if T[nm][v][k] is not None})
    res["seconds"] = time.time() - t0
    json.dump(res, open(os.path.join(out, "summary.json"), "w"), indent=1)
    print(f"[sim] wrote {out}/summary.json ({res['seconds']:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
