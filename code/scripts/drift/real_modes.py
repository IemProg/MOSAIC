"""B1 real-data test: do reward-tuned models collapse onto the base's majority mode (deterministic rich-get-richer)
or onto arbitrary modes (neutral drift)?  CPU only, existing pools (no sampling, no detector).

Pools (SD3.5-M, GenEval150, protocol-v1 modes = mosaic.modes.geneval_mode_key, labels pooled per prompt over all
members): base and the two released Flow-GRPO GenEval LoRAs (KL, no-KL; 32 paired seeds each), DiffusionNFT multi
(16 seeds), the LoRA-strength paths (16 seeds), E6 seeds 0/1/2 at epoch 150 (100 prompts x 8 seeds, init = KL LoRA).
All pools share initial noise per seed index j (paired), so every estimate below uses DISJOINT seed blocks for
selection and for estimation (and for every factor of a cross-fitted product), which makes them unbiased up to the
O(1/N) ratio-estimator bias of a share.

T1  majority test.  m* = base's most frequent correct mode on a selection block (ties: random).  On disjoint
    estimation blocks: rho_0(m*) (base share) and rho_L(m*) (tuned share).  Predictions:
      neutral Wright-Fisher drift (shares are martingales): E[rho_L(m*) - rho_0(m*)] = 0;
      neutral drift in logit space (zero-mean log-ratio increments): < 0 (pulled toward uniform before fixation);
      deterministic rich-get-richer (replicator / score-function bias, Sec. 2 of REPORT): > 0.
    Also by base rank (1, 2, >=3 / unseen in the selection block).
T2  independent runs.  Increments Delta_A = rho_A - rho_0 and Delta_B = rho_B - rho_0 with the four shares on four
    disjoint seed blocks (cross-fitting).  E<Delta_A, Delta_B> = 0 under drift (independent zero-mean increments);
    > 0 if training moves shares deterministically.  r_AB = <Delta_A,Delta_B> / sqrt(|Delta_A|^2 |Delta_B|^2), the
    norms cross-fitted too.  Pairs: KL vs no-KL vs NFT (independent trainings from the same base) and E6 seeds 0/1/2
    (independent seeds from the same init).
T3  seed locking (paired noise; relevant to H-path / H-sampler): P(tuned mode at seed j = base mode at seed j | both
    correct) vs the unpaired chance sum_m rho_0,m rho_L,m.
T4  sampler: correct-conditional variety D_j of the tuned model under its ODE sampler vs SDE (eta = 0.8).

python3 code/scripts/drift/real_modes.py [--B 1000]  ->  results/ideas/drift/real_modes.{json,md}
"""
from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import os
import sys

import numpy as np
from scipy.special import comb

ROOT = os.environ.get("MOSAIC_ROOT", os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..")))
sys.path.insert(0, os.path.join(ROOT, "code"))
from mosaic import modes as md                                  # noqa: E402
from mosaic.analyze import load_scores                          # noqa: E402
from mosaic.compose.splits import geneval150                    # noqa: E402
from mosaic.io import load_prompts, read_jsonl                  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--B", type=int, default=1000)
ap.add_argument("--out", default=os.path.join(ROOT, "results/ideas/drift"))
args = ap.parse_args()
OUTD = args.out
os.makedirs(OUTD, exist_ok=True)


def sha(paths):
    h = hashlib.sha256()
    for p in paths:
        h.update(open(p, "rb").read())
    return h.hexdigest()[:16]


CODE_SHA = sha([__file__, md.__file__])
META = {p["id"]: p for p in load_prompts("geneval200")}
G150 = [p["id"] for p in geneval150()]
E6IDS = [r["id"] for r in read_jsonl(os.path.join(ROOT, "results/e6/geneval150_e6eval100.jsonl"))]

MEMBERS = {  # name -> (member spec, bench, n seeds)
    "base": ("base", "geneval150_e2", 32),
    "kl": ("geneval_kl", "geneval200", 32),
    "nokl": ("geneval_nokl", "geneval200", 32),
    "nft": ("nft_multi|cfg=1.0", "geneval150_e2", 16),
    "nokl_a0.25": ("geneval_nokl|a=0.25", "geneval200", 16),
    "nokl_a0.5": ("geneval_nokl|a=0.5", "geneval200", 16),
    "nokl_a0.75": ("geneval_nokl|a=0.75", "geneval200", 16),
    "kl_a0.25": ("geneval_kl|a=0.25", "geneval200", 16),
    "kl_a0.5": ("geneval_kl|a=0.5", "geneval200", 16),
    "kl_a0.75": ("geneval_kl|a=0.75", "geneval200", 16),
    "nokl_sde": ("geneval_nokl|eta=0.8", "geneval200", 16),
    "kl_sde": ("geneval_kl|eta=0.8", "geneval200", 16),
    "e6s0": ("e6ep150", "geneval150_e6eval100", 8),
    "e6s1": ("e6s1ep150", "geneval150_e6eval100", 8),
    "e6s2": ("e6s2ep150", "geneval150_e6eval100", 8),
}


def load(judge):
    """-> lab[name] dict pid -> int array (n,) with -1 = not correct; labels pooled per prompt over all members."""
    rows = {}
    for nm, (m, b, n) in MEMBERS.items():
        d = load_scores("sd35m", m, b, "geneval")
        rows[nm] = d
    lab = {nm: {} for nm in MEMBERS}
    for pid in G150:
        lut = {}
        for nm, (m, b, n) in MEMBERS.items():
            d = rows[nm]
            if not all((pid, j) in d for j in range(n)):
                continue
            arr = []
            for j in range(n):
                r = dict(d[(pid, j)])
                if judge == "strict":
                    r["correct"] = bool(r.get("strict_correct"))
                k = md.geneval_mode_key(META[pid], r)
                arr.append(-1 if k is None else lut.setdefault(k, len(lut)))
            lab[nm][pid] = np.array(arr)
        for nm in lab:
            if pid in lab[nm]:
                lab[nm][pid] = (lab[nm][pid], len(lut))
    return lab


def shares(lab_pid, js):
    l, M = lab_pid
    l = l[js]
    c = np.bincount(l[l >= 0], minlength=M)[:M].astype(float)
    N = c.sum()
    return (c / N if N > 0 else None), c


def boot(x, B, seed=0):
    x = np.asarray(x, float)
    r = np.random.default_rng(seed)
    bs = np.array([x[r.integers(0, len(x), len(x))].mean() for _ in range(B)])
    return [float(x.mean()), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]


def boot_ratio_corr(xy, xx, yy, B, seed=0):
    """r = mean(xy)/sqrt(mean(xx) mean(yy)), prompt bootstrap."""
    xy, xx, yy = map(lambda a: np.asarray(a, float), (xy, xx, yy))
    f = lambda i: xy[i].mean() / np.sqrt(max(xx[i].mean(), 1e-12) * max(yy[i].mean(), 1e-12))
    r = np.random.default_rng(seed)
    n = len(xy)
    bs = np.array([f(r.integers(0, n, n)) for _ in range(B)])
    return [float(f(np.arange(n))), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]


def fmt(t, d=3):
    return f"{t[0]:+.{d}f} [{t[1]:+.{d}f}, {t[2]:+.{d}f}]"


# --------------------------------------------------------------------------------------------- T1 majority test
def t1(lab, tuned, B):
    """Selection block S (base), estimation block E (base and tuned), S and E disjoint; both directions averaged per
    prompt.  Blocks: halves of the seeds both pools have."""
    n = min(MEMBERS["base"][2], MEMBERS[tuned][2])
    if n == 32:
        halves = [(np.arange(0, 16), np.arange(16, 32)), (np.arange(16, 32), np.arange(0, 16))]
    else:   # 16 tuned seeds: select on base seeds 16-31 (disjoint from the tuned seeds), estimate on 0-15
        halves = [(np.arange(16, 32), np.arange(0, 16))]
    rng = np.random.default_rng(1)
    per = {"top": [], "rank2": [], "rest": []}
    d_top, base_top, tun_top, agree_tuned_top, agree_base_top, nprompt = [], [], [], [], [], 0
    for pid in G150:
        if pid not in lab[tuned] or pid not in lab["base"]:
            continue
        vals = {"top": [], "rank2": [], "rest": []}
        dt, bt, tt, at, ab = [], [], [], [], []
        for S, E in halves:
            rs, cs = shares(lab["base"][pid], S)
            r0, c0 = shares(lab["base"][pid], E)
            rL, cL = shares(lab[tuned][pid], E)
            if rs is None or r0 is None or rL is None:
                continue
            order = np.lexsort((rng.random(len(cs)), -cs))   # descending count, random ties
            mstar = order[0]
            dt.append(rL[mstar] - r0[mstar]); bt.append(r0[mstar]); tt.append(rL[mstar])
            at.append(float(np.argmax(cL + 1e-9 * rng.random(len(cL))) == mstar))
            ab.append(float(np.argmax(c0 + 1e-9 * rng.random(len(c0))) == mstar))
            vals["top"].append(rL[mstar] - r0[mstar])
            if (cs > 0).sum() >= 2:
                vals["rank2"].append(rL[order[1]] - r0[order[1]])
            rest = order[2:] if (cs > 0).sum() >= 2 else order[1:]
            vals["rest"].append((rL[rest] - r0[rest]).sum())
        if not dt:
            continue
        nprompt += 1
        d_top.append(np.mean(dt)); base_top.append(np.mean(bt)); tun_top.append(np.mean(tt))
        agree_tuned_top.append(np.mean(at)); agree_base_top.append(np.mean(ab))
        for k in per:
            if vals[k]:
                per[k].append(np.mean(vals[k]))
    return dict(P=nprompt, d_top=boot(d_top, B), rho0_top=float(np.mean(base_top)), rhoL_top=float(np.mean(tun_top)),
                p_tuned_top_is_mstar=float(np.mean(agree_tuned_top)), p_base_est_top_is_mstar=float(np.mean(agree_base_top)),
                by_rank={k: dict(P=len(v), d=boot(v, B)) for k, v in per.items()})


# --------------------------------------------------------------------------------------------- T2 cross-fitted increments
def t2(lab, A, Bn, ref, blocks, assigns, B):
    """blocks: dict name->seed array; assigns: list of dicts role->block name with roles A, B, rA, rB (all disjoint)
    for the cross product, plus A2/rA2 and B2/rB2 for the cross-fitted norms (A vs A on disjoint blocks)."""
    xy, xx, yy, P = [], [], [], 0
    ids = [pid for pid in G150 if all(pid in lab[x] for x in (A, Bn, ref))]
    for pid in ids:
        v_xy, v_xx, v_yy = [], [], []
        for a in assigns:
            g = lambda nm, blk: shares(lab[nm][pid], blocks[blk])[0]
            sA, sB, s0a, s0b = g(A, a["A"]), g(Bn, a["B"]), g(ref, a["rA"]), g(ref, a["rB"])
            if any(s is None for s in (sA, sB, s0a, s0b)):
                continue
            v_xy.append(float(np.dot(sA - s0a, sB - s0b)))
        for a in assigns:   # norms: same model on two disjoint blocks, references on two more
            for nm, k1, k2 in ((A, "A", "A2"), (Bn, "B", "B2")):
                if k2 not in a:
                    continue
                s1, s2 = shares(lab[nm][pid], blocks[a[k1]])[0], shares(lab[nm][pid], blocks[a[k2]])[0]
                r1, r2 = shares(lab[ref][pid], blocks[a["rA"]])[0], shares(lab[ref][pid], blocks[a["rB"]])[0]
                if any(s is None for s in (s1, s2, r1, r2)):
                    continue
                (v_xx if nm == A else v_yy).append(float(np.dot(s1 - r1, s2 - r2)))
        if v_xy and v_xx and v_yy:
            P += 1
            xy.append(np.mean(v_xy)); xx.append(np.mean(v_xx)); yy.append(np.mean(v_yy))
    return dict(P=P, cross=boot(xy, B), normA=boot(xx, B), normB=boot(yy, B), r=boot_ratio_corr(xy, xx, yy, B))


# --------------------------------------------------------------------------------------------- T3 seed locking
def t3(lab, tuned, B):
    n = MEMBERS[tuned][2]
    same, chance = [], []
    for pid in G150:
        if pid not in lab[tuned] or pid not in lab["base"]:
            continue
        l0, M = lab["base"][pid]; lL, _ = lab[tuned][pid]
        l0, lL = l0[:n], lL[:n]
        both = (l0 >= 0) & (lL >= 0)
        if both.sum() < 1:
            continue
        r0 = np.bincount(l0[l0 >= 0], minlength=M) / max((l0 >= 0).sum(), 1)
        rL = np.bincount(lL[lL >= 0], minlength=M) / max((lL >= 0).sum(), 1)
        same.append(float((l0[both] == lL[both]).mean()))
        chance.append(float(np.dot(r0, rL)))
    return dict(P=len(same), p_same=boot(same, B), chance=boot(chance, B), excess=boot(np.array(same) - np.array(chance), B))


# --------------------------------------------------------------------------------------------- T4 sampler
def Dj(c, j):
    N = int(c.sum())
    if N < j:
        return None
    return float(np.sum(1 - comb(N - c, j) / comb(N, j)))


def t4(lab, ode, sde, B):
    out = {}
    for j in (2, 4, 8):
        d = []
        for pid in G150:
            if pid not in lab[ode] or pid not in lab[sde]:
                continue
            c1 = shares(lab[ode][pid], np.arange(16))[1]; c2 = shares(lab[sde][pid], np.arange(16))[1]
            a, b = Dj(c1, j), Dj(c2, j)
            if a is not None and b is not None:
                d.append((a, b))
        d = np.array(d)
        out[j] = dict(P=len(d), ode=float(d[:, 0].mean()), sde=float(d[:, 1].mean()), sde_minus_ode=boot(d[:, 1] - d[:, 0], B))
    return out


def main():
    res = dict(code_sha=CODE_SHA, command=" ".join(sys.argv), B=args.B)
    md_ = ["# B1 real-data test: majority collapse vs drift (code/scripts/drift/real_modes.py)", "",
           f"code_sha {CODE_SHA}; SD3.5-M GenEval150 pools, protocol-v1 modes pooled per prompt; paired prompt bootstrap B={args.B}.", ""]
    q = {f"Q{i}": np.arange(8 * i, 8 * i + 8) for i in range(4)}
    for judge in ("official", "strict"):
        lab = load(judge)
        R = {}
        # ---- T1
        R["T1"] = {t: t1(lab, t, args.B) for t in ("kl", "nokl", "nft", "nokl_a0.25", "nokl_a0.5", "nokl_a0.75", "kl_a0.25", "kl_a0.5", "kl_a0.75", "nokl_sde", "kl_sde")}
        # ---- T2 independent trainings from the base (4 disjoint blocks of 8 seeds)
        def assigns_for(A, Bn):
            out = []
            okA = [k for k in q if q[k].max() < MEMBERS[A][2]]
            okB = [k for k in q if q[k].max() < MEMBERS[Bn][2]]
            for perm in itertools.permutations(q.keys(), 4):
                a = dict(A=perm[0], B=perm[1], rA=perm[2], rB=perm[3])
                if a["A"] in okA and a["B"] in okB:
                    # norm partners: the 4th block not used by A's own cross pair (use B's block for the second A draw)
                    a2 = dict(a, A2=perm[1], B2=perm[0]) if (perm[1] in okA and perm[0] in okB) else a
                    out.append(a2)
            return out
        R["T2"] = {}
        for A, Bn in (("kl", "nokl"), ("kl", "nft"), ("nokl", "nft")):
            R["T2"][f"{A}|{Bn}"] = t2(lab, A, Bn, "base", q, assigns_for(A, Bn), args.B)
        # E6 seeds from the KL LoRA init: seeds 0-3 / 4-7 of the E6 pools, init blocks 8-19 / 20-31
        bl = dict(a=np.arange(0, 4), b=np.arange(4, 8), r1=np.arange(8, 20), r2=np.arange(20, 32))
        e6as = [dict(A="a", B="b", rA="r1", rB="r2", A2="b", B2="a"), dict(A="b", B="a", rA="r1", rB="r2", A2="a", B2="b"),
                dict(A="a", B="b", rA="r2", rB="r1", A2="b", B2="a"), dict(A="b", B="a", rA="r2", rB="r1", A2="a", B2="b")]
        for A, Bn in (("e6s0", "e6s1"), ("e6s0", "e6s2"), ("e6s1", "e6s2")):
            R["T2"][f"{A}|{Bn}"] = t2(lab, A, Bn, "kl", bl, e6as, args.B)
        # E6 seeds: majority test relative to their init (KL LoRA): selection on init seeds 8-31 odd / estimation
        R["T1_e6"] = {}
        for s in ("e6s0", "e6s1", "e6s2"):
            d = []
            rng = np.random.default_rng(3)
            for pid in E6IDS:
                if pid not in lab[s] or pid not in lab["kl"]:
                    continue
                rs, cs = shares(lab["kl"][pid], np.arange(8, 20))
                r0, _ = shares(lab["kl"][pid], np.arange(20, 32))
                rL, _ = shares(lab[s][pid], np.arange(0, 8))
                if rs is None or r0 is None or rL is None:
                    continue
                mstar = np.lexsort((rng.random(len(cs)), -cs))[0]
                d.append(rL[mstar] - r0[mstar])
            R["T1_e6"][s] = dict(P=len(d), d_top=boot(d, args.B))
        # ---- T3, T4
        R["T3"] = {t: t3(lab, t, args.B) for t in ("kl", "nokl", "nft")}
        R["T4"] = {"nokl": t4(lab, "nokl", "nokl_sde", args.B), "kl": t4(lab, "kl", "kl_sde", args.B)}
        res[judge] = R
        # ---- markdown
        md_ += [f"## judge = {judge}", "", "### T1 majority test (m* = base's top correct mode on a selection block; shares on disjoint blocks)", "",
                "| tuned | P | rho_0(m*) | rho_L(m*) | rho_L - rho_0 at m* [95% CI] | rank 2 | rank >= 3 (sum) | P(tuned top = m*) | P(base top = m*) |",
                "|---|---|---|---|---|---|---|---|---|"]
        for t, v in R["T1"].items():
            md_.append(f"| {t} | {v['P']} | {v['rho0_top']:.3f} | {v['rhoL_top']:.3f} | {fmt(v['d_top'])} | {fmt(v['by_rank']['rank2']['d'])} | "
                       f"{fmt(v['by_rank']['rest']['d'])} | {v['p_tuned_top_is_mstar']:.2f} | {v['p_base_est_top_is_mstar']:.2f} |")
        md_ += ["", "E6 seeds (ep150) vs their init (KL LoRA; m* = init's top mode): " +
                "; ".join(f"{s}: {fmt(v['d_top'])} (P={v['P']})" for s, v in R["T1_e6"].items()), "",
                "### T2 independent runs: cross-fitted increments Delta = rho_run - rho_ref (4 disjoint seed blocks)", "",
                "| pair (ref) | P | E<D_A,D_B> [CI] | E|D_A|^2 | E|D_B|^2 | r_AB [CI] |", "|---|---|---|---|---|---|"]
        for k, v in R["T2"].items():
            ref = "KL init" if k.startswith("e6") else "base"
            md_.append(f"| {k} ({ref}) | {v['P']} | {fmt(v['cross'], 4)} | {fmt(v['normA'], 4)} | {fmt(v['normB'], 4)} | {fmt(v['r'], 2)} |")
        md_ += ["", "### T3 seed locking (paired noise): P(same mode at the same seed | both correct)", "",
                "| tuned | P | same mode | unpaired chance | excess [CI] |", "|---|---|---|---|---|"]
        for t, v in R["T3"].items():
            md_.append(f"| {t} | {v['P']} | {v['p_same'][0]:.3f} | {v['chance'][0]:.3f} | {fmt(v['excess'])} |")
        md_ += ["", "### T4 sampler: D_j under ODE vs SDE (eta 0.8), same LoRA, seeds 0-15", "", "| LoRA | j | P | ODE | SDE | SDE - ODE [CI] |", "|---|---|---|---|---|---|"]
        for L, vv in R["T4"].items():
            for j, v in vv.items():
                md_.append(f"| {L} | {j} | {v['P']} | {v['ode']:.2f} | {v['sde']:.2f} | {fmt(v['sde_minus_ode'], 2)} |")
        md_.append("")
    json.dump(res, open(os.path.join(OUTD, "real_modes.json"), "w"), indent=1)
    open(os.path.join(OUTD, "real_modes.md"), "w").write("\n".join(md_) + "\n")
    print("\n".join(md_))


main()
