"""Standard diversity metrics of the CORRECT images of a grid (WS M, review R4-ii/vi). CPU only.

Systems: base (C), each LoRA (S), MOSAIC_S (a* images from S, k - a* from base; a* chosen per k on held-out prompts:
2-fold, seeded split, a* maximising mean correct-mode coverage on the other fold, i.e. the deployed MOSAIC). For every
prompt and system, R seeded random grids of k images (without replacement within a member). Per grid, on the images
the verifier accepts:
  n_correct; modes = distinct protocol-v1 modes (labels pooled over base + all LoRAs of the prompt);
  vendi_dino / vendi_incep (cosine kernel, Friedman & Dieng 2023; 0 if no correct image);
  dreamsim_mpd = mean pairwise DreamSim distance (grids with >= 2 correct images only);
  naeem_cov / recall vs a pooled reference = correct images of base + all LoRAs for the prompt, minus the grid's own
  images (DINOv2; reference radius = distance to the 5th NN in the reference, Naeem et al. 2020 coverage; recall =
  fraction of reference points inside the grid's k-NN balls, k = min(3, n_correct - 1), Kynkaenniemi et al. 2019).
Derived: modes per correct image = E[modes] / E[n_correct] (ratio of means), separates accuracy from variety.
Prompt-aware (per system and k, over all prompts, one grid per prompt, Rp repeats; CLIP image + CLIP text):
  cond_vendi = exp(H(K_X o K_T) - H(K_T)) (conditional Vendi, Jalali et al. 2024; o = Hadamard, unit-trace kernels);
  scendi = exp(sum_j lambda_j log(Tr / lambda_j)) over the eigenvalues of the Schur complement
  Lambda_I = C_II - C_IT C_TT^+ C_IT^T of the CLIP feature covariance (Jalali et al. 2025, Def. 1, cosine kernel).
  recall uses k-NN balls of the (<= 16-point, possibly two-member) grid: inflated for mixed grids; reported, not used.
CIs: paired prompt bootstrap (B = 1000) of per-prompt means and of differences MOSAIC - LoRA, MOSAIC - base.

python -m mosaic.metrics.diversity [--verifier geneval|softtifa_qwen3vl] [--K 4,8,16] [--R 20] [--B 1000]
"""
from __future__ import annotations

import argparse
import json
import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from .. import coverage as cv
from .. import modes as md
from ..analyze import align, load_scores
from ..embed import load_emb
from ..io import load_prompts
from ..paths import RESULTS
from .embed_extra import load_emb_m
from .provenance import provenance
from .verifier_analysis import verdicts

OUT = os.path.join(RESULTS, "metrics", "diversity")
METRICS = ["n_correct", "modes", "vendi_dino", "vendi_incep", "dreamsim_mpd", "naeem_cov", "recall"]


def vendi(X):
    if len(X) == 0:
        return 0.0
    return cv.vendi(X)


def _H(K):
    w = np.clip(np.linalg.eigvalsh(K / np.trace(K)), 0, None)
    w = w[w > 1e-12]
    return float(-(w * np.log(w)).sum())


def cond_vendi(X, T):
    KX, KT = X @ X.T, T @ T.T
    return float(np.exp(_H(KX * KT) - _H(KT)))


def scendi(X, T):
    """Scendi (Jalali et al. 2025, Def. 1, cosine kernel): Lambda_I = C_II - C_IT C_TT^+ C_IT^T (C from unit-norm CLIP
    features, so Tr C_II = 1); Scendi = exp(sum_j lambda_j log(Tr(Lambda_I) / lambda_j)) over eigenvalues of Lambda_I."""
    X = X / np.linalg.norm(X, axis=1, keepdims=True)
    T = T / np.linalg.norm(T, axis=1, keepdims=True)
    n = len(X)
    CII, CIT, CTT = X.T @ X / n, X.T @ T / n, T.T @ T / n
    L = CII - CIT @ np.linalg.pinv(CTT, rcond=1e-6, hermitian=True) @ CIT.T
    w = np.clip(np.linalg.eigvalsh((L + L.T) / 2), 0, None)
    w = w[w > 1e-12]
    tr = w.sum()
    return float(np.exp(np.sum(w * np.log(tr / w))))


def load(family, bench, members, verifier):
    """-> ids, n, per member: cor (P,n) bool, lab (P,n) pooled mode labels, feats {model: (P,n,d)}."""
    meta = {p["id"]: p for p in load_prompts(bench)}
    maps, vds = [], {}
    for m in members:
        vd, ge = verdicts(family, m, bench)
        vds[m] = vd[verifier]
        maps.append({k: dict(r, correct=vds[m][k]) for k, r in ge.items() if k in vds[m]})
    ids, js_by, rows, n = align(maps)
    P = len(ids)
    cor = {m: np.array([[bool(r["correct"]) for r in rows[mi][i]] for i in range(P)]) for mi, m in enumerate(members)}
    lab = {m: -np.ones((P, n), int) for m in members}
    for i, pid in enumerate(ids):
        keys = {m: [md.geneval_mode_key(meta[pid], r) for r in rows[mi][i]] for mi, m in enumerate(members)}
        L = md.mode_labels(keys, None, None)
        for m in members:
            lab[m][i] = L[m]
    feats = {}
    for name in ("dinov2", "clip", "inception", "dreamsim"):
        feats[name] = {}
        for m in members:
            e = load_emb(family, m, bench, name) if name in ("dinov2", "clip") else load_emb_m(family, m, bench, name)
            if e is None or any((pid, j) not in e for pid in ids for j in js_by[pid]):
                feats[name] = None
                break
            feats[name][m] = np.stack([[e[(pid, j)] for j in js_by[pid]] for pid in ids])
    return ids, n, cor, lab, feats


def heldout_astar(cor, lab, S, C, k, n, seed=0):
    """2-fold held-out a* (number of S images) per prompt, maximising coverage on the other fold."""
    P = cor[S].shape[0]
    prom = []
    for i in range(P):
        M = int(max(lab[S][i].max(initial=-1), lab[C][i].max(initial=-1)) + 1)
        prom.append(dict(nS=n, nC=n, cntS=cv.mode_counts(lab[S][i], M), cntC=cv.mode_counts(lab[C][i], M)))
    T = cv.coverage_table(prom, k)
    perm = np.random.default_rng(seed).permutation(P)
    A, Bf = perm[: P // 2], perm[P // 2:]
    a = np.zeros(P, int)
    a[Bf] = int(np.argmax(T[A].mean(0)))
    a[A] = int(np.argmax(T[Bf].mean(0)))
    return a, dict(fold_a=[int(np.argmax(T[A].mean(0))), int(np.argmax(T[Bf].mean(0)))])


def grid_metrics(sel, cor, lab, feats, members, i):
    """sel: list of (member, j). Returns dict of metrics on the correct images of the grid."""
    good = [(m, j) for m, j in sel if cor[m][i, j]]
    out = dict(n_correct=len(good), modes=len({lab[m][i, j] for m, j in good}))
    def F(name):
        return np.stack([feats[name][m][i, j] for m, j in good]) if good else np.zeros((0, 1))
    out["vendi_dino"] = vendi(F("dinov2")) if feats["dinov2"] else np.nan
    out["vendi_incep"] = vendi(F("inception")) if feats["inception"] else np.nan
    if feats["dreamsim"] and len(good) >= 2:
        X = F("dreamsim"); D = 1 - X @ X.T
        out["dreamsim_mpd"] = float(D[np.triu_indices(len(good), 1)].mean())
    else:
        out["dreamsim_mpd"] = np.nan
    if feats["dinov2"]:
        selset = set(sel)
        Rl = [feats["dinov2"][m][i, j] for m in members for j in range(cor[m].shape[1])
              if cor[m][i, j] and (m, j) not in selset]
        R = np.stack(Rl) if Rl else np.zeros((0, 1))      # empty when every correct image of the prompt is in the grid
        if len(R) >= 6 and good:
            X = F("dinov2")
            DRR = 1 - R @ R.T
            rad = np.sort(DRR, 1)[:, 5]                       # 5th NN (index 0 is self)
            DRX = 1 - R @ X.T
            out["naeem_cov"] = float(np.mean((DRX <= rad[:, None]).any(1)))
            if len(good) >= 2:
                kk = min(3, len(good) - 1)
                DXX = 1 - X @ X.T
                radx = np.sort(DXX, 1)[:, kk]
                out["recall"] = float(np.mean((DRX <= radx[None, :]).any(1)))
            else:
                out["recall"] = 0.0
        elif len(R) >= 6:
            out["naeem_cov"], out["recall"] = 0.0, 0.0
        else:
            out["naeem_cov"], out["recall"] = np.nan, np.nan
    return out


def run_system(args):
    name, spec, k, R, cor, lab, feats, members, n, seed = args
    P = cor[members[0]].shape[0]
    rng = np.random.default_rng(seed)
    res = {mt: np.full((P, R), np.nan) for mt in METRICS}
    grids = []
    for i in range(P):
        for r in range(R):
            sel = []
            for m, b in spec(i):
                sel += [(m, int(j)) for j in rng.choice(n, b, replace=False)]
            g = grid_metrics(sel, cor, lab, feats, members, i)
            for mt in METRICS:
                res[mt][i, r] = g.get(mt, np.nan)
            if r == 0:
                grids.append(sel)
    return name, k, res, grids


def boot(per_prompt, B=1000, seed=0):
    """per_prompt: (P,) values (nan = undefined). Mean + 95% CI over prompts with nan-aware mean."""
    x = np.asarray(per_prompt, float)
    rng = np.random.default_rng(seed)
    P = len(x)
    bs = [np.nanmean(x[rng.integers(0, P, P)]) for _ in range(B)]
    return [float(np.nanmean(x)), float(np.nanquantile(bs, 0.025)), float(np.nanquantile(bs, 0.975))]


def boot_ratio(num, den, B=1000, seed=0):
    rng = np.random.default_rng(seed)
    P = len(num)
    bs = []
    for _ in range(B):
        ix = rng.integers(0, P, P)
        bs.append(num[ix].sum() / max(den[ix].sum(), 1e-12))
    return [float(num.sum() / max(den.sum(), 1e-12)), float(np.quantile(bs, 0.025)), float(np.quantile(bs, 0.975))]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--family", default="sd35m")
    ap.add_argument("--bench", default="geneval200")
    ap.add_argument("--C", default="base")
    ap.add_argument("--S", default="geneval_kl,geneval_nokl")
    ap.add_argument("--verifier", default="geneval")
    ap.add_argument("--K", default="4,8,16")
    ap.add_argument("--R", type=int, default=20)
    ap.add_argument("--Rp", type=int, default=5)
    ap.add_argument("--B", type=int, default=1000)
    ap.add_argument("--workers", type=int, default=5)
    ap.add_argument("--out", default=OUT)
    args = ap.parse_args(argv)
    Ss = args.S.split(",")
    members = [args.C] + Ss
    ids, n, cor, lab, feats = load(args.family, args.bench, members, args.verifier)
    P = len(ids)
    K = [int(x) for x in args.K.split(",")]
    jobs, astar = [], {}
    for k in K:
        systems = {args.C: (lambda i, k=k: [(args.C, k)])}
        for S in Ss:
            systems[S] = (lambda i, k=k, S=S: [(S, k)])
            a, info = heldout_astar(cor, lab, S, args.C, k, n)
            astar[f"{S}@{k}"] = info
            systems[f"mosaic_{S}"] = (lambda i, k=k, S=S, a=a: [(S, int(a[i])), (args.C, k - int(a[i]))])
        for si, (name, spec) in enumerate(systems.items()):
            jobs.append((name, spec, k, args.R, cor, lab, feats, members, n, 1000 * k + si))
    # closures are not picklable across processes -> run sequentially (fast enough: ~P*R grids per system)
    outs = [run_system(j) for j in jobs]
    res = dict(family=args.family, bench=args.bench, verifier=args.verifier, P=P, n=n, R=args.R, B=args.B,
               members=members, astar=astar, available={k: v is not None for k, v in feats.items()},
               modes_sha256=md.modes_hash(), **provenance(), per_k={})
    store = {}
    for name, k, r, grids in outs:
        pp = {mt: np.nanmean(r[mt], 1) if not np.all(np.isnan(r[mt])) else np.full(P, np.nan) for mt in METRICS}
        store[(name, k)] = (pp, grids)
        e = {mt: boot(pp[mt], args.B) for mt in METRICS}
        e["modes_per_correct"] = boot_ratio(pp["modes"], pp["n_correct"], args.B)
        e["frac_grids_ge2_correct"] = float(np.mean(r["n_correct"] >= 2))
        res["per_k"].setdefault(str(k), {})[name] = e
    # paired differences
    for k in K:
        for S in Ss:
            M = store[(f"mosaic_{S}", k)][0]
            for ref in (S, args.C):
                Rf = store[(ref, k)][0]
                d = {mt: boot(M[mt] - Rf[mt], args.B) for mt in METRICS}
                res["per_k"][str(k)][f"diff:mosaic_{S}-{ref}"] = d
    # prompt-aware metrics (CLIP image + CLIP text)
    tp = os.path.join(RESULTS, "metrics", "emb", f"cliptext_{args.bench}.npz")
    if feats["clip"] is not None and os.path.exists(tp):
        z = np.load(tp)
        tmap = {str(i): e.astype(np.float64) for i, e in zip(z["ids"], z["emb"])}
        Tm = np.stack([tmap[i] for i in ids])
        for k in K:
            for name in [args.C] + Ss + [f"mosaic_{S}" for S in Ss]:
                rng = np.random.default_rng(7 + k)
                cvs, scs = [], []
                for rep in range(args.Rp):
                    X, T = [], []
                    for i in range(P):
                        # reuse the r = 0 grid of each prompt for rep 0, fresh random grids otherwise
                        sel = store[(name, k)][1][i] if rep == 0 else None
                        if sel is None:
                            if name.startswith("mosaic_"):
                                S = name[len("mosaic_"):]
                                a = sum(1 for m, _ in store[(name, k)][1][i] if m == S)
                                sel = [(S, int(j)) for j in rng.choice(n, a, replace=False)] + \
                                      [(args.C, int(j)) for j in rng.choice(n, k - a, replace=False)]
                            else:
                                sel = [(name, int(j)) for j in rng.choice(n, k, replace=False)]
                        for m, j in sel:
                            if cor[m][i, j]:
                                X.append(feats["clip"][m][i, j]); T.append(Tm[i])
                    X, T = np.asarray(X, float), np.asarray(T, float)
                    cvs.append(cond_vendi(X, T)); scs.append(scendi(X, T))
                res["per_k"][str(k)][name]["cond_vendi_clip"] = [float(np.mean(cvs)), float(np.min(cvs)), float(np.max(cvs))]
                res["per_k"][str(k)][name]["scendi_clip"] = [float(np.mean(scs)), float(np.min(scs)), float(np.max(scs))]
    os.makedirs(args.out, exist_ok=True)
    tag = "" if args.verifier == "geneval" else f"_{args.verifier}"
    json.dump(res, open(os.path.join(args.out, f"summary{tag}.json"), "w"), indent=1)
    open(os.path.join(args.out, f"TABLES{tag}.md"), "w").write(to_md(res))
    print(to_md(res))


def to_md(res):
    L = [f"# Diversity of correct images per grid (auto: mosaic.metrics.diversity; verifier {res['verifier']}; P = {res['P']}, "
         f"n = {res['n']}, R = {res['R']} random grids per prompt, paired prompt bootstrap B = {res['B']}; embeddings "
         f"available: {res['available']})", "",
         "Cells: mean [95% CI]. cond-Vendi / Scendi (CLIP, prompt-aware, all prompts pooled): mean [min, max] over repeats.", ""]
    cols = ["n_correct", "modes", "modes_per_correct", "vendi_dino", "vendi_incep", "dreamsim_mpd", "naeem_cov", "recall",
            "cond_vendi_clip", "scendi_clip"]
    for k, d in res["per_k"].items():
        L += [f"## k = {k}", "", "| system | " + " | ".join(cols) + " |", "|---" * (len(cols) + 1) + "|"]
        for name, e in d.items():
            if name.startswith("diff:"):
                continue
            cells = []
            for c in cols:
                v = e.get(c)
                cells.append("-" if v is None or (isinstance(v, list) and np.isnan(v[0])) else f"{v[0]:.3f} [{v[1]:.3f}, {v[2]:.3f}]")
            L.append(f"| {name} | " + " | ".join(cells) + " |")
        L += ["", "| paired difference | " + " | ".join(METRICS) + " |", "|---" * (len(METRICS) + 1) + "|"]
        for name, e in d.items():
            if name.startswith("diff:"):
                L.append(f"| {name[5:]} | " + " | ".join("-" if np.isnan(e[c][0]) else f"{e[c][0]:+.3f} [{e[c][1]:+.3f}, {e[c][2]:+.3f}]"
                                                          for c in METRICS) + " |")
        L.append("")
    L.append(f"MOSAIC a* (number of LoRA images; fold A / fold B): {res['astar']}")
    return "\n".join(L) + "\n"


if __name__ == "__main__":
    main()
