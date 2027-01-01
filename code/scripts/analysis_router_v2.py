"""Deployable router (M4, PLAN_v3 §7; CPU). Workstream A.

python scripts/analysis_router_v2.py --L geneval_nokl [--second base,tsw:geneval_nokl|tau=0.2] [--ks 4,8,16] [--B 1000]

Two-member grids {L, S} (S = base -> MOSAIC; S = base->LoRA time-switch member -> hybrid tiles); a = number of L images.
Population: the 150 GenEval E2 prompts with n = 16 paired seeds (pilot pools for L and base, E2 pools for tsw members).
Routers choose a per prompt; all are cross-fitted over 5 prompt folds x `reps` repetitions:
  global    : argmax of the training-fold mean table (= MOSAIC's held-out split)
  category  : per GenEval category (benchmark tag; NOT deployable, reference only)
  text      : ridge regression (RidgeCV, alphas 1e-1..1e4, fitted on the training fold) from the CLIP ViT-L/14 text embedding
              of the prompt to the prompt's split table; argmax of the prediction. Deployable, 0 images.
  text+probe: same, features = text embedding + DINOv2 embedding of ONE LoRA image of the prompt. The probe image is generated
              first and stays in the grid (counted inside k: constraint a >= 1); evaluated on grids that contain that image
              (R random probe images per prompt). Training prompts use one random LoRA image each.
  oracle    : per-prompt split chosen on half of the paired seeds and evaluated on the other half (k <= n/2).
Reported: coverage@k, grid accuracy (mean per-image correctness), gains vs global with paired bootstrap CIs over prompts.
Modes pooled over the two members (GenEval modes v1 are discrete keys, so the pool does not change coverage).
Writes results/router/deployable.{json,md}.
"""
import argparse
import json
import os
import sys

import numpy as np
from sklearn.linear_model import RidgeCV

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import analysis_provenance as prov  # noqa: E402
from mosaic import coverage as cv  # noqa: E402
from mosaic import modes as md  # noqa: E402
from mosaic import passk as pk  # noqa: E402
from mosaic.analyze import load_scores  # noqa: E402
from mosaic.embed import load_emb  # noqa: E402
from mosaic.io import load_prompts  # noqa: E402
from mosaic.paths import RESULTS, run_dir  # noqa: E402
from mosaic.tags import member_tag  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--L", required=True)
ap.add_argument("--second", default=None, help="comma list of second members; default base + tsw tau=0.2 if scored")
ap.add_argument("--ks", default="4,8,16")
ap.add_argument("--n", type=int, default=16)
ap.add_argument("--B", type=int, default=1000)
ap.add_argument("--reps", type=int, default=10)
ap.add_argument("--R", type=int, default=16)
ap.add_argument("--out", default=os.path.join(RESULTS, "router"))
args = ap.parse_args()
L, n = args.L, args.n
K = [int(k) for k in args.ks.split(",")]
seconds = args.second.split(",") if args.second else ["base", f"tsw:{L}|tau=0.2"]
ids150 = [p["id"] for p in load_prompts("geneval150_e2")]
meta = {p["id"]: p for p in load_prompts("geneval200")}
z = np.load(os.path.join(RESULTS, "router", "text_emb_clip_geneval200.npz"))
temb = dict(zip(z["ids"], z["emb"]))
embL = load_emb("sd35m", L, "geneval200", "dinov2")
alphas = np.logspace(-1, 4, 11)


def load_pair(S):
    sc = {m: load_scores("sd35m", m, "geneval200", "geneval") for m in (L, S)}
    if not sc[S]:
        return None
    ids = [i for i in ids150 if all((i, j) in sc[m] for m in (L, S) for j in range(n))]
    D = dict(ids=ids, P=len(ids), cat=np.array([meta[i]["tag"] for i in ids]), lab=[], cor=[], X=np.stack([temb[i] for i in ids]),
             E=np.stack([np.stack([embL[(i, j)] for j in range(n)]) for i in ids]))
    for i in ids:
        keys = {m: [md.geneval_mode_key(meta[i], sc[m][(i, j)]) for j in range(n)] for m in (L, S)}
        lab = md.mode_labels(keys, None, None)
        D["lab"].append((lab[L], lab[S]))
        D["cor"].append((np.array([bool(sc[L][(i, j)]["correct"]) for j in range(n)]), np.array([bool(sc[S][(i, j)]["correct"]) for j in range(n)])))
    return D


def tables(D, k, sub=None):
    TC, TA = np.full((D["P"], k + 1), np.nan), np.full((D["P"], k + 1), np.nan)
    for p in range(D["P"]):
        lL, lS = D["lab"][p]; cL, cS = D["cor"][p]
        if sub is not None:
            lL, lS, cL, cS = lL[sub[p]], lS[sub[p]], cL[sub[p]], cS[sub[p]]
        nn = len(lL)
        M = int(max(D["lab"][p][0].max(initial=-1), D["lab"][p][1].max(initial=-1)) + 1)
        nL, nS = cv.mode_counts(lL, M), cv.mode_counts(lS, M)
        for a in range(k + 1):
            if a > nn or k - a > nn:
                continue
            TC[p, a] = float(np.sum(1 - pk.fail_all(nn, nL, a) * pk.fail_all(nn, nS, k - a))) if M else 0.0
            TA[p, a] = (a * cL.mean() + (k - a) * cS.mean()) / k
    return TC, TA


def probe_tables(D, k, probes):
    """Grids containing LoRA image probes[p, r]: coverage (P, R, k+1), nan for a < 1."""
    P, R = probes.shape
    TC = np.full((P, R, k + 1), np.nan)
    TA = np.full((P, R, k + 1), np.nan)
    for p in range(P):
        lL, lS = D["lab"][p]; cL, cS = D["cor"][p]
        M = int(max(lL.max(initial=-1), lS.max(initial=-1)) + 1)
        nL, nS = cv.mode_counts(lL, M), cv.mode_counts(lS, M)
        for r in range(R):
            i = probes[p, r]
            hit = np.zeros(M, bool); rem = nL.copy()
            if lL[i] >= 0:
                hit[lL[i]] = True; rem[lL[i]] -= 1
            restL = (cL.sum() - cL[i]) / (n - 1)
            for a in range(1, k + 1):
                if a - 1 > n - 1 or k - a > n:
                    continue
                TC[p, r, a] = float(np.sum(1 - (~hit) * pk.fail_all(n - 1, rem, a - 1) * pk.fail_all(n, nS, k - a))) if M else 0.0
                TA[p, r, a] = (cL[i] + (a - 1) * restL + (k - a) * cS.mean()) / k
    return TC, TA


def amax(t, amin=0):
    t = np.where(np.isnan(t), -np.inf, t).copy()
    t[:amin] = -np.inf
    return int(np.argmax(t))


def ridge_fit(X, Y):
    mu, sd = X.mean(0), X.std(0) + 1e-6
    ym = Y.mean(0)
    r = RidgeCV(alphas=alphas).fit((X - mu) / sd, Y - ym)
    return lambda x: r.predict((np.atleast_2d(x) - mu) / sd) + ym


def run(D, k, rng):
    P = D["P"]
    TC, TA = tables(D, k)
    probes = np.stack([rng.choice(n, args.R) for _ in range(P)])
    PC, PA = probe_tables(D, k, probes)
    names = ["global", "category", "text", "text+probe"]
    vc = {nm: np.zeros(P) for nm in names}; va = {nm: np.zeros(P) for nm in names}; aa = {nm: np.zeros(P) for nm in names}
    Yfull = np.nan_to_num(TC, nan=0.0)
    for rep in range(args.reps):
        perm = rng.permutation(P)
        for f in range(5):
            te = perm[f::5]; tr = np.setdiff1d(perm, te)
            jg = amax(np.nanmean(TC[tr], 0))
            ftext = ridge_fit(D["X"][tr], Yfull[tr])
            trprobe = rng.integers(0, n, len(tr))
            Xp_tr = np.hstack([D["X"][tr], D["E"][tr, trprobe]])
            fprobe = ridge_fit(Xp_tr, Yfull[tr])
            for p in te:
                same = tr[D["cat"][tr] == D["cat"][p]]
                jc = amax(np.nanmean(TC[same], 0)) if len(same) >= 3 else jg
                jt = amax(ftext(D["X"][p])[0])
                for nm, j in (("global", jg), ("category", jc), ("text", jt)):
                    vc[nm][p] += TC[p, j] / args.reps; va[nm][p] += TA[p, j] / args.reps; aa[nm][p] += j / args.reps
                cs, as_, js = [], [], []
                for r in range(args.R):
                    x = np.hstack([D["X"][p], D["E"][p, probes[p, r]]])
                    j = amax(fprobe(x)[0], 1)
                    cs.append(PC[p, r, j]); as_.append(PA[p, r, j]); js.append(j)
                vc["text+probe"][p] += np.mean(cs) / args.reps; va["text+probe"][p] += np.mean(as_) / args.reps; aa["text+probe"][p] += np.mean(js) / args.reps
    out = {}
    if k <= n // 2:
        perms = [rng.permutation(n) for _ in range(P)]
        A_, B_ = [q[: n // 2] for q in perms], [q[n // 2:] for q in perms]
        TCa, TAa = tables(D, k, A_); TCb, TAb = tables(D, k, B_)
        oc = np.array([(TCb[p, amax(TCa[p])] + TCa[p, amax(TCb[p])]) / 2 for p in range(P)])
        oa = np.array([(TAb[p, amax(TCa[p])] + TAa[p, amax(TCb[p])]) / 2 for p in range(P)])
        vc["oracle"], va["oracle"], aa["oracle"] = oc, oa, np.full(P, np.nan)
    brng = np.random.default_rng(3)

    SE_ = []   # bootstrap SE of the last bci() call (same draws as its CI)

    def bci(x):
        bs = [x[brng.integers(0, P, P)].mean() for _ in range(args.B)]
        SE_.append(float(np.std(bs, ddof=1)))
        return [float(np.quantile(bs, 0.025)), float(np.quantile(bs, 0.975))]
    for nm in vc:
        out[nm] = dict(cov=float(vc[nm].mean()), acc=float(va[nm].mean()), mean_a=float(np.nanmean(aa[nm])) if nm != "oracle" else None)
        if nm != "global":
            out[nm].update(dcov=float((vc[nm] - vc["global"]).mean()), dcov_ci=bci(vc[nm] - vc["global"]), dcov_se=SE_[-1],
                           dacc=float((va[nm] - va["global"]).mean()), dacc_ci=bci(va[nm] - va["global"]), dacc_se=SE_[-1])
    out["L_alone"] = dict(cov=float(TC[:, k].mean()), acc=float(TA[:, k].mean()))
    return out


res = dict(L=L, n=n, K=K, reps=args.reps, R=args.R, families={}, probe_cost="1 LoRA image, kept in the grid (a >= 1): 0 extra images; "
           "1 DINOv2 pass; one sequential stage")
flagged = prov.guard([run_dir("sd35m", member_tag(m), "geneval200") for m in [L] + seconds], strict=True, need_sha=False)
mdl = [f"# Deployable router (M4): L = {L}, GenEval150 E2 prompts, n = {n} (generated by code/scripts/analysis_router_v2.py)", "",
       "Cross-fitted (5 prompt folds x %d reps). text = ridge (RidgeCV) from the CLIP ViT-L/14 text embedding; text+probe adds the DINOv2 "
       "embedding of ONE LoRA image that stays in the grid (0 extra images, a >= 1). category = GenEval tag (benchmark metadata, not "
       "deployable). Gains vs global with 95%% paired bootstrap CIs over prompts (B = %d)." % (args.reps, args.B), ""]
for S in seconds:
    D = load_pair(S)
    if D is None:
        mdl += [f"## second member {S}: not scored yet", ""]
        continue
    fam = "MOSAIC {L,B}" if S == "base" else f"hybrid {{L,{S.split('|')[1]}}}"
    res["families"][fam] = {}
    mdl += [f"## {fam} (P = {D['P']})", "", "| k | router | coverage | grid acc (%) | mean a | Δcov vs global [CI] | Δacc pts [CI] |", "|---|---|---|---|---|---|---|"]
    for k in K:
        o = run(D, k, np.random.default_rng(k))
        res["families"][fam][str(k)] = o
        for nm, v in o.items():
            dc = f"{v['dcov']:+.3f} [{v['dcov_ci'][0]:+.3f}, {v['dcov_ci'][1]:+.3f}]" if "dcov" in v else ""
            da = f"{100 * v['dacc']:+.1f} [{100 * v['dacc_ci'][0]:+.1f}, {100 * v['dacc_ci'][1]:+.1f}]" if "dacc" in v else ""
            ma = f"{v['mean_a']:.2f}" if v.get("mean_a") is not None else ""
            mdl.append(f"| {k} | {nm} | {v['cov']:.3f} | {100 * v['acc']:.1f} | {ma} | {dc} | {da} |")
        print(f"[router2] {fam} k={k}: global {o['global']['cov']:.3f}, text {o['text']['cov']:.3f}, text+probe {o['text+probe']['cov']:.3f}, "
              f"category {o['category']['cov']:.3f}", flush=True)
    mdl.append("")
res["superseded_inputs"] = flagged
prov.stamp(res, __file__)
tag = L.replace("geneval_", "")
json.dump(res, open(os.path.join(args.out, f"deployable_{tag}.json"), "w"), indent=1)
open(os.path.join(args.out, f"deployable_{tag}.md"), "w").write("\n".join(mdl) + "\n")
print("\n".join(mdl))
