"""Prompt-aware router for the MOSAIC split (R5, CPU). Workstream A.

python scripts/analysis_router.py [--bench geneval200] [--Ls geneval_nokl,geneval_kl] [--B 1000] [--reps 10]

Replaces the global LoRA share a*(k) by a per-prompt share chosen from
  (i)  prompt text: category (GenEval tag) or CLIP ViT-L/14 text embedding (kNN over training prompts);
  (ii) a label-free probe: DINOv2 cosine similarity of 2 LoRA images of the prompt (collapse indicator).
       The 2 probe images are generated first and STAY IN THE GRID (they are 2 of the a LoRA images), so the probe
       costs 0 extra images; the price is the constraint a >= 2 (at k = 2 the probe router is all-LoRA).
Every router predicts the prompt's split table as the mean table of its neighbours among the TRAINING prompts and
takes the argmax (no labels of the test prompt are used). Cross-fitting: 5 prompt-level folds x `reps` repetitions;
each prompt's value is the mean of its held-out values over repetitions.
Per-prompt oracle: cross-fitted over seeds (paired seeds split in two halves of n/2; split chosen on one half,
evaluated on the other, both directions), valid for k <= n/2. In-sample oracle (max_a) as an upper bound.
Metric: correct-mode coverage@k, modes v1 (layout x open colour) pooled over B + L only (results/CONVENTIONS.md);
pass@k of the chosen grids reported as a check. CIs: paired bootstrap over prompts (B resamples) of the per-prompt
cross-fitted values (routers are not re-fitted inside resamples).
Outputs results/router/summary.json and REPORT.md (+ text_emb_clip.npz cache).
"""
import argparse
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from mosaic import coverage as cv  # noqa: E402
from mosaic import modes as md  # noqa: E402
from mosaic import passk as pk  # noqa: E402
from mosaic.analyze import align, load_scores  # noqa: E402
from mosaic.embed import load_emb  # noqa: E402
from mosaic.io import load_prompts  # noqa: E402
from mosaic.paths import RESULTS, run_dir  # noqa: E402
from mosaic.tags import member_tag  # noqa: E402
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import analysis_provenance as prov  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--bench", default="geneval200")
ap.add_argument("--Ls", default="geneval_nokl,geneval_kl")
ap.add_argument("--Bm", default="base")
ap.add_argument("--ks", default="2,4,8,16,32")
ap.add_argument("--B", type=int, default=1000)
ap.add_argument("--reps", type=int, default=10)
ap.add_argument("--folds", type=int, default=5)
ap.add_argument("--R", type=int, default=64, help="probe pairs per prompt")
ap.add_argument("--knn_text", type=int, default=20)
ap.add_argument("--knn_probe", type=int, default=30)
ap.add_argument("--knn_cat_probe", type=int, default=10)
ap.add_argument("--out", default=os.path.join(RESULTS, "router"))
args = ap.parse_args()
os.makedirs(args.out, exist_ok=True)
K = [int(k) for k in args.ks.split(",")]
meta = {p["id"]: p for p in load_prompts(args.bench)}


# ------------------------------------------------------------------ text embeddings (cached)
def text_embeddings(ids):
    cache = os.path.join(args.out, f"text_emb_clip_{args.bench}.npz")
    if os.path.exists(cache):
        z = np.load(cache)
        d = dict(zip(z["ids"], z["emb"]))
        if all(i in d for i in ids):
            return np.stack([d[i] for i in ids])
    import torch
    from transformers import CLIPModel, CLIPTokenizer
    repo = "openai/clip-vit-large-patch14"
    tok = CLIPTokenizer.from_pretrained(repo)
    model = CLIPModel.from_pretrained(repo).eval()
    texts = [meta[i]["prompt"] for i in ids]
    out = []
    with torch.no_grad():
        for s in range(0, len(texts), 64):
            x = tok(texts[s:s + 64], padding=True, truncation=True, return_tensors="pt")
            f = model.get_text_features(**x)
            if not torch.is_tensor(f):
                f = f.pooler_output if getattr(f, "pooler_output", None) is not None else f[0]
            out.append(torch.nn.functional.normalize(f.float(), dim=-1).numpy())
    E = np.concatenate(out)
    np.savez(cache, ids=np.array(ids), emb=E)
    return E


# ------------------------------------------------------------------ per-pair data
def load_pair(L):
    Bm = args.Bm
    ids, js_by, rows, n = align([load_scores("sd35m", m, args.bench, "geneval") for m in (L, Bm)])
    embL = load_emb("sd35m", L, args.bench, "dinov2")
    P = len(ids)
    D = dict(ids=ids, n=n, P=P, cat=[meta[i]["tag"] for i in ids], labL=[], labB=[], corL=[], corB=[], EL=[])
    for pi, pid in enumerate(ids):
        keys = {m: [md.geneval_mode_key(meta[pid], r) for r in rows[mi][pi]] for mi, m in enumerate((L, Bm))}
        lab = md.mode_labels(keys, None, None)   # pool = B + L only (CONVENTIONS.md)
        D["labL"].append(lab[L]); D["labB"].append(lab[Bm])
        D["corL"].append(np.array([bool(r["correct"]) for r in rows[0][pi]]))
        D["corB"].append(np.array([bool(r["correct"]) for r in rows[1][pi]]))
        D["EL"].append(np.stack([embL[(pid, j)] for j in js_by[pid]]))
    return D


def counts(lab, M):
    return cv.mode_counts(lab, M)


def tables(D, k, sub=None):
    """Coverage and pass tables (P, k+1), column a = a LoRA images. sub: per-prompt seed subset (index array)."""
    TC, TP = np.zeros((D["P"], k + 1)), np.zeros((D["P"], k + 1))
    for p in range(D["P"]):
        lL, lB, cL, cB = D["labL"][p], D["labB"][p], D["corL"][p], D["corB"][p]
        if sub is not None:
            lL, lB, cL, cB = lL[sub[p]], lB[sub[p]], cL[sub[p]], cB[sub[p]]
        n = len(lL)
        M = int(max(D["labL"][p].max(initial=-1), D["labB"][p].max(initial=-1)) + 1)
        nL, nB = counts(lL, M), counts(lB, M)
        for a in range(k + 1):
            if a > n or k - a > n:
                TC[p, a] = TP[p, a] = np.nan
                continue
            TC[p, a] = float(np.sum(1 - pk.fail_all(n, nL, a) * pk.fail_all(n, nB, k - a))) if M else 0.0
            TP[p, a] = float(pk.portfolio_pass(n, cL.sum(), a, n, cB.sum(), k - a))
    return TC, TP


def probe_tables(D, k, pairs):
    """Grids that contain the 2 probe LoRA images (i, j): (P, R, k+1) coverage/pass (nan for a < 2) and sims (P, R)."""
    P, R = D["P"], pairs.shape[1]
    TC = np.full((P, R, k + 1), np.nan)
    TP = np.full((P, R, k + 1), np.nan)
    S = np.zeros((P, R))
    for p in range(P):
        lL, lB, cL, cB, E = D["labL"][p], D["labB"][p], D["corL"][p], D["corB"][p], D["EL"][p]
        n = len(lL)
        M = int(max(lL.max(initial=-1), lB.max(initial=-1)) + 1)
        nL, nB = counts(lL, M), counts(lB, M)
        for r in range(R):
            i, j = pairs[p, r]
            S[p, r] = float(E[i] @ E[j] / (np.linalg.norm(E[i]) * np.linalg.norm(E[j]) + 1e-12))
            hit = np.zeros(M, bool)
            rem = nL.copy()
            for t in (i, j):
                if lL[t] >= 0:
                    hit[lL[t]] = True
                    rem[lL[t]] -= 1
            cij = int(cL[i]) + int(cL[j])
            for a in range(2, k + 1):
                if a - 2 > n - 2 or k - a > n:
                    continue
                miss = (~hit) * pk.fail_all(n - 2, rem, a - 2) * pk.fail_all(n, nB, k - a) if M else np.zeros(0)
                TC[p, r, a] = float(np.sum(1 - miss)) if M else 0.0
                fail = (cij == 0) * pk.fail_all(n - 2, cL.sum() - cij, a - 2) * pk.fail_all(n, cB.sum(), k - a)
                TP[p, r, a] = float(1 - fail)
    return TC, TP, S


def mean_pairwise_sim(E):
    En = E / np.linalg.norm(E, axis=1, keepdims=True)
    G = En @ En.T
    iu = np.triu_indices(len(E), 1)
    return float(G[iu].mean())


def argmax_allowed(t, amin):
    t = t.copy()
    t[:amin] = -np.inf
    return int(np.nanargmax(t))


# ------------------------------------------------------------------ routers
def crossfit(D, TC, TP, PC, PP, S, feats, rng):
    """Returns dict router -> (coverage per prompt, pass per prompt, chosen a per prompt (mean)) averaged over reps."""
    P = D["P"]
    k = TC.shape[1] - 1
    cat = np.array(D["cat"])
    names = ["LoRA", "base", "global", "global_a>=2", "category", "text_knn", "probe", "category+probe"]
    acc = {nm: [np.zeros(P), np.zeros(P), np.zeros(P)] for nm in names}
    for rep in range(args.reps):
        perm = rng.permutation(P)
        for f in range(args.folds):
            te = perm[f::args.folds]
            tr = np.setdiff1d(perm, te)
            mtr = np.nanmean(TC[tr], 0)
            a_glob = int(np.nanargmax(mtr))
            a_glob2 = argmax_allowed(mtr, 2) if k >= 2 else k
            Xt = feats["text"]
            st = feats["probe_train"]
            for p in te:
                # value helpers: fixed-a routers use the unconditional tables; probe routers average over probe pairs
                def put(nm, a):
                    acc[nm][0][p] += TC[p, a]; acc[nm][1][p] += TP[p, a]; acc[nm][2][p] += a
                put("LoRA", k); put("base", 0); put("global", a_glob)
                same = tr[cat[tr] == cat[p]]
                put("category", int(np.nanargmax(np.nanmean(TC[same], 0))) if len(same) >= 3 else a_glob)
                sims = Xt[tr] @ Xt[p]
                nb = tr[np.argsort(-sims)[: args.knn_text]]
                put("text_knn", int(np.nanargmax(np.nanmean(TC[nb], 0))))
                # probe routers: evaluated on grids containing the probe pair r
                vals = {"global_a>=2": [], "probe": [], "category+probe": []}
                for r in range(PC.shape[1]):
                    s = S[p, r]
                    nbp = tr[np.argsort(np.abs(st[tr] - s))[: args.knn_probe]]
                    a_pr = argmax_allowed(np.nanmean(TC[nbp], 0), 2)
                    if len(same) >= 3:
                        nbc = same[np.argsort(np.abs(st[same] - s))[: args.knn_cat_probe]]
                        a_cp = argmax_allowed(np.nanmean(TC[nbc], 0), 2)
                    else:
                        a_cp = a_pr
                    for nm, a in (("global_a>=2", a_glob2), ("probe", a_pr), ("category+probe", a_cp)):
                        vals[nm].append((PC[p, r, a], PP[p, r, a], a))
                for nm, v in vals.items():
                    v = np.array(v)
                    acc[nm][0][p] += v[:, 0].mean(); acc[nm][1][p] += v[:, 1].mean(); acc[nm][2][p] += v[:, 2].mean()
    return {nm: [x / args.reps for x in v] for nm, v in acc.items()}


def oracle_crossfit(D, k, rng):
    """Per-prompt split chosen on one half of the (paired) seeds, evaluated on the other half; both directions."""
    n = D["n"]
    if k > n // 2:
        return None, None
    perms = [rng.permutation(n) for _ in range(D["P"])]
    A = [q[: n // 2] for q in perms]
    Bh = [q[n // 2:] for q in perms]
    TCa, TPa = tables(D, k, A)
    TCb, TPb = tables(D, k, Bh)
    va = np.array([TCb[p, int(np.nanargmax(TCa[p]))] for p in range(D["P"])])
    vb = np.array([TCa[p, int(np.nanargmax(TCb[p]))] for p in range(D["P"])])
    pa = np.array([TPb[p, int(np.nanargmax(TCa[p]))] for p in range(D["P"])])
    pb = np.array([TPa[p, int(np.nanargmax(TCb[p]))] for p in range(D["P"])])
    return (va + vb) / 2, (pa + pb) / 2


def boot_ci(x, rng):
    P = len(x)
    bs = np.array([x[rng.integers(0, P, P)].mean() for _ in range(args.B)])
    return [float(np.quantile(bs, 0.025)), float(np.quantile(bs, 0.975))]


# ------------------------------------------------------------------ main
t0 = time.time()
summary = dict(bench=args.bench, B_member=args.Bm, K=K, B=args.B, reps=args.reps, folds=args.folds, R=args.R,
               knn=dict(text=args.knn_text, probe=args.knn_probe, category_probe=args.knn_cat_probe),
               modes="modes_v1_nobg pooled over B+L", modes_sha256=md.modes_hash(),
               probe_cost="2 LoRA images generated first and kept in the grid: 0 extra images, constraint a >= 2; "
                          "+2 DINOv2 forward passes; one extra sequential stage", pairs={})
rep = ["# Prompt-aware router for MOSAIC (R5). Generated by code/scripts/analysis_router.py; do not edit.", "",
       f"SD3.5-M, {args.bench}, base vs Flow-GRPO GenEval LoRA, n = 32 paired seeds (pilot pools). Metric: correct-mode "
       "coverage@k (expected distinct correct modes, modes v1 pooled over base + LoRA). Routers choose the number of "
       "LoRA images a per prompt; cross-fitted over 5 prompt folds x "
       f"{args.reps} repetitions; per-prompt oracle cross-fitted over seed halves (k <= 16). CIs: paired bootstrap over "
       f"prompts (B = {args.B}) of the cross-fitted per-prompt values.",
       "", "Probe cost: the 2 probe images are LoRA images that stay in the grid, so the probe costs **0 extra images** "
       "inside the k budget (constraint a >= 2; at k = 2 the probe router is all-LoRA), plus 2 DINOv2 passes and one "
       "sequential stage. `global (a>=2)` isolates the effect of that constraint.", "",
       "Caveat: `category` uses the GenEval category tag of the prompt (benchmark metadata). At deployment it would have "
       "to be predicted from the text (rule-based parse or a classifier); `text kNN` (CLIP ViT-L/14 text embedding, label-free) "
       "is the deployable lower bound. Pools: SD3.5-M pilot (GenEval200, n = 32); results/audit uses the 150-prompt subset with n = 16.", ""]
_flagged = prov.guard([run_dir("sd35m", member_tag(m), args.bench) for m in args.Ls.split(",") + [args.Bm]], strict=True, need_sha=False)
for L in args.Ls.split(","):
    D = load_pair(L)
    rng = np.random.default_rng(0)
    Xt = text_embeddings(D["ids"])
    probe_train = np.array([mean_pairwise_sim(E) for E in D["EL"]])
    feats = dict(text=Xt, probe_train=probe_train)
    pr = dict(P=D["P"], n=D["n"], k={})
    rep += [f"## L = {L} (P = {D['P']} prompts)", "",
            "| k | LoRA | base | global a*(k) | global (a>=2) | category | text kNN | probe | category+probe | oracle (cross-fit) | oracle (in-sample) | best router - global [95% CI] |",
            "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for k in K:
        TC, TP = tables(D, k)
        pairs = np.stack([np.stack([rng.choice(D["n"], 2, replace=False) for _ in range(args.R)]) for _ in range(D["P"])])
        PC, PP, S = probe_tables(D, k, pairs)
        res = crossfit(D, TC, TP, PC, PP, S, feats, np.random.default_rng(1))
        orc, orp = oracle_crossfit(D, k, np.random.default_rng(2))
        ins = np.nanmax(TC, 1)
        brng = np.random.default_rng(3)
        row = {}
        for nm, (vc, vp, va) in res.items():
            row[nm] = dict(cov=float(vc.mean()), cov_ci=boot_ci(vc, brng), pass_=float(vp.mean()), mean_a=float(va.mean()),
                           sd_a=float(va.std()))
            if nm not in ("global",):
                d = vc - res["global"][0]
                row[nm]["gain_vs_global"] = float(d.mean())
                row[nm]["gain_vs_global_ci"] = boot_ci(d, brng)
            better = res["LoRA"][0] if res["LoRA"][0].mean() >= res["base"][0].mean() else res["base"][0]
            dbm = vc - better
            row[nm]["gain_vs_better_member"] = float(dbm.mean())
            row[nm]["gain_vs_better_member_ci"] = boot_ci(dbm, brng)
        if orc is not None:
            d = orc - res["global"][0]
            row["oracle_crossfit"] = dict(cov=float(orc.mean()), cov_ci=boot_ci(orc, brng), pass_=float(orp.mean()),
                                          gain_vs_global=float(d.mean()), gain_vs_global_ci=boot_ci(d, brng))
        row["oracle_insample"] = dict(cov=float(ins.mean()))
        row["probe_sim_corr_with_opt_share"] = float(np.corrcoef(probe_train, np.nanargmax(TC, 1) / k)[0, 1])
        pr["k"][str(k)] = row
        routers = ["category", "text_knn", "probe", "category+probe"]
        best = max(routers, key=lambda nm: row[nm]["cov"])
        f = lambda nm: f"{row[nm]['cov']:.3f}"  # noqa: E731
        oc = f"{row['oracle_crossfit']['cov']:.3f}" if "oracle_crossfit" in row else "n/a"
        g = row[best]
        rep.append(f"| {k} | {f('LoRA')} | {f('base')} | {f('global')} (a={row['global']['mean_a']:.1f}) | {f('global_a>=2')} | "
                   f"{f('category')} | {f('text_knn')} | {f('probe')} | {f('category+probe')} | {oc} | {row['oracle_insample']['cov']:.3f} | "
                   f"{best}: {g['gain_vs_global']:+.3f} [{g['gain_vs_global_ci'][0]:+.3f}, {g['gain_vs_global_ci'][1]:+.3f}] |")
        print(f"[router] {L} k={k} done ({time.time() - t0:.0f}s)", flush=True)
    rep += ["", "Gain over global, every router (coverage, [95% CI]); pass@k of the routed grids (check):", "",
            "| k | " + " | ".join(["category", "text kNN", "probe", "category+probe", "global (a>=2)", "oracle (cross-fit)"]) + " | pass@k global / best router |",
            "|---|---|---|---|---|---|---|---|"]
    for k in K:
        row = pr["k"][str(k)]
        cells = []
        for nm in ["category", "text_knn", "probe", "category+probe", "global_a>=2", "oracle_crossfit"]:
            if nm in row:
                cells.append(f"{row[nm]['gain_vs_global']:+.3f} [{row[nm]['gain_vs_global_ci'][0]:+.3f}, {row[nm]['gain_vs_global_ci'][1]:+.3f}]")
            else:
                cells.append("n/a")
        best = max(["category", "text_knn", "probe", "category+probe"], key=lambda nm: row[nm]["cov"])
        rep.append(f"| {k} | " + " | ".join(cells) + f" | {100 * row['global']['pass_']:.1f} / {100 * row[best]['pass_']:.1f} |")
    rep += ["", "Correlation (across prompts) between the probe feature (mean pairwise DINOv2 similarity of LoRA images) and "
            "the prompt's in-sample optimal LoRA share: " + ", ".join(f"k={k}: {pr['k'][str(k)]['probe_sim_corr_with_opt_share']:+.2f}" for k in K), ""]
    summary["pairs"][L] = pr
prov.stamp(summary, __file__)
summary["superseded_inputs"] = _flagged
json.dump(summary, open(os.path.join(args.out, "summary.json"), "w"), indent=1)
open(os.path.join(args.out, "REPORT.md"), "w").write("\n".join(rep) + "\n")
print("\n".join(rep))
