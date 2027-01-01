"""Mode-definition robustness of correct-mode coverage (WS M, review R4-iii). CPU only.

Definitions (fixed before results; all on CORRECT images only, labels pooled over base + all LoRAs of a prompt):
  v1          protocol v1 layout x open colour (GenEval detections; modes_v1_nobg) -- the paper's definition
  dino_t4     DINOv2 agglomerative clusters, tau from the frozen calibration curve for target 4 clusters (0.46)
  dino_t8     DINOv2 clusters at the calibrated tau (0.34, target 8)
  dino_t16    DINOv2 clusters, tau for target 16 clusters (0.22)
  dreamsim_t8 DreamSim clusters, tau calibrated with the protocol-v1 rule (50 hash-chosen prompts, base images,
              target 8 clusters at n = 32, grid 0.02..0.60) -- computed here, written to summary.json
  vlm         Qwen3-VL attribute tuple (open colours, style, background, framing; mosaic.metrics.vlm_attrs)
Systems: base, each LoRA, MOSAIC_S with a* (number of LoRA images) chosen per k under v1 on held-out prompts (2-fold,
seed 0) and then FIXED across definitions (the deployed system), plus a* re-chosen under each definition.
Per definition and k: unbiased coverage@k per prompt (mosaic.coverage), paired prompt bootstrap (B) of means and of
MOSAIC - better endpoint; Kendall tau between the system rankings of every pair of definitions.

python -m mosaic.metrics.modes_robustness [--verifier geneval|softtifa_qwen3vl] [--K 4,8,16] [--B 1000]
"""
from __future__ import annotations

import argparse
import json
import os
from itertools import combinations

import numpy as np
from scipy.stats import kendalltau

from .. import coverage as cv
from .. import modes as md
from ..analyze import align
from ..embed import load_emb
from ..io import load_prompts, read_jsonl
from ..paths import RESULTS
from .embed_extra import load_emb_m
from .provenance import provenance
from .verifier_analysis import verdicts
from .vlm_attrs import out_path as vlm_path

OUT = os.path.join(RESULTS, "metrics", "modes_robustness")
DINO_TAU = {"dino_t4": 0.46, "dino_t8": 0.34, "dino_t16": 0.22}


def calibrate_tau(E_base, ids, target=8.0, grid=(0.02, 0.60, 0.01)):
    cal = md.calibration_prompts(ids)
    taus = np.arange(grid[0], grid[1] + 1e-9, grid[2])
    means = [float(np.mean([len(set(cv.cluster_labels(E_base[ids.index(i)], t))) for i in cal])) for t in taus]
    j = int(np.argmin([abs(m - target) for m in means]))
    return round(float(taus[j]), 4), means[j]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--family", default="sd35m")
    ap.add_argument("--bench", default="geneval200")
    ap.add_argument("--C", default="base")
    ap.add_argument("--S", default="geneval_kl,geneval_nokl")
    ap.add_argument("--verifier", default="geneval")
    ap.add_argument("--K", default="4,8,16")
    ap.add_argument("--B", type=int, default=1000)
    ap.add_argument("--out", default=OUT)
    args = ap.parse_args(argv)
    Ss = args.S.split(",")
    members = [args.C] + Ss
    meta = {p["id"]: p for p in load_prompts(args.bench)}
    maps = []
    for m in members:
        vd, ge = verdicts(args.family, m, args.bench)
        maps.append({k: dict(r, correct=vd[args.verifier][k]) for k, r in ge.items() if k in vd[args.verifier]})
    ids, js_by, rows, n = align(maps)
    P = len(ids)
    cor = {m: np.array([[bool(r["correct"]) for r in rows[mi][i]] for i in range(P)]) for mi, m in enumerate(members)}

    def feats(name):
        out = {}
        for m in members:
            e = load_emb(args.family, m, args.bench, name) if name == "dinov2" else load_emb_m(args.family, m, args.bench, name)
            if e is None or any((pid, j) not in e for pid in ids for j in js_by[pid]):
                return None
            out[m] = np.stack([[e[(pid, j)] for j in js_by[pid]] for pid in ids])
        return out

    Fd, Fs = feats("dinov2"), feats("dreamsim")
    vlm = {}
    for m in members:
        p = vlm_path(args.family, m, args.bench)
        vlm[m] = {(r["id"], r["j"]): r["attrs"] for r in read_jsonl(p)} if os.path.exists(p) else {}
    have_vlm = all(all((pid, j) in vlm[m] for pid in ids for j in js_by[pid]) for m in members)
    info = {}
    defs = ["v1"] + (list(DINO_TAU) if Fd else [])
    if Fs:
        tau_ds, mc = calibrate_tau(Fs[args.C], ids)
        info["dreamsim_tau"] = dict(tau=tau_ds, mean_clusters=mc)
        defs.append("dreamsim_t8")
    if have_vlm:
        defs.append("vlm")

    def labels(dname, i):
        pid = ids[i]
        if dname == "v1":
            keys = {m: [md.geneval_mode_key(meta[pid], r) for r in rows[mi][i]] for mi, m in enumerate(members)}
            return md.mode_labels(keys, None, None)
        if dname == "vlm":
            keys = {m: ["|".join(f"{a}={b}" for a, b in sorted(vlm[m][(pid, j)].items())) if cor[m][i, jj] else None
                        for jj, j in enumerate(js_by[pid])] for m in members}
            return md.mode_labels(keys, None, None)
        F, tau = (Fd, DINO_TAU[dname]) if dname.startswith("dino") else (Fs, info["dreamsim_tau"]["tau"])
        keys = {m: ["c" if cor[m][i, j] else None for j in range(n)] for m in members}
        return md.mode_labels(keys, {m: F[m][i] for m in members}, tau)

    K = [int(x) for x in args.K.split(",")]
    # per definition: per-prompt counts -> coverage tables
    tabs = {}
    for d in defs:
        tabs[d] = {}
        cnts = []
        for i in range(P):
            L = labels(d, i)
            M = int(max(L[m].max(initial=-1) for m in members) + 1)
            cnts.append({m: cv.mode_counts(L[m], M) for m in members})
        for k in K:
            for S in Ss:
                prom = [dict(nS=n, nC=n, cntS=c[S], cntC=c[args.C]) for c in cnts]
                tabs[d][(S, k)] = cv.coverage_table(prom, k)       # (P, k+1), column a = a images from S
    # a* under v1, 2-fold held-out (fixed system), and re-chosen per definition
    perm = np.random.default_rng(0).permutation(P)
    A, Bf = perm[: P // 2], perm[P // 2:]

    def astar(T):
        a = np.zeros(P, int)
        a[Bf] = int(np.argmax(T[A].mean(0))); a[A] = int(np.argmax(T[Bf].mean(0)))
        return a

    res = dict(family=args.family, bench=args.bench, verifier=args.verifier, P=P, n=n, B=args.B, definitions=defs,
               dino_tau=DINO_TAU, **info, modes_sha256=md.modes_hash(), **provenance(), per_k={}, kendall={})
    rng = np.random.default_rng(0)
    boots = rng.integers(0, P, (args.B, P))
    for k in K:
        res["per_k"][str(k)] = {}
        a_fix = {S: astar(tabs["v1"][(S, k)]) for S in Ss}
        for d in defs:
            vals = {args.C: tabs[d][(Ss[0], k)][:, 0]}
            for S in Ss:
                T = tabs[d][(S, k)]
                vals[S] = T[:, k]
                vals[f"mosaic_{S}"] = T[np.arange(P), a_fix[S]]
                vals[f"mosaic_{S}_rechosen"] = T[np.arange(P), astar(T)]
            e = {}
            for name, v in vals.items():
                bs = v[boots].mean(1)
                e[name] = [float(v.mean()), float(np.quantile(bs, .025)), float(np.quantile(bs, .975))]
            for S in Ss:
                for mos in (f"mosaic_{S}", f"mosaic_{S}_rechosen"):
                    # gain over the better endpoint (chosen inside each resample)
                    g = vals[mos][boots].mean(1) - np.maximum(vals[S][boots].mean(1), vals[args.C][boots].mean(1))
                    g0 = vals[mos].mean() - max(vals[S].mean(), vals[args.C].mean())
                    e[f"gain:{mos}"] = [float(g0), float(np.quantile(g, .025)), float(np.quantile(g, .975))]
            res["per_k"][str(k)][d] = e
        systems = [args.C] + Ss + [f"mosaic_{S}" for S in Ss]
        kt = {}
        for d1, d2 in combinations(defs, 2):
            x = [res["per_k"][str(k)][d1][s][0] for s in systems]
            y = [res["per_k"][str(k)][d2][s][0] for s in systems]
            kt[f"{d1}~{d2}"] = float(kendalltau(x, y).statistic)
        res["kendall"][str(k)] = dict(systems=systems, tau=kt,
                                      ranking={d: sorted(systems, key=lambda s: -res["per_k"][str(k)][d][s][0]) for d in defs})
    os.makedirs(args.out, exist_ok=True)
    tag = "" if args.verifier == "geneval" else f"_{args.verifier}"
    json.dump(res, open(os.path.join(args.out, f"summary{tag}.json"), "w"), indent=1)
    open(os.path.join(args.out, f"TABLES{tag}.md"), "w").write(to_md(res))
    print(to_md(res))


def to_md(res):
    L = [f"# Mode-definition robustness (auto: mosaic.metrics.modes_robustness; verifier {res['verifier']}; P = {res['P']}, "
         f"n = {res['n']}, B = {res['B']}; MOSAIC a* chosen under v1 on held-out prompts and fixed; 'rechosen' = a* re-chosen "
         f"under each definition)", "", f"DreamSim tau: {res.get('dreamsim_tau')}; DINOv2 taus: {res['dino_tau']}", ""]
    for k, dd in res["per_k"].items():
        systems = res["kendall"][k]["systems"]
        L += [f"## k = {k}: coverage@k (distinct correct modes) mean [95% CI]", "",
              "| definition | " + " | ".join(systems) + " | gain MOSAIC-noKL vs better endpoint | gain MOSAIC-KL vs better endpoint |",
              "|---" * (len(systems) + 3) + "|"]
        for d, e in dd.items():
            gn = e.get("gain:mosaic_geneval_nokl"); gk = e.get("gain:mosaic_geneval_kl")
            f = lambda v: f"{v[0]:+.2f} [{v[1]:+.2f}, {v[2]:+.2f}]" if v else "-"
            L.append(f"| {d} | " + " | ".join(f"{e[s][0]:.2f} [{e[s][1]:.2f}, {e[s][2]:.2f}]" for s in systems) + f" | {f(gn)} | {f(gk)} |")
        L += ["", "Rankings: " + "; ".join(f"{d}: {' > '.join(r)}" for d, r in res["kendall"][k]["ranking"].items()), "",
              "Kendall tau between definitions: " + ", ".join(f"{p} {t:.2f}" for p, t in res["kendall"][k]["tau"].items()), ""]
    return "\n".join(L) + "\n"


if __name__ == "__main__":
    main()
