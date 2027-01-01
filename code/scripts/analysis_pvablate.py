"""Single-attribute prompt-rewrite ablation (pv4s / pv4v / pv4c / pv4b), companion to WS-R2's rewrite_ablation (CPU, mosaic env).
Workstream A, lead request 2026-11-06. WS-R2's script and files are not modified; this writes results/highacc/rewrite_ablation_pv4/.

python scripts/analysis_pvablate.py [--B 2000] [--members pv4s,pv4v,pv4c,pv4b]
  -> results/highacc/rewrite_ablation_pv4/{pvablate.json, tables.md}

Data: the 150 E2 GenEval prompts (data/prompts/geneval150_e2.jsonl), seeds j = 0..7 (the pv4 pools have 8 seeds; every reference member
is restricted to the same j < 8, so all contrasts are seed-paired). Families: pv4s style/lighting only, pv4v viewpoint/framing only,
pv4c object colour only (colour-open prompts only), pv4b setting/background only; references: tuned (geneval_nokl), pv1 (all attributes),
pv1@0.75 (MOSAIC's selection), pv3 (colour-free).
Per member: grid accuracy (GenEval detector; also Soft-TIFA where scored) by GenEval category and overall, and its change vs the tuned
model; distinct correct images among the 8 images (k = n = 8: the exact count) under main (layout x open colour), layout only, DINOv2
clusters (tau 0.34, pooled over all members listed), and the change vs the tuned model and vs pv1.
Uncertainty: paired prompt bootstrap (B = 2000, rng seed 0, the same resampled prompts for every quantity): mean, 95% CI, SE (SD of the
same draws, ddof = 1). pv4c is evaluated on its own prompt subset (colour-open prompts) and its references on the same subset.
"""
import argparse
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
sys.path.insert(0, HERE)
import analysis_provenance as prov  # noqa: E402
from mosaic import modes as md  # noqa: E402
from mosaic.analyze import load_scores  # noqa: E402
from mosaic.coverage import cluster_labels  # noqa: E402
from mosaic.embed import load_emb  # noqa: E402
from mosaic.io import load_prompts  # noqa: E402
from mosaic.metrics.verifier_analysis import load_v  # noqa: E402
from mosaic.paths import RESULTS  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--B", type=int, default=2000)
ap.add_argument("--tau", type=float, default=0.34)
ap.add_argument("--members", default="pv4s,pv4v,pv4c,pv4b")
ap.add_argument("--out", default=os.path.join(RESULTS, "highacc", "rewrite_ablation_pv4"))
a_ = ap.parse_args()
N, FAM, BENCH = 8, "sd35m", "geneval200"
FAMILY = {"pv4s": "style / lighting", "pv4v": "viewpoint / framing", "pv4c": "object colour", "pv4b": "setting / background"}
REF = {"tuned": "geneval_nokl", "pv1": "pv1-geneval_nokl", "pv1@0.75": "pv1-geneval_nokl|a=0.75", "pv3": "pv3-geneval_nokl"}
CATS = ["single_object", "two_object", "counting", "colors", "position", "color_attr"]
ids_all = [p["id"] for p in load_prompts("geneval150_e2")]
meta = {p["id"]: p for p in load_prompts(BENCH)}
MEM = dict(REF)
for m in a_.members.split(","):
    if m:
        MEM[m] = f"{m}-geneval_nokl"
sc = {s: load_scores(FAM, m, BENCH, "geneval") for s, m in MEM.items()}
st = {s: load_v(FAM, m, BENCH, "softtifa_qwen3vl") for s, m in MEM.items()}
emb = {s: load_emb(FAM, m, BENCH, "dinov2") for s, m in MEM.items()}
have = {s for s in MEM if sc[s] and all((i, j) in sc[s] for i in ids_all for j in range(N))
        or (s.startswith("pv4") and sc[s] and sum((i, 0) in sc[s] for i in ids_all) > 0)}
missing = sorted(set(MEM) - have)
print(f"[pvablate] members with scores: {sorted(have)}; missing / incomplete: {missing}", flush=True)


def prompts_of(s):
    """prompts on which member s has all N seeds (pv4c: colour-open prompts only)"""
    return [i for i in ids_all if all((i, j) in sc[s] for j in range(N))]


def boot(x, B=None, seed=0):
    x = np.asarray(x, float)
    r = np.random.default_rng(seed)
    bs = x[r.integers(0, len(x), size=(B or a_.B, len(x)))].mean(1)
    return dict(mean=float(x.mean()), ci=[float(np.quantile(bs, 0.025)), float(np.quantile(bs, 0.975))], se=float(np.std(bs, ddof=1)), n=int(len(x)))


def keys_of(s, i):
    rows = [sc[s][(i, j)] for j in range(N)]
    cor = [bool(r["correct"]) for r in rows]
    main = [md.geneval_mode_key(meta[i], dict(r, correct=True)) if c else None for r, c in zip(rows, cor)]
    return cor, main


res = dict(n_seeds=N, B=a_.B, tau=a_.tau, members={s: MEM[s] for s in have}, families={m: FAMILY.get(m) for m in have if m in FAMILY},
           missing=missing, per_member={})
lines = ["# Single-attribute prompt-rewrite ablation (pv4*), SD3.5-M GenEval no-KL, 8 paired seeds", "",
         "Accuracy change vs the tuned model in points, distinct correct among 8 images; mean +- bootstrap SE [95% CI]; paired prompts.", ""]
for m in [x for x in a_.members.split(",") if x in have]:
    P = prompts_of(m)
    sub = [s for s in ("tuned", "pv1", "pv1@0.75", "pv3", m) if s in have and all((i, j) in sc[s] for i in P for j in range(N))]
    cat = {i: meta[i].get("tag") or meta[i].get("category") for i in P}
    acc = {s: np.array([np.mean([bool(sc[s][(i, j)]["correct"]) for j in range(N)]) for i in P]) for s in sub}
    acc_st = {s: (np.array([np.mean([bool(st[s][(i, j)]["correct"]) for j in range(N)]) for i in P])
                  if st[s] and all((i, j) in st[s] for i in P for j in range(N)) else None) for s in sub}
    dist = {d: {s: np.zeros(len(P)) for s in sub} for d in ("main", "layout", "dinov2")}
    for pi, i in enumerate(P):
        kk = {s: keys_of(s, i) for s in sub}
        for s in sub:
            cor, main = kk[s]
            dist["main"][s][pi] = len({k for k in main if k is not None})
            dist["layout"][s][pi] = len({k.split("/")[0] for k in main if k is not None})
        if all(emb[s] is not None for s in sub):   # DINOv2 clusters of the pooled correct images of every member shown
            E, own = [], []
            for s in sub:
                for j in range(N):
                    if kk[s][0][j]:
                        E.append(emb[s][(i, j)]); own.append(s)
            if E:
                lab = cluster_labels(np.stack(E), a_.tau)
                for s in sub:
                    dist["dinov2"][s][pi] = len({l for l, o in zip(lab, own) if o == s})
    rec = dict(family=FAMILY.get(m), prompts=len(P), compared=sub, accuracy={}, distinct={})
    for c in CATS + ["all"]:
        msk = np.array([True] * len(P)) if c == "all" else np.array([cat[i] == c for i in P])
        if msk.sum() < 5:
            continue
        rec["accuracy"][c] = {s: dict(acc=boot(acc[s][msk]), d_vs_tuned=boot(acc[s][msk] - acc["tuned"][msk]),
                                      **({"d_vs_tuned_softtifa": boot(acc_st[s][msk] - acc_st["tuned"][msk])}
                                         if acc_st.get(s) is not None and acc_st.get("tuned") is not None else {})) for s in sub}
    for d in ("main", "layout", "dinov2"):
        if d == "dinov2" and not any(dist[d][s].any() for s in sub):
            continue
        rec["distinct"][d] = {s: dict(value=boot(dist[d][s]), d_vs_tuned=boot(dist[d][s] - dist[d]["tuned"]),
                                      **({"d_vs_pv1": boot(dist[d][s] - dist[d]["pv1"])} if "pv1" in sub else {})) for s in sub}
    res["per_member"][m] = rec
    f = lambda b: f"{b['mean']:+.3f} ±{b['se']:.3f} [{b['ci'][0]:+.3f}, {b['ci'][1]:+.3f}]"  # noqa: E731
    lines += [f"## {m}: {FAMILY.get(m)} ({len(P)} prompts)", "", "| category | " + " | ".join(f"Δacc {s}" for s in sub if s != "tuned") + " |",
              "|---" * len(sub) + "|"]
    for c, v in rec["accuracy"].items():
        lines.append(f"| {c} | " + " | ".join(f(v[s]["d_vs_tuned"]) for s in sub if s != "tuned") + " |")
    lines += ["", "| distinct (8 images) | " + " | ".join(sub) + " |", "|---" * (len(sub) + 1) + "|"]
    for d, v in rec["distinct"].items():
        lines.append(f"| {d} | " + " | ".join(f"{v[s]['value']['mean']:.2f} ±{v[s]['value']['se']:.2f}" for s in sub) + " |")
    lines.append("")
    print(f"[pvablate] {m} done ({len(P)} prompts)", flush=True)
prov.stamp(res, __file__)
os.makedirs(a_.out, exist_ok=True)
json.dump(res, open(os.path.join(a_.out, "pvablate.json"), "w"), indent=1)
open(os.path.join(a_.out, "tables.md"), "w").write("\n".join(lines) + "\n")
print("\n".join(lines))
