"""Seeded prompt selection for the teaser (REVIEW §5.3) and the R8 collapse figure (CPU, mosaic env). Workstream A.

python scripts/analysis_qual_select.py [--L geneval_nokl] [--k 8] [--a 3]

Population: the 150 E2/audit GenEval prompts (data/prompts/geneval150_e2.jsonl), seeds j < 16 of the pilot pools
(= results/audit/sd35-geneval-nokl inputs). Modes v1 pooled over B + L. Interior-optimum set at k: prompts whose own
best split (unbiased coverage@k table over a = 0..k LoRA images) beats both endpoints. From it, a seeded random
choice (numpy default_rng): teaser = 1 prompt (seed 2027); collapse figure = 4 other prompts (seed 2028).
Displayed grids use seeds j = 0..k-1: LoRA grid = LoRA images j = 0..k-1; MOSAIC grid = LoRA j < a, base j >= a, where a is
the held-out split of results/audit/sd35-geneval-nokl at k (a_best). Writes MOSAIC/figures/qual_select.json.
"""
import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import analysis_provenance as prov  # noqa: E402
from mosaic import coverage as cv  # noqa: E402
from mosaic import modes as md  # noqa: E402
from mosaic import passk as pk  # noqa: E402
from mosaic.analyze import load_scores  # noqa: E402
from mosaic.io import load_prompts, read_jsonl_glob  # noqa: E402
from mosaic.paths import ROOT, run_dir  # noqa: E402
from mosaic.tags import member_tag  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--L", default="geneval_nokl")
ap.add_argument("--k", type=int, default=8)
ap.add_argument("--n", type=int, default=16)
ap.add_argument("--n_collapse", type=int, default=4)
args = ap.parse_args()
L, Bm, k, n = args.L, "base", args.k, args.n
audit = json.load(open(os.path.join(ROOT, "results", "audit", "sd35-geneval-" + L.split("_")[1], "summary.json")))
a = int(audit["coverage"]["modes_v1_nobg"][str(k)]["a_best"])
ids150 = [p["id"] for p in load_prompts("geneval150_e2")]
meta = {p["id"]: p for p in load_prompts("geneval200")}
sc = {m: load_scores("sd35m", m, "geneval200", "geneval") for m in (L, Bm)}
paths = {}
for m in (L, Bm):
    for r in read_jsonl_glob(os.path.join(run_dir("sd35m", m, "geneval200"), "index", "*.jsonl")):
        paths[(m, r["id"], r["j"])] = r["path"]
rows, interior = {}, []
for pid in ids150:
    keys = {m: [md.geneval_mode_key(meta[pid], sc[m][(pid, j)]) for j in range(n)] for m in (L, Bm)}
    lab = md.mode_labels(keys, None, None)
    M = int(max(lab[L].max(initial=-1), lab[Bm].max(initial=-1)) + 1)
    cL, cB = cv.mode_counts(lab[L], M), cv.mode_counts(lab[Bm], M)
    T = np.array([float(np.sum(1 - pk.fail_all(n, cL, b) * pk.fail_all(n, cB, k - b))) if M else 0.0 for b in range(k + 1)])
    if T[1:k].max() > max(T[0], T[k]) + 1e-9:
        interior.append(pid)
    rows[pid] = dict(prompt=meta[pid]["prompt"], tag=meta[pid]["tag"], table=T.tolist(), a_prompt=int(T.argmax()),
                     lora=[dict(j=j, path=paths[(L, pid, j)], correct=bool(sc[L][(pid, j)]["correct"]), mode=int(lab[L][j])) for j in range(n)],
                     base=[dict(j=j, path=paths[(Bm, pid, j)], correct=bool(sc[Bm][(pid, j)]["correct"]), mode=int(lab[Bm][j])) for j in range(n)])
interior = sorted(interior)
teaser = [interior[i] for i in np.random.default_rng(2027).choice(len(interior), 1, replace=False)]
rest = [p for p in interior if p not in teaser]
collapse = sorted(rest[i] for i in np.random.default_rng(2028).choice(len(rest), args.n_collapse, replace=False))


def grids(pid):
    r = rows[pid]
    lg = r["lora"][:k]
    mg = r["lora"][:a] + r["base"][a:k]
    stat = lambda g: dict(correct=sum(t["correct"] for t in g), modes=len({t["mode"] for t in g if t["mode"] >= 0}))  # noqa: E731
    return dict(id=pid, prompt=r["prompt"], tag=r["tag"], lora_grid=lg, mosaic_grid=[dict(t, member="L" if i < a else "B") for i, t in enumerate(mg)],
                lora_stat=stat(lg), mosaic_stat=stat(mg), expected_cov_lora=r["table"][k], expected_cov_mosaic=r["table"][a],
                a_prompt=r["a_prompt"])


# ---- portfolio grids (candidate final method): held-out share vector at k (view u) from results/e2/geneval200__<L>/portfolio.json
pf_path = os.path.join(ROOT, "results", "e2", f"geneval200__{L}", "portfolio.json")
portfolio = None
if os.path.exists(pf_path):
    pf = json.load(open(pf_path))
    pkk = pf["per_k"].get(str(k))
    if pkk:
        shares = eval(pkk["point"]["u|portfolio"]["choice"])
        menu = pkk["menu"]
        seq = [m for m, s_ in zip(menu, shares) for _ in range(s_)]
        msc = {m: load_scores("sd35m", m, "geneval200", "geneval") for m in set(seq) | {L, Bm}}
        mpath = {}
        for m in set(seq):
            for r in read_jsonl_glob(os.path.join(run_dir("sd35m", member_tag(m), "geneval200"), "index", "*.jsonl")):
                mpath[(m, r["id"], r["j"])] = r["path"]
        mpath.update({(m, i, j): pth for (m, i, j), pth in paths.items()})

        def pgrid(pid):
            ms = sorted(set(seq) | {L, Bm})
            keys = {m: [md.geneval_mode_key(meta[pid], msc[m][(pid, j)]) for j in range(n)] for m in ms}
            lab = md.mode_labels(keys, None, None)
            tiles = [dict(j=j, member=m, path=mpath[(m, pid, j)], correct=bool(msc[m][(pid, j)]["correct"]), mode=int(lab[m][j])) for j, m in enumerate(seq)]
            ltiles = [dict(j=j, member=L, path=mpath[(L, pid, j)], correct=bool(msc[L][(pid, j)]["correct"]), mode=int(lab[L][j])) for j in range(k)]
            st = lambda g: dict(correct=sum(t["correct"] for t in g), modes=len({t["mode"] for t in g if t["mode"] >= 0}))  # noqa: E731
            return dict(id=pid, portfolio_grid=tiles, lora_grid_joint=ltiles, portfolio_stat=st(tiles), lora_stat_joint=st(ltiles))
        gal_ids = sorted(ids150[i] for i in np.random.default_rng(2029).choice(len(ids150), 10, replace=False))
        portfolio = dict(source=os.path.relpath(pf_path, ROOT), view="u", shares=dict(zip(menu, shares)), seq=seq,
                         teaser=pgrid(teaser[0]), collapse=[pgrid(p_) for p_ in collapse],
                         gallery_rule="10 prompts drawn by numpy default_rng(2029) from ALL 150 E2 prompts (not only interior ones)",
                         gallery=[dict(pgrid(p_), prompt=meta[p_]["prompt"]) for p_ in gal_ids])

out = dict(portfolio=portfolio, L=L, k=k, a=a, n=n, population="geneval150_e2", n_prompts=len(ids150), n_interior=len(interior),
           rule="seeded numpy default_rng choice from the interior-optimum set at k (teaser seed 2027, collapse seed 2028)",
           teaser=grids(teaser[0]), collapse=[grids(p) for p in collapse])
prov.stamp(out, __file__)
dst = os.path.join(ROOT, "MOSAIC", "figures", "qual_select.json")
json.dump(out, open(dst, "w"), indent=1)
print(f"a={a}, interior {len(interior)}/{len(ids150)}; teaser {teaser} {out['teaser']['prompt']!r} "
      f"L {out['teaser']['lora_stat']} M {out['teaser']['mosaic_stat']}")
if portfolio:
    print(" portfolio teaser", portfolio["teaser"]["portfolio_stat"], "LoRA", portfolio["teaser"]["lora_stat_joint"])
    for g in portfolio["collapse"]:
        print(" portfolio collapse", g["id"], g["portfolio_stat"], "LoRA", g["lora_stat_joint"])
for g in out["collapse"]:
    print(" collapse", g["id"], repr(g["prompt"]), g["lora_stat"], g["mosaic_stat"])
