"""Pre-declared teaser selection rule (lead, 2026-10-26) for the portfolio teaser. CPU, mosaic env. Workstream A.

python scripts/analysis_teaser_rule.py [--L geneval_nokl] [--k 8]

RULE (declared before looking at any candidate grid):
 1. Held-out portfolio: 2-fold cross-fit over the 150 E2 prompts (fold seed 2026). On each training half the portfolio points
    (analysis_portfolio.py, full menu) are fitted and the operating point is chosen by the shared rule with threshold
    t = LoRA accuracy (training half) - 1/k   ("matched grid accuracy: at most one more wrong image than the LoRA").
 2. On the test half, each prompt's expected coverage gain at k = (portfolio coverage - LoRA coverage), unbiased over seeds; eligible
    if the prompt's expected portfolio grid accuracy >= its LoRA grid accuracy - 1/k. Prompts ranked by gain; top quartile kept.
 3. Displayed grid: seeds j = 0..k-1 for both grids (same seeds), portfolio tiles assigned to members in menu order of the share
    vector. Among top-quartile prompts, keep those whose displayed portfolio grid has no more wrong images than the displayed LoRA
    grid (prefer all correct), and pick the largest (displayed portfolio modes - displayed LoRA modes); ties -> larger expected gain.
 Reported: the chosen prompt's gain percentile among eligible prompts, the rule, and the full ranked list (for the supp gallery).
Writes MOSAIC/figures/teaser_rule.json.
"""
import argparse
import json
import os
import sys

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--L", default="geneval_nokl")
ap.add_argument("--k", type=int, default=8)
a_ = ap.parse_args()
HERE = os.path.dirname(os.path.abspath(__file__))
src = open(os.path.join(HERE, "analysis_portfolio.py")).read()
head = src.split("res = dict(family=FAMILY, bench=args.bench")[0]
argv0 = list(sys.argv)
sys.argv = [sys.argv[0], "--L", a_.L, "--ks", str(a_.k), "--skip_ablation"]
g = {"__file__": os.path.join(HERE, "analysis_portfolio.py"), "__name__": "portfolio_lib"}
exec(compile(head, "analysis_portfolio.py(head)", "exec"), g)
sys.argv = argv0
P, L, Bm, k, n = g["P"], g["L"], g["Bm"], a_.k, g["n"]
ids, acc1, cov_pp, acc_pp, portfolio_points, sc, meta = g["ids"], g["acc1"], g["cov_pp"], g["acc_pp"], g["portfolio_points"], g["sc"], g["meta"]
md, prov = g["md"], g["prov"]
from mosaic.io import read_jsonl_glob  # noqa: E402
from mosaic.paths import ROOT, run_dir  # noqa: E402
from mosaic.tags import member_tag  # noqa: E402

menu = g["DEFAULT_MENU"]   # the method menu, defined once in analysis_portfolio.py
rng = np.random.default_rng(2026)
perm = rng.permutation(P)
folds = [perm[: P // 2], perm[P // 2:]]
covL = cov_pp([L], (k,), k)
accL = acc1[L]
rows = []
for f in range(2):
    tr, te = folds[1 - f], folds[f]
    pts = portfolio_points(menu, k, tr)
    t = accL[tr].mean() - 1.0 / k
    best, bb = -np.inf, None
    for b in pts:
        c, a = cov_pp(menu, b, k), acc_pp(menu, b, k)
        if a[tr].mean() >= t - 1e-12 and c[tr].mean() > best:
            best, bb = c[tr].mean(), b
    c, a = cov_pp(menu, bb, k), acc_pp(menu, bb, k)
    for p in te:
        rows.append(dict(id=ids[p], fold=f, shares=list(bb), gain=float(c[p] - covL[p]), acc_port=float(a[p]), acc_lora=float(accL[p]),
                         eligible=bool(a[p] >= accL[p] - 1.0 / k - 1e-12)))
elig = sorted([r for r in rows if r["eligible"]], key=lambda r: -r["gain"])
gains = np.array([r["gain"] for r in elig])
q75 = float(np.quantile(gains, 0.75))
top = [r for r in elig if r["gain"] >= q75]
paths = {}
need = set(menu)
for m in need:
    for r in read_jsonl_glob(os.path.join(run_dir("sd35m", member_tag(m), "geneval200"), "index", "*.jsonl")):
        paths[(m, r["id"], r["j"])] = r["path"]


def displayed(r):
    pid = r["id"]
    seq = [m for m, s_ in zip(menu, r["shares"]) for _ in range(s_)]
    ms = sorted(set(seq) | {L})
    keys = {m: [md.geneval_mode_key(meta[pid], sc[m][(pid, j)]) for j in range(n)] for m in ms}
    lab = md.mode_labels(keys, None, None)
    pt = [dict(j=j, member=m, path=paths[(m, pid, j)], correct=bool(sc[m][(pid, j)]["correct"]), mode=int(lab[m][j])) for j, m in enumerate(seq)]
    lt = [dict(j=j, member=L, path=paths[(L, pid, j)], correct=bool(sc[L][(pid, j)]["correct"]), mode=int(lab[L][j])) for j in range(k)]
    st = lambda gg: dict(correct=sum(x["correct"] for x in gg), modes=len({x["mode"] for x in gg if x["mode"] >= 0}))  # noqa: E731
    return dict(portfolio_grid=pt, lora_grid=lt, portfolio_stat=st(pt), lora_stat=st(lt))


cands = []
for r in top:
    d = displayed(r)
    ok = d["portfolio_stat"]["correct"] >= d["lora_stat"]["correct"]
    cands.append(dict(r, **d, ok=ok, all_correct=d["portfolio_stat"]["correct"] == k,
                      dmodes=d["portfolio_stat"]["modes"] - d["lora_stat"]["modes"]))
pool = [c for c in cands if c["ok"]] or cands
pool.sort(key=lambda c: (c["all_correct"], c["dmodes"], c["gain"]), reverse=True)
chosen = pool[0]
pct = float(100 * np.mean(gains <= chosen["gain"]))
out = dict(rule=__doc__.split("RULE (declared before looking at any candidate grid):")[1].split("Reported:")[0].strip(), L=L, k=k,
           n_prompts=P, n_eligible=len(elig), q75_gain=q75, n_top=len(top), menu=menu,
           chosen=dict(id=chosen["id"], prompt=meta[chosen["id"]]["prompt"], tag=meta[chosen["id"]]["tag"], gain=chosen["gain"], gain_percentile=pct,
                       shares=dict(zip(menu, chosen["shares"])), acc_port=chosen["acc_port"], acc_lora=chosen["acc_lora"],
                       portfolio_grid=chosen["portfolio_grid"], lora_grid=chosen["lora_grid"], portfolio_stat=chosen["portfolio_stat"],
                       lora_stat=chosen["lora_stat"]),
           top_quartile=[dict(id=c["id"], prompt=meta[c["id"]]["prompt"], gain=c["gain"], ok=c["ok"], dmodes=c["dmodes"],
                              portfolio_stat=c["portfolio_stat"], lora_stat=c["lora_stat"]) for c in cands],
           ranked_eligible=[dict(id=r["id"], gain=r["gain"]) for r in elig])
prov.stamp(out, __file__)
json.dump(out, open(os.path.join(ROOT, "MOSAIC", "figures", "teaser_rule.json"), "w"), indent=1)
print(f"eligible {len(elig)}/{P}, top quartile {len(top)} (gain >= {q75:.2f}); chosen {chosen['id']} {meta[chosen['id']]['prompt']!r} "
      f"gain {chosen['gain']:+.2f} (pct {pct:.0f}) shown L {chosen['lora_stat']} P {chosen['portfolio_stat']} shares {chosen['shares']}")
for c in cands[:12]:
    print("  ", c["id"], meta[c["id"]]["prompt"][:45], f"{c['gain']:+.2f}", c["lora_stat"], c["portfolio_stat"], "ok" if c["ok"] else "-")
