"""Preview-seed-selection members as MOSAIC menu settings (CPU, mosaic env). Workstream A, lead decision 2026-10-28.

python scripts/analysis_sel_tables.py --L geneval_nokl [--R 100] [--workers 4]
-> results/e2/geneval200__<L>/sel_tables.json

A selection member s fills a block of b grid slots by WS-H's H1 rule (mosaic.highacc.sim.run_part: m*b candidate seeds of one
model, 16-step previews, OWLv2/SigLIP layout-colour feature, farthest-point + quality term qw), looking only at its own block
(it ignores the other settings' tiles, so its block is independent of them and the grid's expected coverage factorises:
E[distinct] = sum_modes 1 - P(mode not in s's block) * prod_iid fail_all). For every prompt and every b we estimate by R Monte-Carlo
draws of the candidate seeds: q_s(key; b) = P(mode key among the block's correct tiles) and the expected share of correct tiles,
under both judges (GenEval detector; Soft-TIFA Qwen3-VL). Mode keys = protocol v1 (modes_v1_nobg), the same keys the
portfolio uses, so labels pool exactly. NFE per selected tile = 2 * (p m + (40 - p)) (p = 16): m=4 -> 176 (2.2x), m=2 -> 112 (1.4x).
Approximation: the selection pools share seeds with the plain pools of the same model (alpha=0.5 j<16, LoRA j<16); the portfolio
treats them as independent draws (a deployed sampler would use fresh seeds).
"""
import argparse
import json
import os
import sys
from multiprocessing import Pool

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)
from mosaic import modes as md  # noqa: E402
from mosaic.analyze import load_scores  # noqa: E402
from mosaic.highacc import sim as HS  # noqa: E402
from mosaic.io import load_prompts  # noqa: E402
from mosaic.paths import RESULTS  # noqa: E402
import analysis_provenance as prov  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--L", default="geneval_nokl")
ap.add_argument("--R", type=int, default=100)
ap.add_argument("--workers", type=int, default=4)
ap.add_argument("--bench", default="geneval200")
a_ = ap.parse_args()
L = a_.L
A5 = f"{L}|a=0.5"
SEL = {f"sel:{A5}|m=4": (A5, 4), f"sel:{A5}|m=2": (A5, 2), f"sel:{L}|m=4": (L, 4), f"sel:{L}|m=2": (L, 2)}
FEAT, QW, PREV = "owl@16", 1.0, 16
meta = {p["id"]: p for p in load_prompts(a_.bench)}
from mosaic.compose.splits import split_ids  # noqa: E402
_sp = split_ids()
ids = sorted(_sp["dev"] + _sp["test"])   # GenEval150 = the E2 prompt set (WS-H pools cover these)
pools = HS.pools_for(L)
D = HS.Data(L, ids, {m: pools[m] for m in (L, A5)}, P=(PREV,), bench=a_.bench)
ok_m = {m for m in (L, A5) if m in D.avail and FEAT in D.avail[m] and "softtifa" in D.avail[m]}
SEL = {s: v for s, v in SEL.items() if v[0] in ok_m}
print(f"[sel] {L}: selection members {list(SEL)}; available {[(m, sorted(D.avail.get(m, []))) for m in (L, A5)]}", flush=True)
# geneval rows (detector boxes / colours) for the protocol-v1 key of every pool image
rows = {}
for m in ok_m:
    for tag, lo, hi in pools[m]:
        g = load_scores("sd35m", m, a_.bench, "geneval", tag)
        rows.update({(m, k[0], k[1]): r for k, r in g.items() if lo <= k[1] < hi})


def work(args):
    s, pi = args
    m, mm = SEL[s]
    pid = ids[pi]
    x = D.mp[(m, pi)]
    part = dict(member=m, method="sel", feat=FEAT, m=mm, qw=QW)
    bmax = min(16, len(x.js) // mm)
    rng = np.random.default_rng([7, pi, mm, len(m)])
    keyv = {v: [md.geneval_mode_key(meta[pid], dict(rows[(m, pid, int(j))], correct=bool(c))) for j, c in zip(x.js, x.cor[v])]
            for v in ("geneval", "softtifa")}
    out = {}
    for b in range(1, bmax + 1):
        cnt = {v: {} for v in keyv}
        accs = {v: 0.0 for v in keyv}
        for _ in range(a_.R):
            loc = HS.run_part(x, part, b, {}, set(), rng)
            for v in keyv:
                ks = {keyv[v][i] for i in loc if keyv[v][i] is not None}
                for kk in ks:
                    cnt[v][kk] = cnt[v].get(kk, 0) + 1
                accs[v] += float(np.mean([x.cor[v][i] for i in loc]))
        out[b] = {v: dict(q={kk: c / a_.R for kk, c in cnt[v].items()}, acc=accs[v] / a_.R) for v in keyv}
    return s, pid, bmax, out


jobs = [(s, pi) for s in SEL for pi in range(len(ids))]
res = {s: dict(member=SEL[s][0], m=SEL[s][1], feat=FEAT, qw=QW, nfe_per_tile=2 * (PREV * SEL[s][1] + (HS.STEPS - PREV)), prompts={})
       for s in SEL}
with Pool(a_.workers) as pool:
    for i, (s, pid, bmax, o) in enumerate(pool.imap_unordered(work, jobs, chunksize=4)):
        res[s]["prompts"][pid] = dict(bmax=bmax, b={str(b): v for b, v in o.items()})
        if i % 100 == 0:
            print(f"[sel] {i}/{len(jobs)}", flush=True)
out = dict(L=L, R=a_.R, members=res)
prov.stamp(out, __file__)
od = os.path.join(RESULTS, "e2", f"{a_.bench}__{L}")
json.dump(out, open(os.path.join(od, "sel_tables.json"), "w"))
print(f"[sel] wrote {od}/sel_tables.json")
