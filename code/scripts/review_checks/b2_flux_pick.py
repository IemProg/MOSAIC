"""Reviewer check B2 (2026-11-13): FLUX.1-dev PickScore, does the modal MOSAIC mix (6 rewrites + 1 base + 1 LoRA 0.75) meet the tuned-accuracy
target more often than plain rewrites? Same 50 halvings (rng 1) as final.json. mosaic env, CPU:
  PYTHONNOUSERSITE=1 python code/scripts/review_checks/b2_flux_pick.py  -> results/review_checks/b2_flux_pick.json"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import protocol  # noqa: E402

G = protocol.load("flux-pick")
L, Bm, PV, P, acc_pp, cov_pp, acc1 = (G[x] for x in ("L", "Bm", "PV", "P", "acc_pp", "cov_pp", "acc1"))
L75 = f"{L}|a=0.75"
cands = {"pv x8": ([PV], (8,)), "pv x6, base x1, L|a=0.75 x1": ([PV, Bm, L75], (6, 1, 1)), "pv x7, L|a=0.75 x1": ([PV, L75], (7, 1)),
         "pv x6, L|a=0.75 x2": ([PV, L75], (6, 2))}
r0 = np.random.default_rng(1)
rec = {c: dict(feasible=0, sel_acc=[], ev_acc=[], ev_cov=[]) for c in cands}
tg = []
for _ in range(50):
    perm = np.arange(P)[r0.permutation(P)]
    sel, ev = perm[: P // 2], perm[P // 2:]
    t = acc1[L][sel].mean() - 0.02
    tg.append(t)
    for c, (m, b) in cands.items():
        a = acc_pp(m, b, 8)
        rec[c]["feasible"] += int(a[sel].mean() >= t - 1e-12)
        rec[c]["sel_acc"].append(float(a[sel].mean())); rec[c]["ev_acc"].append(float(a[ev].mean())); rec[c]["ev_cov"].append(float(cov_pp(m, b, 8)[ev].mean()))
out = dict(target_mean=float(np.mean(tg)), full_sample_acc={m: float(acc1[m].mean()) for m in (L, Bm, PV, L75)},
           candidates={c: dict(feasible_halvings=v["feasible"], sel_acc=float(np.mean(v["sel_acc"])), heldout_acc=float(np.mean(v["ev_acc"])),
                                heldout_cov=float(np.mean(v["ev_cov"]))) for c, v in rec.items()})
json.dump(out, open(os.path.join(protocol.RES, "review_checks", "b2_flux_pick.json"), "w"), indent=1)
print(json.dumps(out, indent=1))
