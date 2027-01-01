"""E7 sampler-calibration diagnostic (I3, CPU): does the training sampler (10-step SDE) read as 'novel' against a pool?
For pools ODE (geneval_nokl: deployment 40-step ODE) and SDE (e7pool_sde10: training sampler), per prompt, CORRECT images only:
  LOO covered rate within a pool  = P(another correct image of the same prompt in the same pool within DINOv2 cos dist tau)
  cross covered rate A vs B       = P(a correct image of A is within tau of some correct image of B)  (B has 16 images, A one)
  median nearest-neighbour distance. The reward pool is the SDE pool (same sampler as the training images); the ODE numbers
show how large the mismatch would have been. -> results/e7/pool/diag.{json,md}
"""
import json
import os
import sys

import numpy as np

_ROOT = os.environ.get("MOSAIC_ROOT", os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
sys.path.insert(0, os.path.join(_ROOT, "code", "third_party", "flow_grpo"))
sys.path.insert(0, os.path.join(_ROOT, "code"))
from flow_grpo import mosaic_e7 as e7  # noqa: E402

TAU = e7.TAU
pools = {name: e7.load_pool(member=m)[0] for name, m in (("ODE", "geneval_nokl"), ("SDE", "e7pool_sde10"))}
out = {"tau": TAU}


def nn_d(x, Y):
    return 1.0 - float(np.max(Y @ x)) if len(Y) else np.inf


for A in pools:
    for B in pools:
        cov, dd = [], []
        for pid, (EA, _) in pools[A].items():
            EB = pools[B].get(pid, (np.zeros((0, EA.shape[1] if len(EA) else 768)), 16))[0]
            for i in range(len(EA)):
                Y = np.delete(EB, i, axis=0) if A == B else EB
                d = nn_d(EA[i], Y)
                if np.isfinite(d):
                    dd.append(d); cov.append(d <= TAU)
        key = f"{A}_vs_{B}" + ("_LOO" if A == B else "")
        out[key] = dict(covered_rate=float(np.mean(cov)), median_nn_dist=float(np.median(dd)), n=len(cov))
md = ["# E7 sampler calibration (DINOv2 tau = %.2f; correct images only)" % TAU, "", "| comparison | covered rate | median NN distance | n |", "|---|---|---|---|"]
for k, v in out.items():
    if isinstance(v, dict):
        md.append(f"| {k} | {v['covered_rate']:.3f} | {v['median_nn_dist']:.3f} | {v['n']} |")
md += ["", "Reading: if SDE_vs_ODE covered rate << ODE_vs_ODE_LOO, an ODE pool would have paid the complement for sampler artefacts;"
       " the reward therefore uses the SDE pool (SDE_vs_SDE_LOO is the matched baseline)."]
json.dump(out, open(os.path.join(_ROOT, "results", "e7", "pool", "diag.json"), "w"), indent=1)
open(os.path.join(_ROOT, "results", "e7", "pool", "diag.md"), "w").write("\n".join(md) + "\n")
print("\n".join(md))
