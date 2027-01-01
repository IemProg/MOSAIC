"""E7 training-tau calibration (CPU). At the frozen geneval200 DINOv2 tau = 0.34 almost every correct tuned image is within tau of
another one (results/e7/pool/diag.md: LOO covered 0.999), so the NN-coverage reward would be flat. Rule (fixed before any
complement image exists): tau_train = the tau at which the mean number of DINOv2 modes (average-linkage clusters at tau) among the
correct SDE-pool images of a prompt equals the mean number of protocol-v1 modes among the same images (granularity matched to the
evaluation modes on the TUNED pool only; no complement and no evaluation prompt involved). Also reports covered rates per tau.
-> results/e7/pool/tau_calib.{json,md}
"""
import json
import os
import sys

import numpy as np

R = os.environ.get("MOSAIC_ROOT", os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
sys.path.insert(0, os.path.join(R, "code", "third_party", "flow_grpo"))
sys.path.insert(0, os.path.join(R, "code"))
from flow_grpo import mosaic_e7 as e7  # noqa: E402
from mosaic.coverage import cluster_labels  # noqa: E402
from mosaic.io import read_jsonl  # noqa: E402
from mosaic.modes import geneval_mode_key  # noqa: E402
meta = {p["id"]: p for p in read_jsonl(f"{R}/results/e7/e7train512.jsonl")}
sc = read_jsonl(f"{R}/results/sd35m/e7pool_sde10/e7train512/scores_geneval.jsonl")
v1 = {}
for r in sc:
    k = geneval_mode_key(meta[r["id"]], r)
    if k is not None:
        v1.setdefault(r["id"], set()).add(k)
mean_v1 = float(np.mean([len(v1.get(i, ())) for i in meta]))
sde, _ = e7.load_pool(member="e7pool_sde10")
ode, _ = e7.load_pool(member="geneval_nokl")
taus = np.round(np.arange(0.02, 0.36, 0.02), 2)
rows = []
for t in taus:
    ncl = [len(set(cluster_labels(E, t))) if len(E) > 1 else len(E) for E, _ in sde.values()]

    def cov(A, B, loo):
        c = []
        for pid, (EA, _) in A.items():
            EB = B.get(pid, (np.zeros((0, 768)), 16))[0]
            for i in range(len(EA)):
                Y = np.delete(EB, i, 0) if loo else EB
                if len(Y):
                    c.append((1 - np.max(Y @ EA[i])) <= t)
        return float(np.mean(c))
    rows.append(dict(tau=float(t), mean_dino_modes=float(np.mean(ncl)), sde_loo=cov(sde, sde, True), sde_vs_ode=cov(sde, ode, False),
                     ode_loo=cov(ode, ode, True)))
best = min(rows, key=lambda r: abs(r["mean_dino_modes"] - mean_v1))
out = dict(mean_v1_modes_sde_pool=mean_v1, rows=rows, tau_train=best["tau"])
json.dump(out, open(f"{R}/results/e7/pool/tau_calib.json", "w"), indent=1)
md = [f"# E7 tau_train calibration: mean protocol-v1 modes among correct SDE-pool images per prompt = {mean_v1:.2f}", "",
      "| tau | mean DINOv2 modes | SDE LOO covered | SDE vs ODE covered | ODE LOO covered |", "|---|---|---|---|---|"]
md += [f"| {r['tau']:.2f} | {r['mean_dino_modes']:.2f} | {r['sde_loo']:.3f} | {r['sde_vs_ode']:.3f} | {r['ode_loo']:.3f} |" for r in rows]
md += ["", f"**tau_train = {best['tau']:.2f}** (closest mean DINOv2 mode count to the v1 count)"]
open(f"{R}/results/e7/pool/tau_calib.md", "w").write("\n".join(md) + "\n")
print("\n".join(md))
