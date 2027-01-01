"""C6 (review 2026-11-13): reconcile intro DreamSim 0.33/0.22/0.12 (results/metrics/diversity, correct images in k=8 grids, n=32, P=200)
with Sec 4.3 0.23 vs 0.35 (results/debt/kl_modedef.json: pairwise over ALL 16 images, correct or not, P=150).
Recomputes both readings on kl_modedef's exact inputs (GenEval150, detector, j<16). CPU, mosaic env.
python code/scripts/review_checks/c6_dreamsim_pairwise.py -> results/review_checks/c6_dreamsim.json"""
import json
import os
import sys

import numpy as np

_ROOT = os.environ.get("MOSAIC_ROOT", os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..")))
sys.path.insert(0, os.path.join(_ROOT, "code"))
from mosaic.backbones import audit as A  # noqa: E402
from mosaic.io import load_prompts  # noqa: E402
from mosaic.paths import RESULTS  # noqa: E402

out = {}
js = range(16)
for pair in ("sd35-geneval-kl", "sd35-geneval-nokl"):
    spec = A.PAIRS[pair]
    mem = {r: A.load_member("sd35m", *spec[r], "geneval") for r in ("S", "C")}
    keep = {p["id"] for p in load_prompts(spec["ids"])}

    def ds(m):
        z = np.load(os.path.join(RESULTS, "metrics", "emb", "sd35m", m, "geneval200", "emb_dreamsim.npz"))
        return {(str(i), int(j)): e for i, j, e in zip(z["ids"], z["js"], z["emb"].astype(np.float32))}
    DSm = {"S": ds(spec["S"][0]), "C": ds("base")}
    ids = sorted(i for i in keep if all((i, j) in mem[r]["sc"] and (i, j) in DSm[r] for r in ("S", "C") for j in js))
    res = dict(P=len(ids))
    for r in ("S", "C"):
        allp, corp = [], []
        for i in ids:
            E = np.stack([DSm[r][(i, j)] for j in js])
            c = np.array([bool(mem[r]["sc"][(i, j)]["correct"]) for j in js])
            D = 1 - E @ E.T
            allp.append(D[np.triu_indices(16, 1)].mean())
            Ec = E[c]
            if len(Ec) >= 2:
                corp.append((1 - Ec @ Ec.T)[np.triu_indices(len(Ec), 1)].mean())
        res[r] = dict(all_images=float(np.mean(allp)), correct_only=float(np.mean(corp)), n_prompts_ge2_correct=len(corp))
    out[pair] = res
    print(pair, res, flush=True)
json.dump(out, open(os.path.join(_ROOT, "results", "review_checks", "c6_dreamsim.json"), "w"), indent=1)
