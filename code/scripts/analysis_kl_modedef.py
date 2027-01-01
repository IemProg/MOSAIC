"""PLAN_v4 A7: does the main mode definition (layout x colour) under-count the KL model's collapse? Coverage of tuned vs base under DreamSim
clusters (tau 0.37, M calibration), detector correctness, GenEval150, n=16, paired bootstrap B=1000 (audit machinery). CPU, mosaic env.
python scripts/analysis_kl_modedef.py -> results/debt/kl_modedef.json"""
import sys, os, json, numpy as np
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from mosaic.backbones import audit as A
from mosaic.paths import RESULTS
out = {}
for pair in ("sd35-geneval-kl", "sd35-geneval-nokl"):
    spec = A.PAIRS[pair]
    mem = {r: A.load_member("sd35m", *spec[r], "geneval") for r in ("S", "C")}
    from mosaic.io import load_prompts
    keep = {p["id"] for p in load_prompts(spec["ids"])}
    js = range(16)
    def ds(m):
        z = np.load(os.path.join(RESULTS, "metrics", "emb", "sd35m", m, "geneval200", "emb_dreamsim.npz"))
        return {(str(i), int(j)): e for i, j, e in zip(z["ids"], z["js"], z["emb"].astype(np.float32))}
    DSm = {"S": ds(spec["S"][0]), "C": ds("base")}
    ids = sorted(i for i in keep if all((i, j) in mem[r]["sc"] and (i, j) in DSm[r] for r in ("S", "C") for j in js))
    cor = {r: np.array([[bool(mem[r]["sc"][(i, j)]["correct"]) for j in js] for i in ids]) for r in ("S", "C")}
    E = {r: np.stack([[DSm[r][(i, j)] for j in js] for i in ids]) for r in ("S", "C")}
    keys = {r: [["c" if c else None for c in row] for row in cor[r]] for r in ("S", "C")}
    pm = A.mode_prompts(ids, cor, keys, E, 0.37)
    K = [4, 8, 16]
    tab = A.summarize_tables(A.tables_for(pm, K), K, 1000, 2, 0)
    pw = {r: float(np.mean([1 - (e @ e.T)[np.triu_indices(16, 1)].mean() for e in E[r]])) for r in ("S", "C")}
    out[pair] = dict(P=len(ids), dreamsim={k: dict(diff=tab[k]["diff"], ci=tab[k]["diff_ci"], S=tab[k]["S"], C=tab[k]["C"]) for k in K}, pairwise_dreamsim=pw)
    print(pair, len(ids), {k: (round(tab[k]["S"], 2), round(tab[k]["C"], 2), round(tab[k]["diff"], 2), [round(x, 2) for x in tab[k]["diff_ci"]]) for k in K}, pw)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import analysis_provenance as prov
prov.stamp(out, __file__)
json.dump(out, open(os.path.join(RESULTS, "debt", "kl_modedef.json"), "w"), indent=1)
