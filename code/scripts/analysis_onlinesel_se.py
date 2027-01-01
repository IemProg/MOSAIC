"""Bootstrap SE for tab_online_sel (lead request 2026-11-04; CPU, mosaic env). Workstream A; WS-H's files are only read.

python scripts/analysis_onlinesel_se.py   -> results/se_sidecars/onlinecheck_se.json

Recomputes, exactly as mosaic.highacc.onlinecheck (vs_refs block), the per-prompt difference online SEL member - reference
(distinct correct images, k in 4/8/16, thresholds 0.90/0.92/0.94) from the same score files and WS-H's perprompt.npz, and bootstraps it
with the same procedure (mosaic.compose.grid_eval.boot_ci: B = 1000, seed = 0). Records the SD of the same draws (ddof = 1) as 'se'.
Check: mean / lo / hi must equal results/highacc/onlinecheck/summary.json exactly, else the cell is not written.
"""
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
from mosaic.io import load_prompts  # noqa: E402
from mosaic.metrics.verifier_analysis import load_v  # noqa: E402
from mosaic.paths import RESULTS  # noqa: E402

SUM = json.load(open(os.path.join(RESULTS, "highacc", "onlinecheck", "summary.json")))
tag = SUM["tag"]
mosaic_exp = SUM["command"].split("--mosaic_exp")[1].split()[0] if "--mosaic_exp" in SUM["command"] else "mosaic_nokl"
ids = SUM["ids"]
meta = {p["id"]: p for p in load_prompts("geneval200")}
ge = load_scores("sd35m", tag, "geneval200", "geneval")
st = load_v("sd35m", tag, "geneval200", "softtifa_qwen3vl")
MS = json.load(open(os.path.join(RESULTS, "highacc", mosaic_exp, "summary.json")))
MZ = np.load(os.path.join(RESULTS, "highacc", mosaic_exp, "perprompt.npz"))
mz = {pid: i for i, pid in enumerate(MZ["ids"])}


def boot(x, B=1000, seed=0, alpha=0.05):   # = mosaic.compose.grid_eval.boot_ci, plus the SD of the same draws
    x = np.asarray(x, float)
    rng = np.random.default_rng(seed)
    bs = x[rng.integers(0, len(x), size=(B, len(x)))].mean(1)
    return dict(mean=float(x.mean()), lo=float(np.quantile(bs, alpha / 2)), hi=float(np.quantile(bs, 1 - alpha / 2)), se=float(np.std(bs, ddof=1)))


out, bad = dict(source="results/highacc/onlinecheck/summary.json", tag=tag, mosaic_exp=mosaic_exp, vs_refs={}), []
for v, src in (("geneval", ge), ("softtifa", st)):
    for k, byk in SUM.get("vs_refs", {}).get(v, {}).items():
        k_ = int(k)
        on = np.array([[len({md.geneval_mode_key(meta[pid], dict(ge[(pid, j)], correct=True)) for j in range(k_) if src[(pid, j)]["correct"]}),
                        np.mean([bool(src[(pid, j)]["correct"]) for j in range(k_)])] for pid in ids])
        for t, refs in byk.items():
            for ref, rec in refs.items():
                R = MZ[f"{v}|{k}|{rec['ref_choice']}"][[mz[pid] for pid in ids]]
                d = boot(on[:, 0] - R[:, 0])
                same = all(d[f] == rec["d_cov"][f] for f in ("mean", "lo", "hi"))
                if not same:
                    bad.append((v, k, t, ref))
                    continue
                out["vs_refs"].setdefault(v, {}).setdefault(k, {}).setdefault(t, {})[ref] = dict(d_cov_se=d["se"])
out["mismatches"] = bad
prov.stamp(out, __file__)
od = os.path.join(RESULTS, "se_sidecars")
os.makedirs(od, exist_ok=True)
json.dump(out, open(os.path.join(od, "onlinecheck_se.json"), "w"), indent=1)
print(f"[onlinesel_se] cells written: {sum(len(r) for kk in out['vs_refs'].values() for tt in kk.values() for r in tt.values())}; mismatches {bad}")
