"""Per-row mean pairwise DreamSim (v0.2.1, CPU) of the teaser's displayed 1024 px tiles (user decision 2026-10-31). Workstream A.
Rows: tuned model = rule-v3 candidate (teaser_rule_v3.json, --cand) tuned grid; MOSAIC = the no-SEL grid (teaser_nosel_grid.json); 1024 paths from
MOSAIC/figures/q1024_tiles.json. python scripts/analysis_teaser_dreamsim.py [--cand 6] -> MOSAIC/figures/teaser_dreamsim.json"""
import argparse, glob, json, os, sys
import numpy as np
ap = argparse.ArgumentParser(); ap.add_argument("--cand", type=int, default=6); ap.add_argument("--px", type=int, default=1024, choices=[512, 1024]); a_ = ap.parse_args()
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, "..")); sys.path.insert(0, HERE)
import analysis_provenance as prov  # noqa: E402
from mosaic.io import read_jsonl_glob  # noqa: E402
from mosaic.paths import run_dir  # noqa: E402
from mosaic.tags import member_tag  # noqa: E402
from mosaic.metrics.embed_extra import DreamSim  # noqa: E402
from PIL import Image  # noqa: E402
FIG = os.path.join(HERE, "..", "..", "MOSAIC", "figures")
V3 = json.load(open(os.path.join(FIG, "teaser_rule_v3.json"))); c3 = next(c for c in V3["candidates"] if c["rank"] == a_.cand)
NG = json.load(open(os.path.join(FIG, "teaser_nosel_grid.json"))); assert NG["id"] == c3["id"]
QT = {t["path"]: t for t in json.load(open(os.path.join(FIG, "q1024_tiles.json")))["tiles"]} if a_.px == 1024 else {}
def p512(m, j):
    for r in read_jsonl_glob(os.path.join(run_dir("sd35m", member_tag(m), "geneval200"), "index", "*.jsonl")):
        if r["id"] == c3["id"] and r["j"] == j:
            return r["path"]
rows = ({"tuned": [QT[t["path"]]["path1024"] for t in c3["lora_grid"]], "mosaic": [QT[p512(t["member"], t["j"])]["path1024"] for t in NG["tiles"]]} if a_.px == 1024 else
        {"tuned": [t["path"] for t in c3["lora_grid"]], "mosaic": [p512(t["member"], t["j"]) for t in NG["tiles"]]})   # 512 px: the samples used for the metrics
DS = DreamSim(device="cpu"); out = dict(id=c3["id"], rows={})
for nm, ps in rows.items():
    e = DS([Image.open(p).convert("RGB") for p in ps])
    out["rows"][nm] = dict(paths=ps, **{f"dreamsim{a_.px}": float(1 - (e @ e.T)[np.triu_indices(len(ps), 1)].mean())})
prov.stamp(out, __file__); json.dump(out, open(os.path.join(FIG, "teaser_dreamsim.json" if a_.px == 1024 else "teaser_dreamsim512.json"), "w"), indent=1)
print({k: round(v[f"dreamsim{a_.px}"], 3) for k, v in out["rows"].items()})
