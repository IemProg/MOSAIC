"""Re-score the displayed qualitative tiles at 1024 px (CPU, mosaic env). Workstream A, user request 2026-10-29.

python scripts/analysis_q1024.py      -> MOSAIC/figures/q1024_tiles.json (+ a 512-vs-1024 count comparison printed and stored)

Input: WS-B's results/qual1024/map.json (512 px tile path -> 1024 px render) and the re-scored rows in
results/sd35m/<member_tag>/geneval200__q1024/{scores_geneval.jsonl, emb_dinov2.npz}. A 1024 px image is a NEW sample from the same setting and
seed index (noise drawn at the new latent size), not an upscale; preview-selection tiles are the alpha = 0.5 member at the same j (selection not
re-run). Checkmarks: GenEval detector on the 1024 px image; letters: mosaic.modes.geneval_mode_key(meta, row, size=(1024, 1024)) pooled per
prompt over the displayed rows; mode-map clusters: DINOv2 (same model / preprocessing) of the 1024 px correct images, tau 0.34, pooled over the
five settings. Aggregate numbers in the paper stay from the 512 px evaluation.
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
from mosaic.io import load_prompts, read_jsonl  # noqa: E402
from mosaic.paths import RESULTS, ROOT, run_dir  # noqa: E402
from mosaic.tags import member_tag  # noqa: E402

FIG = os.path.join(ROOT, "MOSAIC", "figures")
MAN = json.load(open(os.path.join(FIG, "qual1024_manifest.json")))["tiles"]
for _n in ("teaser_candidates_manifest.json", "teaser_nosel_manifest.json", "fig5_1x_manifest.json", "qual_quantile_manifest.json", "teaser_m56_manifest.json"):
    _cm = os.path.join(RESULTS, "qual1024", _n)   # later manifests (teaser candidates, no-SEL teaser grid, Fig. 5 1x, quantile figure)
    if os.path.exists(_cm):
        MAN = MAN + json.load(open(_cm))["tiles"]
mp_path = os.path.join(RESULTS, "qual1024", "map.json")
if not os.path.exists(mp_path):
    raise SystemExit("results/qual1024/map.json not there yet (WS-B)")
MP = json.load(open(mp_path))
if isinstance(MP, list):   # accept a list of records or a dict keyed by the 512 px path
    MP = {r.get("src") or r.get("path512") or r.get("path_512"): r for r in MP}
elif "tiles" in MP:
    MP = {r.get("src") or r.get("path512") or r.get("path_512"): r for r in MP["tiles"]}
meta = {p["id"]: p for p in load_prompts("geneval200")}


def render_member(m):
    """the member that was actually re-rendered (selection tiles -> alpha = 0.5 member, same j)."""
    return m.split("sel:")[1].rsplit("|m=", 1)[0] if m.startswith("sel:") else m


rows_cache, emb_cache = {}, {}


def rows_of(m):
    if m not in rows_cache:
        d = run_dir("sd35m", member_tag(m), "geneval200", "q1024")
        p = os.path.join(d, "scores_geneval.jsonl")
        rows_cache[m] = {(r["id"], r["j"]): r for r in read_jsonl(p)} if os.path.exists(p) else {}
        e = os.path.join(d, "emb_dinov2.npz")
        if os.path.exists(e):
            z = np.load(e)
            emb_cache[m] = {(str(i), int(j)): v.astype(np.float64) for i, j, v in zip(z["ids"], z["js"], z["emb"])}
        else:
            emb_cache[m] = {}
    return rows_cache[m]


def j_of(t, rec):
    for k in ("j", "seed_index"):
        if rec.get(k) is not None:
            return int(rec[k])
    if t.get("j") is not None:
        return int(t["j"])
    return int(os.path.splitext(os.path.basename(t["path"]))[0])


out, missing = [], []
for t in MAN:
    rec = MP.get(t["path"])
    if rec is None:
        missing.append(t["path"]); continue
    m = render_member(t["member"])
    j = j_of(t, rec)
    r = rows_of(m).get((t["id"], j))
    if r is None:
        missing.append(t["path"]); continue
    c = bool(r["correct"])
    out.append(dict(t, path1024=rec.get("path_hi") or rec.get("path1024") or rec.get("path_1024") or rec.get("out") or rec.get("path"), j1024=j, correct1024=c,
                    key1024=md.geneval_mode_key(meta[t["id"]], dict(r, correct=c), size=(1024, 1024)),
                    has_emb=(t["id"], j) in emb_cache.get(m, {})))
print(f"[q1024] {len(out)} tiles re-scored, {len(missing)} missing")
# per-figure counts, 512 vs 1024
cmp_ = {}
for fig in sorted(set(t["figure"] for t in out)):
    if fig.startswith("modemap"):
        continue
    for pid in sorted(set(t["id"] for t in out if t["figure"] == fig)):
        ts = [t for t in out if t["figure"] == fig and t["id"] == pid]
        cmp_[f"{fig}|{pid}"] = dict(correct1024=sum(t["correct1024"] for t in ts), distinct1024=len({t["key1024"] for t in ts if t["key1024"]}), n=len(ts))
# mode-map clusters from the 1024 px DINOv2 features (pooled over the five settings, tau 0.34)
mm = [t for t in out if t["figure"].startswith("modemap") and t["has_emb"] and t["correct1024"]]
if mm:
    X = np.stack([emb_cache[render_member(t["member"])][(t["id"], t["j1024"])] for t in mm])
    X /= np.linalg.norm(X, axis=1, keepdims=True)
    cl = md.cluster_labels(X, 0.34)
    for t, c in zip(mm, cl):
        t["cluster1024"] = int(c)
    cmp_["modemap"] = {m: dict(correct1024=sum(1 for t in mm if t["member"] == m), clusters1024=len({t["cluster1024"] for t in mm if t["member"] == m}))
                       for m in sorted(set(t["member"] for t in mm))}
# per-row counts + DreamSim of the CURRENTLY displayed rows (qual_v2.json = Fig. 5 random, qual_quantile.json = Fig. 5 quantile), 1024 px images
# (DreamSim v0.2.1 ensemble as the 512 px figures; CPU); rows rebuilt from the figure data, not from manifest groups (which may be stale)
by_path = {}
for t in out:
    by_path.setdefault(t["path"], t)
rows_disp = []
for fname, pre in (("qual_v2.json", "fig5"), ("qual_quantile.json", "qualq")):
    fp = os.path.join(FIG, fname)
    if os.path.exists(fp):
        for P_ in json.load(open(fp))["prompts"]:
            for rk, r in P_["rows"].items():
                rows_disp.append((f"{pre}_{rk}|{P_['id']}", P_["id"], [t["path"] for t in r["tiles"]]))
if rows_disp:
    from PIL import Image
    from mosaic.metrics.embed_extra import DreamSim
    DS = DreamSim(device="cpu")
    for kk, pid, paths in rows_disp:
        ts = [by_path.get(p_) for p_ in paths]
        if any(t is None for t in ts):
            continue
        e = DS([Image.open(t["path1024"]).convert("RGB") for t in ts])
        cmp_[kk] = dict(correct1024=sum(t["correct1024"] for t in ts), distinct1024=len({t["key1024"] for t in ts if t["key1024"]}), n=len(ts),
                        dreamsim1024=float(1 - (e @ e.T)[np.triu_indices(len(ts), 1)].mean()))
res = dict(tiles=out, missing=[m_ for m_ in missing], missing_figures=sorted({t["figure"] for t in MAN if t["path"] in set(missing)}), counts=cmp_,
           caption_note="images shown are new 1024 px samples from the same settings and seed indices, re-scored; aggregate metrics are computed "
                        "at 512 px (the Flow-GRPO setting)")
prov.stamp(res, __file__)
json.dump(res, open(os.path.join(FIG, "q1024_tiles.json"), "w"), indent=1)
print(json.dumps(cmp_, indent=1))
