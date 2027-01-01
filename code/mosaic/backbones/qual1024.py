"""Re-render the displayed qualitative tiles at higher resolution (WS-B, user request 2026-10-29). mosaic env, 1 GPU.

Source of truth: MOSAIC/figures/qual1024_manifest.json (WS-A): figure, member, prompt id, 512 px path (seed j = file name).
Each tile is re-generated with the SAME member settings and seed index j (seed = mosaic.seeding.image_seed(id, j)) at
--res (1024 default), 40 steps, CFG 4.5 (SD3.5-M defaults). Note: the initial noise is drawn at the new latent size, so a
1024 px image is a new sample of the same member, not an upscale of the 512 px image; checkmarks / modes / clusters must
come from re-scoring the new images (post_v3.sh ... geneval <tag>).
  prompt-variant tiles (pv1-*): same variant text (index row 'prompt_used' of the 512 px image), WS-H generate_sd3;
  preview-selection tiles (sel:<spec>|m=..): the concrete pool image chosen at 512 px, i.e. member <spec>, same j
  (the selection itself is NOT re-run at 1024 px).
Outputs: images/sd35m/<member_tag>/geneval200__<tag>/<id>/<j>.jpg, results/sd35m/<member_tag>/geneval200__<tag>/index/render.jsonl.

python -m mosaic.backbones.qual1024 --res 1024 --tag q1024 [--limit 4]
python -m mosaic.backbones.qual1024 --map --tag q1024     (CPU: results/qual1024/map.json after scoring)
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import re
from collections import OrderedDict

from ..io import append_jsonl, read_jsonl, read_jsonl_glob
from ..members import MemberSpec
from ..paths import IMAGES, RESULTS, ROOT, image_dir, run_dir
from ..seeding import image_seed

MANIFEST = os.path.join(ROOT, "MOSAIC", "figures", "qual1024_manifest.json")
MANIFESTS = [MANIFEST, os.path.join(ROOT, "results", "qual1024", "teaser_candidates_manifest.json"),
             os.path.join(ROOT, "results", "qual1024", "teaser_nosel_manifest.json"),
             os.path.join(ROOT, "results", "qual1024", "fig5_1x_manifest.json"),
             os.path.join(ROOT, "results", "qual1024", "qual_quantile_manifest.json"),
             os.path.join(ROOT, "results", "qual1024", "teaser_m56_manifest.json")]   # from MOSAIC/figures/teaser_nosel_grid_m56.json   # user request 2026-10-29
OUT = os.path.join(RESULTS, "qual1024")
BENCH = "geneval200"


def tiles():
    """-> list of dict(figure, member (displayed), gen (spec actually sampled), tag (dir tag), id, j, path512, prompt_used)."""
    E = []
    for mf in MANIFESTS:
        if os.path.exists(mf):
            E += [dict(e, manifest=os.path.basename(mf)) for e in json.load(open(mf))["tiles"]]
    src_rows = {}
    out = []
    for e in E:
        j = e.get("j")
        jf = int(re.search(r"(\d+)\.jpg$", e["path"]).group(1))
        if j is not None and int(j) != jf and not e["member"].startswith("sel:"):
            raise SystemExit(f"manifest j {j} != file index {jf} for {e}")
        j = jf
        m = e["member"]
        if m.startswith("sel:"):
            gen = m[4:].rsplit("|m=", 1)[0]
            tagm = MemberSpec.parse(gen).tag
        else:
            gen, tagm = m, MemberSpec.parse(m).tag
        pu = None
        if m.startswith("pv"):
            d = os.path.dirname(os.path.dirname(e["path"]))     # .../<tag>/geneval200[__x]
            if IMAGES in d:
                rd = d.replace(IMAGES, RESULTS, 1)
            elif f"{os.sep}images{os.sep}" in d:
                rd = os.path.join(RESULTS, d.split(f"{os.sep}images{os.sep}", 1)[1])
            else:
                rd = d
            if rd not in src_rows:
                src_rows[rd] = {r["path"]: r for r in read_jsonl_glob(os.path.join(rd, "index", "*.jsonl"))}
            pu = src_rows[rd][e["path"]]["prompt_used"]
        out.append(dict(manifest=e["manifest"], rank=e.get("rank"), figure=e["figure"], member=m, gen=gen, tag=tagm, id=e["id"], j=j, path512=e["path"], prompt_used=pu))
    return out


def render(res, tag, limit):
    import torch  # noqa: F401
    from ..highacc.preview import generate_sd3
    from . import registry
    from ..io import load_prompts
    meta = {p["id"]: p for p in load_prompts(BENCH)}
    T = tiles()
    uniq = OrderedDict()
    for t in T:
        uniq.setdefault((t["gen"], t["tag"], t["id"], t["j"], t["prompt_used"]), t)
    work = list(uniq.values())
    if limit:   # smoke: the first tile of every distinct generating member
        first = OrderedDict()
        for t in work:
            first.setdefault(t["gen"], t)
        work = list(first.values())[:limit]
    loras = sorted({MemberSpec.parse(re.sub(r"^pv[0-9A-Za-z]+-", "", t["gen"])).sharp for t in work} - {None})
    fam = registry.FamilyV3("sd35m", loras=loras)
    steps = fam.cfg["defaults"]["steps"]
    groups = OrderedDict()
    for t in work:
        groups.setdefault((t["gen"], t["tag"], t["id"]), []).append(t)
    for (gen, tg, pid), ts in groups.items():
        rd = run_dir("sd35m", tg, BENCH, tag)
        have = {(r["id"], r["j"]) for r in read_jsonl_glob(os.path.join(rd, "index", "*.jsonl")) if os.path.exists(r["path"])}
        ts = [t for t in ts if (pid, t["j"]) not in have]
        if not ts:
            continue
        real = re.sub(r"^pv[0-9A-Za-z]+-", "", gen)
        spec = MemberSpec.parse(real)
        idir = os.path.join(image_dir("sd35m", tg, BENCH, tag), pid)
        os.makedirs(idir, exist_ok=True)
        for b0 in range(0, len(ts), 4):
            tb = ts[b0:b0 + 4]
            seeds = [image_seed(pid, t["j"]) for t in tb]
            if gen.startswith("pv"):
                ims = generate_sd3(fam, [t["prompt_used"] for t in tb], seeds, spec, res, steps)
            else:
                ims = fam.generate(meta[pid]["prompt"], seeds, spec, res=res, steps=steps)
            rows = []
            for t, s, im in zip(tb, seeds, ims):
                p = os.path.join(idir, f"{t['j']:03d}.jpg")
                im.save(p, quality=95)
                rows.append(dict(id=pid, j=t["j"], seed=s, path=p, member=gen, family="sd35m", bench=BENCH, res=res, steps=steps,
                                 prompt_used=t["prompt_used"], source_512=t["path512"]))
            append_jsonl(os.path.join(rd, "index", "render.jsonl"), rows)
        print(f"[qual1024] {gen} {pid}: {len(ts)} images", flush=True)
    print("[qual1024] DONE", flush=True)


def build_map(tag):
    from ..embed import load_emb
    T = tiles()
    out, missing = [], 0
    for t in T:
        rd = run_dir("sd35m", t["tag"], BENCH, tag)
        idx = {(r["id"], r["j"]): r for r in read_jsonl_glob(os.path.join(rd, "index", "*.jsonl"))}
        sc = {(r["id"], r["j"]): r for r in read_jsonl(os.path.join(rd, "scores_geneval.jsonl"))} if os.path.exists(os.path.join(rd, "scores_geneval.jsonl")) else {}
        emb = load_emb("sd35m", t["gen"] if not t["gen"].startswith("pv") else t["gen"], BENCH, "dinov2", tag) or {}
        k = (t["id"], t["j"])
        r = idx.get(k)
        s = sc.get(k)
        ok = r is not None and s is not None and k in emb
        missing += not ok
        out.append(dict(t, path_hi=r["path"] if r else None, res=r["res"] if r else None, run_dir=rd,
                        geneval={x: s[x] for x in ("correct", "strict_correct", "sig", "dets")} if s else None,
                        dinov2_in=os.path.join(rd, "emb_dinov2.npz") if k in emb else None))
    os.makedirs(OUT, exist_ok=True)
    json.dump(dict(manifests=MANIFESTS, tag=tag, n=len(out), missing=missing, tiles=out), open(os.path.join(OUT, "map.json"), "w"), indent=1)
    print(f"[qual1024] map.json: {len(out)} tiles, {missing} incomplete")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--res", type=int, default=1024); ap.add_argument("--tag", default="q1024")
    ap.add_argument("--limit", type=int, default=0); ap.add_argument("--map", action="store_true")
    ap.add_argument("--list", action="store_true")
    a = ap.parse_args(argv)
    if a.list:
        T = tiles()
        u = {(t["gen"], t["tag"], t["id"], t["j"], t["prompt_used"]) for t in T}
        print(len(T), "tiles,", len(u), "unique renders;", sorted({(t["gen"], t["tag"]) for t in T}))
        return
    if a.map:
        build_map(a.tag)
    else:
        render(a.res, a.tag, a.limit)


if __name__ == "__main__":
    main()
