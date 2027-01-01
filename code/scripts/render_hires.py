"""WARNING: the same seed gives a DIFFERENT image at 1024 px (the latent shape changes), so these renders are
NOT the verified 512 px tiles and their verifier verdicts do not carry over. Prefer the 512 px tiles (enough
for print: a 0.7 in tile at 300 dpi needs 210 px) or re-mine at 1024 px with sample.py --res 1024 + scoring
(as done for the locked teaser prompt: data/prompts/teaser_pick.jsonl, results/pilot/teaser/grid_1024.json).

Re-render the selected teaser / gallery candidates at 1024 px with the same seed numbers.

python scripts/render_hires.py [--top 5] [--res 1024] [--gallery]
Reads results/pilot/teaser/candidates.json (select_teaser.py output; and gallery.json with --gallery), renders
base + LoRA for each candidate's seeds into $MOSAIC_DATA/images/<family>/<member>/<bench>__res<res>/<id>/<j>.jpg
and writes results/teaser_mining/hires.json: [{id, bench, family, lora, seeds, base: [paths], lora_paths: [paths]}].
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from mosaic.io import load_prompts  # noqa: E402
from mosaic.members import Family  # noqa: E402
from mosaic.paths import ROOT, image_dir  # noqa: E402
from mosaic.seeding import image_seed  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--top", type=int, default=5)
ap.add_argument("--res", type=int, default=1024)
ap.add_argument("--gallery", action="store_true")
args = ap.parse_args()
T = os.path.join(ROOT, "results", "pilot", "teaser")
cands = json.load(open(os.path.join(T, "candidates.json")))["candidates"][: args.top]
if args.gallery and os.path.exists(os.path.join(T, "gallery.json")):
    seen = {(c["bench"], c["id"], tuple(c["seeds"])) for c in cands}
    cands += [c for c in json.load(open(os.path.join(T, "gallery.json")))["rows"]
              if (c["bench"], c["id"], tuple(c["seeds"])) not in seen and c.get("origin") != "smoke"]
fams = {}
out = []
for c in cands:
    fam = c.get("family", "sd35m")
    if fam not in fams:
        loras = sorted({x["lora"] for x in cands if x.get("family", "sd35m") == fam})
        fams[fam] = Family(fam, loras=loras)
    F = fams[fam]
    p = {q["id"]: q for q in load_prompts(c["bench"])}[c["id"]]
    seeds = [image_seed(c["id"], j) for j in c["seeds"]]
    rec = dict(id=c["id"], bench=c["bench"], family=fam, lora=c["lora"], seeds=c["seeds"], prompt=p["prompt"])
    for member, key in (("base", "base"), (c["lora"], "lora_paths")):
        d = os.path.join(image_dir(fam, member, c["bench"], f"res{args.res}"), c["id"])
        os.makedirs(d, exist_ok=True)
        paths = [os.path.join(d, f"{j:03d}.jpg") for j in c["seeds"]]
        if not all(os.path.exists(x) for x in paths):
            imgs = F.generate(p["prompt"], seeds, member, res=args.res)
            for im, path in zip(imgs, paths):
                im.save(path, quality=95)
        rec[key] = paths
    out.append(rec)
    print(f"[hires] {c['bench']}/{c['id']} seeds {c['seeds']} done", flush=True)
os.makedirs(os.path.join(ROOT, "results", "teaser_mining"), exist_ok=True)
json.dump(out, open(os.path.join(ROOT, "results", "teaser_mining", "hires.json"), "w"), indent=1)
print(f"[hires] wrote {len(out)} candidates")
