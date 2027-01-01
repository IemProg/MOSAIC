"""Menu smoke test (WS-B, E2b extension 2026-10-27): one line per member + optional reproduction checks.

For every member: 1-3 prompts x n seeds on the exact sampler, s/img, image pixel std (blank/NaN guard), mean abs difference
to the plain tuned member and to base (a knob must change images but stay in range), contact sheet.
--checks 'X==Y;...' asserts members X and Y produce identical images up to bf16/fp16 noise (mean abs < 5% of |L - base|).
python -m mosaic.backbones.menu_smoke --family sdxl --base 'base|cfg=5.0' --L 'dpo|cfg=5.0' --full 'dpo+wi0,0.25,0.5,0.75,1' \
    --members 'dpo_wi0.25|cfg=5.0;...' --checks 'dpo_wi0|cfg=5.0==base|cfg=5.0;dpo_wi1|cfg=5.0==dpo|cfg=5.0' --bench diversity_v3_100 --out DIR
"""
from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np

from . import registry
from ..io import load_prompts
from ..members import MemberSpec
from ..seeding import image_seed


def main(argv=None):
    from PIL import Image, ImageDraw
    ap = argparse.ArgumentParser()
    ap.add_argument("--family", required=True); ap.add_argument("--base", default="base"); ap.add_argument("--L", required=True)
    ap.add_argument("--members", required=True, help="';'-separated"); ap.add_argument("--checks", default="")
    ap.add_argument("--full", default=None); ap.add_argument("--loras", default="")
    ap.add_argument("--bench", required=True); ap.add_argument("--n_prompts", type=int, default=2); ap.add_argument("--n", type=int, default=4)
    ap.add_argument("--res", type=int, default=None); ap.add_argument("--steps", type=int, default=None)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    os.makedirs(a.out, exist_ok=True)
    fam = registry.FamilyV3(a.family, loras=[x for x in a.loras.split(",") if x], full=a.full)
    prompts = load_prompts(a.bench)[: a.n_prompts]
    pairs = [tuple(c.split("==")) for c in a.checks.split(";") if c]
    specs = list(dict.fromkeys([a.base, a.L] + [m for m in a.members.split(";") if m] + [x for p in pairs for x in p]))
    imgs, secs = {s: [] for s in specs}, {s: [] for s in specs}
    for p in prompts:
        seeds = [image_seed(p["id"], j) for j in range(a.n)]
        for s in specs:
            t0 = time.time()
            ims = fam.generate(p["prompt"], seeds, MemberSpec.parse(s), res=a.res, steps=a.steps)
            secs[s].append((time.time() - t0) / len(ims))
            imgs[s] += [np.asarray(im, dtype=np.int16) for im in ims]

    def mad(x, y):
        return float(np.mean([np.abs(u - v).mean() for u, v in zip(imgs[x], imgs[y])]))
    ref = mad(a.L, a.base)
    rows = []
    for s in specs:
        std = float(np.mean([im.std() for im in imgs[s]]))
        rows.append(dict(member=s, sec_per_img=float(np.mean(secs[s][1:] or secs[s])), pixel_std=std,
                         mad_vs_L=mad(s, a.L), mad_vs_base=mad(s, a.base), sane=bool(std > 10)))
    chk = [dict(x=x, y=y, mad=mad(x, y), ok=bool(mad(x, y) < 0.05 * ref)) for x, y in pairs]
    rep = dict(family=a.family, L=a.L, base=a.base, full=a.full, bench=a.bench, prompts=[p["id"] for p in prompts], n=a.n,
               res=a.res, steps=a.steps, mad_L_vs_base=ref, members=rows, checks=chk,
               passed=bool(all(r["sane"] for r in rows) and all(c["ok"] for c in chk)))
    json.dump(rep, open(os.path.join(a.out, "menu_smoke.json"), "w"), indent=1)
    for r in rows:
        print(f"[menu_smoke] {r['member']:45s} {r['sec_per_img']:6.2f} s/img  std {r['pixel_std']:5.1f}  |vs L| {r['mad_vs_L']:5.1f}  |vs base| {r['mad_vs_base']:5.1f}  {'OK' if r['sane'] else 'BAD'}")
    for c in chk:
        print(f"[menu_smoke] check {c['x']} == {c['y']}: mad {c['mad']:.3f} ({'OK' if c['ok'] else 'FAIL'})")
    print(f"[menu_smoke] PASSED={rep['passed']}")
    s = 128
    sheet = Image.new("RGB", (220 + s * len(imgs[specs[0]]), s * len(specs)), "white")
    dr = ImageDraw.Draw(sheet)
    for i, sp in enumerate(specs):
        dr.text((4, i * s + s // 2), sp[:34], fill="black")
        for c, arr in enumerate(imgs[sp]):
            sheet.paste(Image.fromarray(arr.astype(np.uint8)).resize((s, s)), (220 + c * s, i * s))
    sheet.save(os.path.join(a.out, "menu_smoke.jpg"), quality=85)


if __name__ == "__main__":
    main()
