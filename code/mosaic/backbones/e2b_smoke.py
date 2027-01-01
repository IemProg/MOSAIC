"""E2b corridor smoke test (WS-B, lead request 2026-10-26): checks on the exact sampler that
  (1) LoRA scale alpha=1 reproduces the plain LoRA member and alpha=0 reproduces the base, bit-exactly or within bf16 noise;
  (2) every corridor member of the menu produces sane images (contact sheet) and its s/img.
python -m mosaic.backbones.e2b_smoke --family flux --sharp geneval_shi --bench geneval150_e2 --out results/e2b/flux-geneval/smoke
"""
from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np

from . import registry  # noqa: F401  (registers the WS-B members)
from ..io import load_prompts
from ..members import MemberSpec
from ..seeding import image_seed


def menu(L):
    return [f"{L}|a=0.25", f"{L}|a=0.5", f"{L}|a=0.75", f"tsw:{L}|tau=0.2", f"tsw:{L}|tau=0.4", f"tsw:{L}|tau=0.2,rev=1"]


def main(argv=None):
    from PIL import Image
    ap = argparse.ArgumentParser()
    ap.add_argument("--family", required=True)
    ap.add_argument("--sharp", required=True)
    ap.add_argument("--bench", required=True)
    ap.add_argument("--n_prompts", type=int, default=3)
    ap.add_argument("--n", type=int, default=4)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    os.makedirs(a.out, exist_ok=True)
    fam = registry.FamilyV3(a.family, loras=[a.sharp])
    prompts = load_prompts(a.bench)[: a.n_prompts]
    specs = ["base", a.sharp, f"{a.sharp}|a=1.0", f"{a.sharp}|a=0.0"] + menu(a.sharp)
    imgs, secs = {s: [] for s in specs}, {s: [] for s in specs}
    for p in prompts:
        seeds = [image_seed(p["id"], j) for j in range(a.n)]
        for s in specs:
            t0 = time.time()
            ims = fam.generate(p["prompt"], seeds, MemberSpec.parse(s))
            secs[s].append((time.time() - t0) / len(ims))
            imgs[s] += [np.asarray(im, dtype=np.int16) for im in ims]

    def diff(x, y):
        d = [np.abs(u - v) for u, v in zip(imgs[x], imgs[y])]
        return dict(max_abs=int(max(e.max() for e in d)), mean_abs=float(np.mean([e.mean() for e in d])),
                    frac_identical_images=float(np.mean([e.max() == 0 for e in d])))
    rep = dict(family=a.family, sharp=a.sharp, bench=a.bench, prompts=[p["id"] for p in prompts], n=a.n,
               alpha1_vs_lora=diff(f"{a.sharp}|a=1.0", a.sharp), alpha0_vs_base=diff(f"{a.sharp}|a=0.0", "base"),
               lora_vs_base=diff(a.sharp, "base"), sec_per_img={s: float(np.mean(v[1:] or v)) for s, v in secs.items()},
               load_seconds=fam.load_seconds)
    # pass criterion: alpha=1 / alpha=0 differences far below the LoRA-vs-base difference (bf16 noise at most)
    rep["pass"] = bool(rep["alpha1_vs_lora"]["mean_abs"] < 0.05 * rep["lora_vs_base"]["mean_abs"]
                       and rep["alpha0_vs_base"]["mean_abs"] < 0.05 * rep["lora_vs_base"]["mean_abs"])
    json.dump(rep, open(os.path.join(a.out, "e2b_smoke.json"), "w"), indent=1)
    s = 160
    sheet = Image.new("RGB", (s * len(imgs[specs[0]]) + 170, s * len(specs)), "white")
    from PIL import ImageDraw
    dr = ImageDraw.Draw(sheet)
    for i, sp in enumerate(specs):
        dr.text((4, i * s + s // 2), sp[:26], fill="black")
        for c, arr in enumerate(imgs[sp]):
            sheet.paste(Image.fromarray(arr.astype(np.uint8)).resize((s, s)), (170 + c * s, i * s))
    sheet.save(os.path.join(a.out, "e2b_smoke.jpg"), quality=85)
    print(json.dumps(rep, indent=1))


if __name__ == "__main__":
    main()
