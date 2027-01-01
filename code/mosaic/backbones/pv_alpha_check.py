"""Smoke check for the uniform-menu rewrite members (reduced LoRA strength / SDXL weight interpolation), 2026-11-16.

For one setting M (e.g. 'geneval_kl|a=0.75', 'dpo_wi0.5|cfg=5.0') and the original prompt repeated, checks that the list path used by
mosaic.backbones.pv_sample reproduces (1) Family.generate in the same process and (2) the existing pool image of M on disk (sampled by
the menu pipeline, JPEG q92), and that both differ much more from the full-strength reference R (so the strength is really applied).
ok = max(list vs generate, list vs pool) < 0.1 x min(list vs reference).

python -m mosaic.backbones.pv_alpha_check --family sd35m --member 'geneval_kl|a=0.75' --ref geneval_kl --bench geneval200 --pid geneval_0005
"""
import argparse
import json
import os
import re

import numpy as np
from PIL import Image

from . import registry
from .pv_sample import generate_flux_list, generate_sdxl_list
from ..highacc.preview import generate_sd3
from ..io import load_prompts, read_jsonl_glob
from ..members import MemberSpec
from ..paths import run_dir
from ..seeding import image_seed
from ..tags import member_tag


def _d(x, y):
    return float(np.abs(np.asarray(x, np.int16) - np.asarray(y, np.int16)).mean())


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--family", required=True, choices=["sd35m", "flux", "sdxl"])
    ap.add_argument("--member", required=True); ap.add_argument("--ref", required=True)
    ap.add_argument("--bench", required=True); ap.add_argument("--pid", required=True)
    ap.add_argument("--js", default="0,1")
    a = ap.parse_args(argv)
    spec, ref = MemberSpec.parse(a.member), MemberSpec.parse(a.ref)
    F = a.family
    if F == "sdxl":
        wim = re.match(r"^(.+)_wi([0-9.]+)$", spec.sharp or "")
        fam = registry.FamilyV3(F, full=f"{wim.group(1)}+wi{wim.group(2)}" if wim else spec.sharp)
    else:
        fam = registry.FamilyV3(F, loras=[spec.sharp] if spec.sharp else [])
    d = fam.cfg["defaults"]
    res, steps = d["res"], d["steps"]
    prompt = {p["id"]: p for p in load_prompts(a.bench)}[a.pid]["prompt"]
    js = [int(x) for x in a.js.split(",")]
    seeds = [image_seed(a.pid, j) for j in js]
    gen = {"sd35m": generate_sd3, "flux": generate_flux_list, "sdxl": generate_sdxl_list}[F]
    lst = gen(fam, [prompt] * len(seeds), seeds, spec, res, steps)
    fg = fam.generate(prompt, seeds, spec)
    rf = fam.generate(prompt, seeds, ref)
    idx = {(r["id"], r["j"]): r for r in read_jsonl_glob(os.path.join(run_dir(F, member_tag(a.member), a.bench), "index", "*.jsonl"))}
    pool = [Image.open(idx[(a.pid, j)]["path"]).convert("RGB") if (a.pid, j) in idx else None for j in js]
    lg = [_d(x, y) for x, y in zip(lst, fg)]
    lp = [_d(x, y) for x, y in zip(lst, pool) if y is not None]
    lr = [_d(x, y) for x, y in zip(lst, rf)]
    ok = bool(max(lg + lp) < 0.1 * min(lr)) and len(lp) == len(js)
    print(json.dumps(dict(check="list path == Family.generate == pool, != full-strength reference", family=F, member=a.member, ref=a.ref,
                          pid=a.pid, js=js, list_vs_generate=lg, list_vs_pool=lp, list_vs_ref=lr, ok=ok)), flush=True)


if __name__ == "__main__":
    main()
