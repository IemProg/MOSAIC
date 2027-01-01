"""Path diagnostics for the u1116 FLUX / SDXL rewrite members (2026-11-16; same tests as pv_path_diag.py for SD3.5-M).
python -m mosaic.backbones.pv_path_diag2 --family flux|sdxl   -> JSON lines, mean |diff| on 0-255

1. floor: list path twice and Family.generate twice (same seeds, same batch)
2. strength matching: list path at strength a (prompt repeated, 8 seeds) vs Family.generate at every strength of the grid
   (FLUX: LoRA a in 0.25/0.5/0.75/1; SDXL: weight interpolation dpo_wi0.25/0.5/0.75 and dpo)
3. existing rewrite member of the family (FLUX pv1-geneval_shi, SDXL pv2-dpo|cfg=5.0): regenerated with pv_sample's code vs its pool
4. a menu member at reduced strength: Family.generate at the pool's batch vs its pool (hardware floor)
"""
import argparse
import json
import os

import numpy as np

from . import registry
from .pv_sample import generate_flux_list, generate_sdxl_list
from ..io import load_prompts, read_jsonl_glob
from ..members import MemberSpec
from ..paths import run_dir
from ..seeding import image_seed
from ..tags import member_tag
from PIL import Image


def d(x, y):
    return [round(float(np.abs(np.asarray(a, np.int16) - np.asarray(b, np.int16)).mean()), 2) for a, b in zip(x, y)]


def out(**kw):
    print(json.dumps(kw), flush=True)


def pool(F, member, bench, pid, js):
    idx = {(r["id"], r["j"]): r for r in read_jsonl_glob(os.path.join(run_dir(F, member_tag(member), bench), "index", "*.jsonl"))}
    return [Image.open(idx[(pid, j)]["path"]).convert("RGB") for j in js], [idx[(pid, j)].get("prompt_used") for j in js], idx[(pid, js[0])]


ap = argparse.ArgumentParser(); ap.add_argument("--family", required=True, choices=["flux", "sdxl"])
F = ap.parse_args().family
if F == "flux":
    fam = registry.FamilyV3("flux", loras=["geneval_shi", "pickscore_shi"])
    grids = {"geneval_shi": [f"geneval_shi|a={a}" for a in (0.25, 0.5, 0.75)] + ["geneval_shi"],
             "pickscore_shi": [f"pickscore_shi|a={a}" for a in (0.25, 0.5, 0.75)] + ["pickscore_shi"]}
    cases = [("geneval_shi", "geneval150_e2", "geneval_0005"), ("pickscore_shi", "diversity_v3_100", "div3_parti_0118")]
    gen, existing, menu_member, exist_bench = generate_flux_list, "pv1-geneval_shi", "geneval_shi|a=0.75", "geneval150_e2"
    test_strengths = {"geneval_shi": ["geneval_shi|a=0.75", "geneval_shi|a=0.5"], "pickscore_shi": ["pickscore_shi|a=0.75", "pickscore_shi|a=0.5"]}
else:
    fam = registry.FamilyV3("sdxl", full="dpo+wi0.25,0.5,0.75")
    grids = {"dpo": [f"dpo_wi{a}|cfg=5.0" for a in (0.25, 0.5, 0.75)] + ["dpo|cfg=5.0"]}
    cases = [("dpo", "diversity_v3_100", "div3_parti_0118")]
    gen, existing, menu_member, exist_bench = generate_sdxl_list, "pv2-dpo|cfg=5.0", "dpo_wi0.75|cfg=5.0", "diversity_v3_100"
    test_strengths = {"dpo": ["dpo_wi0.75|cfg=5.0", "dpo_wi0.5|cfg=5.0"]}
dfl = fam.cfg["defaults"]; res, steps = dfl["res"], dfl["steps"]
nb = 8 if F == "flux" else 4
for L, bench, pid in cases:
    prompt = {p["id"]: p for p in load_prompts(bench)}[pid]["prompt"]
    s = [image_seed(pid, j) for j in range(nb)]
    G = {m: fam.generate(prompt, s, MemberSpec.parse(m)) for m in grids[L]}
    for m in test_strengths[L]:
        sp = MemberSpec.parse(m)
        l1 = gen(fam, [prompt] * nb, s, sp, res, steps)
        l2 = gen(fam, [prompt] * nb, s, sp, res, steps)
        out(family=F, member=m, test="floor list x2", diff=d(l1, l2))
        out(family=F, member=m, test="list vs Family.generate at each strength (mean over seeds)",
            mean_diff={g: round(float(np.mean(d(l1, G[g]))), 2) for g in grids[L]})
    g2 = fam.generate(prompt, s, MemberSpec.parse(grids[L][1]))
    out(family=F, member=grids[L][1], test="floor generate x2", diff=d(G[grids[L][1]], g2))
# existing rewrite member, regenerated with pv_sample's code at its pool batch
pid = "geneval_0005" if F == "flux" else "div3_parti_0118"
js = list(range(8 if F == "flux" else 4))
pl, used, row = pool(F, existing, exist_bench, pid, js)
real = MemberSpec.parse(existing.split("-", 1)[1])
r1 = gen(fam, used, [image_seed(pid, j) for j in js], real, res, steps)
out(family=F, test=f"EXISTING {existing}: pv_sample path regenerated vs its pool", diff=d(r1, pl))
# menu member at reduced strength: Family.generate vs pool (pool batch unknown -> same n as the pool shard batch default 8/4)
pl2, _, _ = pool(F, menu_member, exist_bench, pid, js)
g = fam.generate({p["id"]: p for p in load_prompts(exist_bench)}[pid]["prompt"], [image_seed(pid, j) for j in js], MemberSpec.parse(menu_member))
out(family=F, test=f"menu member {menu_member}: Family.generate vs its pool", diff=d(g, pl2))
