"""Diagnostic (2026-11-16, after the u1116 SD3.5-M smoke): is the list-path vs Family.generate difference a path bug or the bf16/GPU floor?
python -m mosaic.backbones.pv_path_diag  -> JSON lines (mean |diff| per image, 0-255 scale)

1. floor: Family.generate twice; list path twice (same seeds, same batch)
2. batch: Family.generate with batch 2 vs batch 16 (pool used batch 16)
3. prompt embeddings: pipe.encode_prompt(prompt, num_images_per_prompt=2) vs encode_prompt([prompt, prompt]) (max |diff|)
4. existing member pv1-geneval_nokl|a=0.75 (pool made by pv_sample, batch 8): regenerate its first 8 images with pv_sample's code -> vs pool
5. same for the new member geneval_kl|a=0.5 via Family.generate batch 16 vs its pool (menu pool path)
"""
import json
import os

import numpy as np
import torch
from PIL import Image

from . import registry
from ..highacc.preview import generate_sd3
from ..io import load_prompts, read_jsonl, read_jsonl_glob
from ..members import MemberSpec
from ..paths import RESULTS, run_dir
from ..seeding import image_seed
from ..tags import member_tag


def d(x, y):
    return [round(float(np.abs(np.asarray(a, np.int16) - np.asarray(b, np.int16)).mean()), 3) for a, b in zip(x, y)]


def pool(F, member, bench, pid, js):
    idx = {(r["id"], r["j"]): r for r in read_jsonl_glob(os.path.join(run_dir(F, member_tag(member), bench), "index", "*.jsonl"))}
    return [Image.open(idx[(pid, j)]["path"]).convert("RGB") for j in js], [idx[(pid, j)].get("prompt_used") for j in js]


def out(**kw):
    print(json.dumps(kw), flush=True)


meta = {p["id"]: p for p in load_prompts("geneval200")}
pid = "geneval_0005"; prompt = meta[pid]["prompt"]
res, steps = 512, 40
for L, a in (("geneval_kl", 0.5), ("geneval_nokl", 0.75)):
    fam = registry.FamilyV3("sd35m", loras=[L])
    spec = MemberSpec.parse(f"{L}|a={a}")
    s2 = [image_seed(pid, j) for j in (0, 1)]
    g1 = fam.generate(prompt, s2, spec); g2 = fam.generate(prompt, s2, spec)
    l1 = generate_sd3(fam, [prompt] * 2, s2, spec, res, steps); l2 = generate_sd3(fam, [prompt] * 2, s2, spec, res, steps)
    out(L=L, a=a, test="floor generate x2", diff=d(g1, g2)); out(L=L, a=a, test="floor list x2", diff=d(l1, l2))
    out(L=L, a=a, test="list vs generate", diff=d(l1, g1))
    s16 = [image_seed(pid, j) for j in range(16)]
    g16 = fam.generate(prompt, s16, spec)
    out(L=L, a=a, test="generate batch2 vs batch16 (j0,j1)", diff=d(g1, g16[:2]))
    try:
        pl, _ = pool("sd35m", f"{L}|a={a}", "geneval200", pid, list(range(16)))
        out(L=L, a=a, test="menu pool vs generate batch16", diff=d(pl, g16))
        out(L=L, a=a, test="menu pool vs list (j0,j1)", diff=d(pl[:2], l1))
    except KeyError as e:
        out(L=L, a=a, test="menu pool missing", err=str(e))
    with torch.inference_mode():
        e1 = fam.pipe.encode_prompt(prompt=prompt, prompt_2=None, prompt_3=None, num_images_per_prompt=2, do_classifier_free_guidance=True, negative_prompt="")
        e2 = fam.pipe.encode_prompt(prompt=[prompt] * 2, prompt_2=None, prompt_3=None, num_images_per_prompt=1, do_classifier_free_guidance=True,
                                    negative_prompt=[""] * 2)
    out(L=L, a=a, test="prompt embeds single*2 vs list", maxdiff=[float((x.float() - y.float()).abs().max()) for x, y in zip(e1, e2)])
    if L == "geneval_nokl":   # existing rewrite member made by pv_sample (batch 8, variant prompts)
        m = "pv1-geneval_nokl|a=0.75"
        js = list(range(8))
        pl, used = pool("sd35m", m, "geneval200", pid, js)
        V = {r["id"]: r["variants"] for r in read_jsonl(os.path.join(RESULTS, "highacc", "variants", "v1.jsonl"))}
        assert used == [V[pid][j] for j in js]
        r1 = generate_sd3(fam, used, [image_seed(pid, j) for j in js], spec, res, steps)
        r2 = generate_sd3(fam, used, [image_seed(pid, j) for j in js], spec, res, steps)
        out(test="EXISTING pv1-geneval_nokl|a=0.75: pv_sample path regenerated vs its pool (batch 8)", diff=d(r1, pl))
        out(test="EXISTING pv1-geneval_nokl|a=0.75: regenerated twice", diff=d(r1, r2))
    del fam; torch.cuda.empty_cache()
