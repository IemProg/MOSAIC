"""Sampler for prompt-variant members on any SD3.5-M bench (WS-B). Member 'pv<V>-<lora>': image j of prompt p is generated
from variant j of p (results/highacc/variants/v<V>.jsonl) with the <lora> member and the paired seed of (p, j). Index rows
keep the ORIGINAL prompt id (scorers judge the original prompt) and record prompt_used. Uses WS-H's generate_sd3
(mosaic.highacc.preview; prompt lists, one image per prompt) and variant files, unchanged.

python -m mosaic.backbones.pv_sample --member pv2-pickscore_kl --bench diversity_v3_100 --n 16 [--shard auto/4] [--tag smoke]
"""
from __future__ import annotations

import argparse
import os
import re
import socket
import time

from ..highacc.preview import generate_sd3
from ..seeding import initial_noise
from ..io import append_jsonl, load_prompts, read_jsonl, read_jsonl_glob, shard
from ..members import MemberSpec
from ..paths import RESULTS, image_dir, run_dir
from ..seeding import image_seed
from . import registry

VDIR = os.path.join(RESULTS, "highacc", "variants")


def generate_flux_list(fam, prompts, seeds, spec, res, steps):
    """FLUX branch of mosaic.members.Family.generate with one prompt per image (same latents, guidance, T5 length)."""
    import torch
    fam.check_spec(spec)
    cfg = spec.cfg if spec.cfg is not None else fam.cfg["defaults"]["cfg"]
    B = len(seeds)
    lat = initial_noise(seeds, fam.latent_shape(res)) * spec.temp
    fam.ctrl.begin(spec, steps, seeds)
    try:
        with torch.inference_mode():
            c, h, w = lat.shape[1:]
            packed = fam.pipe._pack_latents(lat, B, c, h, w)
            out = fam.pipe(prompt=list(prompts), num_images_per_prompt=1, height=res, width=res, num_inference_steps=steps,
                           guidance_scale=cfg, max_sequence_length=512, latents=packed.to(fam.device, fam.dtype), output_type="pil")
    finally:
        fam.ctrl.end()
    return out.images


def generate_sdxl_list(fam, prompts, seeds, spec, res, steps):
    """SDXL branch of mosaic.members.Family.generate with one prompt per image (same fp16 latents, CFG, negative prompt "")."""
    import torch
    fam.check_spec(spec)
    cfg = spec.cfg if spec.cfg is not None else fam.cfg["defaults"]["cfg"]
    lat = initial_noise(seeds, fam.latent_shape(res)) * spec.temp
    if hasattr(fam, "_set_wi") and spec.sharp in getattr(fam, "wi_names", []):
        fam._set_wi(spec.sharp)
    fam.ctrl.begin(spec, steps, seeds)
    try:
        with torch.inference_mode():
            out = fam.pipe(prompt=list(prompts), negative_prompt=[""] * len(seeds), num_images_per_prompt=1, height=res, width=res,
                           num_inference_steps=steps, guidance_scale=cfg, latents=lat.to(fam.device, torch.float16), output_type="pil")
    finally:
        fam.ctrl.end()
    return out.images


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--member", required=True); ap.add_argument("--bench", required=True)
    ap.add_argument("--family", default="sd35m", choices=["sd35m", "flux", "sdxl"])
    ap.add_argument("--skip_missing", action="store_true", help="skip prompts without variants (e.g. colour-ablation set)")
    ap.add_argument("--ids_from", default="", help="keep only the prompt ids of this bench (e.g. geneval150_e2 inside geneval200)")
    ap.add_argument("--n", type=int, default=16); ap.add_argument("--n_prompts", type=int, default=0)
    ap.add_argument("--batch", type=int, default=8); ap.add_argument("--shard", default=None); ap.add_argument("--tag", default="")
    a = ap.parse_args(argv)
    m = re.match(r"^pv([A-Za-z0-9]+)-(.+)$", a.member)
    vset, real = m.group(1), m.group(2)
    spec = MemberSpec.parse(real)
    tag = MemberSpec.parse(a.member).tag
    variants = {r["id"]: r["variants"] for r in read_jsonl(os.path.join(VDIR, f"v{vset}.jsonl"))}
    prompts = load_prompts(a.bench)
    if a.ids_from:
        keep = {p["id"] for p in load_prompts(a.ids_from)}
        prompts = [p for p in prompts if p["id"] in keep]
    if a.n_prompts:
        prompts = prompts[: a.n_prompts]
    if a.skip_missing:
        prompts = [p for p in prompts if p["id"] in variants]
    missing = [p["id"] for p in prompts if p["id"] not in variants or len(variants[p["id"]]) < a.n]
    if missing:
        raise SystemExit(f"variants v{vset} missing / too short for {len(missing)} prompts, e.g. {missing[:3]}")
    if a.shard and a.shard.startswith("auto/"):
        a.shard = f"{int(os.environ['SLURM_ARRAY_TASK_ID'])}/{a.shard.split('/')[1]}"
    prompts = shard(prompts, a.shard)
    F = a.family
    if F == "sdxl":   # SDXL tuned models are full UNets; '<full>_wi<a>' = weight interpolation (registry.FamilyV3, as the menu)
        wim = re.match(r"^(.+)_wi([0-9.]+)$", spec.sharp or "")
        fam = registry.FamilyV3(F, full=f"{wim.group(1)}+wi{wim.group(2)}" if wim else spec.sharp)
    else:
        fam = registry.FamilyV3(F, loras=[spec.sharp] if spec.sharp else [])
    d = fam.cfg["defaults"]
    res, steps = d["res"], d["steps"]
    rd = run_dir(F, tag, a.bench, a.tag)
    have = {(r["id"], r["j"]) for r in read_jsonl_glob(os.path.join(rd, "index", "*.jsonl")) if os.path.exists(r["path"])}
    shard_name = "shard" + (a.shard.replace("/", "of") if a.shard else "0of1")
    print(f"[pv_sample] {a.member} (real {real}, v{vset}) bench={a.bench} prompts={len(prompts)} host={socket.gethostname()}", flush=True)
    for pi, p in enumerate(prompts):
        todo = [j for j in range(a.n) if (p["id"], j) not in have]
        idir = os.path.join(image_dir(F, tag, a.bench, a.tag), p["id"])
        os.makedirs(idir, exist_ok=True)
        for b0 in range(0, len(todo), a.batch):
            jb = todo[b0: b0 + a.batch]
            seeds = [image_seed(p["id"], j) for j in jb]
            text = [variants[p["id"]][j] for j in jb]
            t0 = time.time()
            gen = {"sd35m": generate_sd3, "flux": generate_flux_list, "sdxl": generate_sdxl_list}[F]
            ims = gen(fam, text, seeds, spec, res, steps)
            dt = time.time() - t0
            rows = []
            for j, s, im, t in zip(jb, seeds, ims, text):
                path = os.path.join(idir, f"{j:03d}.jpg")
                im.save(path, quality=92)
                rows.append(dict(id=p["id"], j=j, seed=s, path=path, member=a.member, family=F, bench=a.bench, res=res,
                                 steps=steps, sec=dt / len(jb), prompt_used=t, variant_set=vset))
            append_jsonl(os.path.join(rd, "index", shard_name + ".jsonl"), rows)
        if pi % 10 == 0:
            print(f"[pv_sample] {pi + 1}/{len(prompts)}", flush=True)
    print("[pv_sample] DONE", flush=True)


if __name__ == "__main__":
    main()
