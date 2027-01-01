"""Sharded, resume-safe sampling.

python -m mosaic.sample --family sd35m --members base,geneval_kl --bench geneval200 --n 32 \
       --shard 0/4 [--res 512 --steps 40 --batch 8 --tag ""] [--probe]

Images : $MOSAIC_DATA/images/<family>/<member_tag>/<bench>[__tag]/<prompt_id>/<j:03d>.jpg
Index  : results/<family>/<member_tag>/<bench>[__tag]/index/shard<i>of<N>.jsonl  (one row per image)

Several members in one process share the loaded pipeline (LoRA switching is free); the loop order is
prompt -> member -> image batch, so a killed job loses at most one batch. On restart, every
(prompt, j) already present in the index files (any shard) with an existing image is skipped.
"""
from __future__ import annotations

import argparse
import json
import os
import socket
import sys
import time

from .io import append_jsonl, load_prompts, read_jsonl_glob, shard
from .members import FAMILIES, Family, MemberSpec
from .paths import image_dir, run_dir
from .seeding import image_seed


def done_set(family, tag_member, bench, tag):
    rows = read_jsonl_glob(os.path.join(run_dir(family, tag_member, bench, tag), "index", "*.jsonl"))
    return {(r["id"], r["j"]) for r in rows if os.path.exists(r["path"])}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--family", required=True, choices=sorted(FAMILIES))
    ap.add_argument("--members", required=True, help="comma-separated member specs (';' separates if specs contain ',')")
    ap.add_argument("--bench", required=True)
    ap.add_argument("--n", type=int, default=32, help="images per prompt per member")
    ap.add_argument("--j0", type=int, default=0, help="first image index (extend a run with more seeds)")
    ap.add_argument("--n_prompts", type=int, default=0, help="first n prompts only (0 = all)")
    ap.add_argument("--shard", default=None, help="i/N")
    ap.add_argument("--res", type=int, default=None)
    ap.add_argument("--steps", type=int, default=None)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--tag", default="", help="suffix for the bench dir (e.g. res1024)")
    ap.add_argument("--full", default=None, help="full-weight sharpener to load (FLUX: replaces base)")
    ap.add_argument("--quality", type=int, default=92, help="JPEG quality")
    ap.add_argument("--probe", action="store_true", help="timing probe: print s/img per batch, write timing.json")
    ap.add_argument("--offload", action="store_true")
    ap.add_argument("--reuse_bench", default=None, help="reuse images of the same prompt ids from another bench dir (e.g. geneval200)")
    args = ap.parse_args(argv)

    sep = ";" if ";" in args.members else ","
    specs = [MemberSpec.parse(s) for s in args.members.split(sep) if s.strip()]
    loras = sorted({s.sharp for s in specs if s.sharp and s.sharp in FAMILIES[args.family]["loras"]})
    prompts = load_prompts(args.bench)
    if args.n_prompts:
        prompts = prompts[: args.n_prompts]
    if args.shard and args.shard.startswith("auto/"):   # SLURM job arrays: --array=0-(N-1)%2 --shard auto/N
        args.shard = f"{int(os.environ['SLURM_ARRAY_TASK_ID'])}/{args.shard.split('/')[1]}"
    prompts = shard(prompts, args.shard)
    shard_name = "shard" + (args.shard.replace("/", "of") if args.shard else "0of1")

    fam = Family(args.family, loras=loras, full=args.full, offload=args.offload)
    d = fam.cfg["defaults"]
    res, steps = args.res or d["res"], args.steps or d["steps"]
    print(f"[sample] {args.family} members={[s.raw for s in specs]} bench={args.bench} prompts={len(prompts)} "
          f"n={args.n} res={res} steps={steps} load={fam.load_seconds:.0f}s host={socket.gethostname()}", flush=True)
    bench_name = os.path.basename(args.bench).replace(".jsonl", "")
    done = {s.tag: done_set(args.family, s.tag, bench_name, args.tag) for s in specs}
    if args.reuse_bench:   # import images already generated for the same prompt ids under another bench name
        ids = {p["id"] for p in prompts}
        for spec in specs:
            rows = read_jsonl_glob(os.path.join(run_dir(args.family, spec.tag, args.reuse_bench, args.tag), "index", "*.jsonl"))
            new = [dict(r, bench=bench_name, reused_from=args.reuse_bench) for r in rows
                   if r["id"] in ids and (r["id"], r["j"]) not in done[spec.tag] and os.path.exists(r["path"])
                   and r.get("res") == res and r.get("steps") == steps and args.j0 <= r["j"] < args.j0 + args.n]
            if new:
                append_jsonl(os.path.join(run_dir(args.family, spec.tag, bench_name, args.tag), "index", f"reused_{shard_name}.jsonl"), new)
                done[spec.tag] |= {(r["id"], r["j"]) for r in new}
                print(f"[sample] {spec.raw}: reused {len(new)} images from {args.reuse_bench}", flush=True)
    timings = []
    js = list(range(args.j0, args.j0 + args.n))
    for pi, p in enumerate(prompts):
        for spec in specs:
            todo = [j for j in js if (p["id"], j) not in done[spec.tag]]
            if not todo:
                continue
            idir = os.path.join(image_dir(args.family, spec.tag, bench_name, args.tag), p["id"])
            os.makedirs(idir, exist_ok=True)
            index_path = os.path.join(run_dir(args.family, spec.tag, bench_name, args.tag), "index", shard_name + ".jsonl")
            for b0 in range(0, len(todo), args.batch):
                jb = todo[b0: b0 + args.batch]
                seeds = [image_seed(p["id"], j) for j in jb]
                t0 = time.time()
                imgs = fam.generate(p["prompt"], seeds, spec, res=res, steps=steps)
                dt = time.time() - t0
                rows = []
                for j, s, im in zip(jb, seeds, imgs):
                    path = os.path.join(idir, f"{j:03d}.jpg")
                    im.save(path, quality=args.quality)
                    rows.append(dict(id=p["id"], j=j, seed=s, path=path, member=spec.raw, family=args.family,
                                     bench=bench_name, res=res, steps=steps, sec=dt / len(jb)))
                append_jsonl(index_path, rows)
                timings.append(dict(member=spec.raw, batch=len(jb), sec=dt, sec_per_img=dt / len(jb)))
                if args.probe or pi < 2:
                    print(f"  {p['id']} {spec.raw} batch={len(jb)} {dt:.1f}s ({dt / len(jb):.2f} s/img)", flush=True)
        if pi % 10 == 0:
            print(f"[sample] {pi + 1}/{len(prompts)} prompts done", flush=True)
    if args.probe:
        out = os.path.join(run_dir(args.family, "_timing", bench_name, args.tag), f"timing_res{res}_steps{steps}_b{args.batch}.json")
        os.makedirs(os.path.dirname(out), exist_ok=True)
        import torch
        steady = [t for t in timings[1:]] or timings
        summ = dict(family=args.family, res=res, steps=steps, batch=args.batch, gpu=torch.cuda.get_device_name(0),
                    load_seconds=fam.load_seconds,
                    sec_per_img_by_member={m: sum(t["sec_per_img"] for t in steady if t["member"] == m) /
                                           max(1, sum(1 for t in steady if t["member"] == m)) for m in {t["member"] for t in steady}},
                    peak_mem_gb=torch.cuda.max_memory_allocated() / 2 ** 30, raw=timings)
        json.dump(summ, open(out, "w"), indent=1)
        print(json.dumps({k: v for k, v in summ.items() if k != "raw"}, indent=1))
    print("[sample] DONE", flush=True)


if __name__ == "__main__":
    sys.exit(main())
