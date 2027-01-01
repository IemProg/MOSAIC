"""Sampling for workstream C (joint / coupled methods). Resume-safe; one unit = (prompt, method), all n items.

python -m mosaic.compose.sample_compose --methods "cmg-geneval_nokl__lam0.1;apg-geneval_kl__w4.5" \
       --split dev --n 16 [--shard auto/4] [--n_prompts 2 --tag smoke]

Images: $MOSAIC_DATA/images/sd35m/<method>/geneval200[__tag]/<id>/<j:03d>.jpg   (standard mosaic layout,
Index : results/sd35m/<method>/geneval200[__tag]/index/shard*.jsonl                so post.sh / scorers work)
Index rows add: role (B/L), nfe (transformer evaluations per image), extra (VJP steps of the prompt), method.
Guidance logs (per step) go to results/compose/_logs/<method>/<id>.json for the first prompts.
"""
from __future__ import annotations

import argparse
import json
import os
import socket
import sys
import time

from ..io import append_jsonl, read_jsonl_glob, shard
from ..members import Family
from ..paths import RESULTS, image_dir, run_dir
from ..seeding import image_seed
from .joint import FeatureFn, generate_joint
from .methods import Method
from .splits import prompts_for


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--family", default="sd35m")
    ap.add_argument("--methods", required=True, help="';'-separated method specs (mosaic.compose.methods)")
    ap.add_argument("--bench", default="geneval200")
    ap.add_argument("--split", default="dev", choices=["dev", "test", "all"])
    ap.add_argument("--n", type=int, default=16)
    ap.add_argument("--n_prompts", type=int, default=0)
    ap.add_argument("--ids", default="", help="comma-separated prompt ids (subset of the split)")
    ap.add_argument("--shard", default=None)
    ap.add_argument("--tag", default="")
    ap.add_argument("--quality", type=int, default=92)
    ap.add_argument("--log_prompts", type=int, default=3)
    ap.add_argument("--done_marker", default="", help="write this file when ALL prompts of the split are complete for all methods")
    args = ap.parse_args(argv)
    methods = [Method.parse(s) for s in args.methods.split(";") if s.strip()]
    prompts = prompts_for(args.split, args.bench)
    if args.ids:
        want = args.ids.split(",")
        prompts = [p for p in prompts if p["id"] in want]
    if args.n_prompts:
        prompts = prompts[: args.n_prompts]
    if args.shard and args.shard.startswith("auto/"):
        args.shard = f"{int(os.environ['SLURM_ARRAY_TASK_ID'])}/{args.shard.split('/')[1]}"
    prompts = shard(prompts, args.shard)
    shard_name = "shard" + (args.shard.replace("/", "of") if args.shard else "0of1") + f"_{args.split}"
    loras = sorted({m.sharp for m in methods})
    fam = Family(args.family, loras=loras)
    d = fam.cfg["defaults"]
    res, steps = d["res"], d["steps"]
    feats = {}
    for m in methods:
        sp = str(m.opts.get("sp", ""))
        if sp in ("clip", "dino") and sp not in feats:
            feats[sp] = FeatureFn(fam.pipe.vae, sp, fam.device)
    print(f"[compose] methods={[m.raw for m in methods]} split={args.split} prompts={len(prompts)} n={args.n} "
          f"host={socket.gethostname()} load={fam.load_seconds:.0f}s", flush=True)
    for pi, p in enumerate(prompts):
        for m in methods:
            rd = run_dir(args.family, m.tag, args.bench, args.tag)
            have = {(r["id"], r["j"]) for r in read_jsonl_glob(os.path.join(rd, "index", "*.jsonl")) if os.path.exists(r["path"])}
            js = list(range(args.n))
            if all((p["id"], j) in have for j in js):
                continue
            seeds = [image_seed(p["id"], j) for j in js]
            log = []
            ff = feats.get(str(m.opts.get("sp", "")))
            t0 = time.time()
            imgs, hook = generate_joint(fam, p["prompt"], seeds, m, res=res, steps=steps, feature_fn=ff, log=log)
            dt = time.time() - t0
            idir = os.path.join(image_dir(args.family, m.tag, args.bench, args.tag), p["id"])
            os.makedirs(idir, exist_ok=True)
            rows = []
            nfe_img = hook.nfe / len(js)
            for j, s, im, role in zip(js, seeds, imgs, hook.roles):
                path = os.path.join(idir, f"{j:03d}.jpg")
                im.save(path, quality=args.quality)
                rows.append(dict(id=p["id"], j=j, seed=s, path=path, member=m.raw, method=m.raw, role=role,
                                 family=args.family, bench=args.bench, res=res, steps=steps, sec=dt / len(js),
                                 nfe=nfe_img, extra=hook.extra))
            append_jsonl(os.path.join(rd, "index", shard_name + ".jsonl"), rows)
            if pi < args.log_prompts:
                ld = os.path.join(RESULTS, "compose", "_logs", m.tag + (f"__{args.tag}" if args.tag else ""))
                os.makedirs(ld, exist_ok=True)
                json.dump(dict(id=p["id"], prompt=p["prompt"], sec=dt, nfe=hook.nfe, extra=hook.extra, roles=hook.roles, log=log),
                          open(os.path.join(ld, f"{p['id']}.json"), "w"), indent=1)
            print(f"  {p['id']} {m.raw} {dt:.1f}s ({dt / len(js):.2f} s/img) nfe/img={nfe_img:.0f} extra={hook.extra}", flush=True)
        if pi % 5 == 0:
            print(f"[compose] {pi + 1}/{len(prompts)} prompts done", flush=True)
    if args.done_marker:
        allp = prompts_for(args.split, args.bench)
        if args.ids:
            allp = [p for p in allp if p["id"] in args.ids.split(",")]
        if args.n_prompts:
            allp = allp[: args.n_prompts]
        missing = 0
        for m in methods:
            rd = run_dir(args.family, m.tag, args.bench, args.tag)
            have = {(r["id"], r["j"]) for r in read_jsonl_glob(os.path.join(rd, "index", "*.jsonl")) if os.path.exists(r["path"])}
            missing += sum(1 for p in allp for j in range(args.n) if (p["id"], j) not in have)
        if missing == 0:
            os.makedirs(os.path.dirname(os.path.abspath(args.done_marker)), exist_ok=True)
            with open(args.done_marker, "w") as f:
                f.write(json.dumps(dict(methods=[m.raw for m in methods], split=args.split, n=args.n, time=time.ctime())) + "\n")
            print(f"[compose] all complete -> {args.done_marker}", flush=True)
        else:
            print(f"[compose] {missing} images still missing over the split (other shards running?)", flush=True)
    print("[compose] DONE", flush=True)


if __name__ == "__main__":
    sys.exit(main())
