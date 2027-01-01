"""Early-window diversity injection and prompt-variant members, and their sampler (SD3.5-M, mosaic env, 1 GPU).

Member strings (all parse with mosaic.members.MemberSpec, so every scorer / embedder finds the pool by its tag):
  ew<w>-<lora>|pg=0.2          particle guidance (mosaic's latent PG, same scaling fix) only for steps < w * S
  ew<w>-<lora>|eta=1.5         Flow-GRPO SDE noise only for steps < w * S (deterministic Euler afterwards)
  ew<w>-<lora>|pg=0.1,eta=1.0  both
  <lora>|cads=0.2,cads_t1=0.8,cads_t2=1.0   CADS in its own window (condition noised for progress u > t1, i.e. the first
                               1 - t1 of the steps; full noise at u >= t2); a plain mosaic member, no window needed
  pv<V>-<lora>[|opts]          prompt variants: image j is generated from variant j of the prompt (results/highacc/variants/
                               v<V>.jsonl, mosaic.highacc.variants); correctness is always scored against the ORIGINAL prompt
                               (index rows keep the original prompt id; every scorer reads the prompt from its id)
After the window the member is exactly the full-strength LoRA (adapter scale 1, CFG 4.5, ODE).

python -m mosaic.highacc.early --members "ew0.2-geneval_nokl|eta=1.5;pv1-geneval_nokl" --split dev --n 16 [--shard auto/4]
Images / index: the standard mosaic layout (images/sd35m/<tag>/geneval200/..., results/sd35m/<tag>/geneval200/index).
"""
from __future__ import annotations

import argparse
import json
import os
import re
import socket
import sys
import time

from ..io import append_jsonl, read_jsonl, read_jsonl_glob, shard
from ..members import Controller, Family, MemberSpec
from ..paths import RESULTS, image_dir, run_dir
from ..seeding import image_seed
from ..compose.splits import prompts_for

VARIANT_DIR = os.path.join(RESULTS, "highacc", "variants")
_HEAD = re.compile(r"^(ew|pv)([0-9.]+|[A-Za-z0-9]+?)-(.+)$")


class EarlyController(Controller):
    """mosaic Controller whose particle guidance and SDE noise act only for steps < window * num_steps."""

    window = 1.0

    def _active(self, step):
        return step < self.window * self.num_steps - 1e-9

    def _particle(self, v, args, kw, step):
        if not self._active(step):
            return v
        return super()._particle(v, args, kw, step)

    def _sde_step(self, model_output, timestep, sample, *a, return_dict=True, **k):
        sch = self.scheduler
        if sch.step_index is None:
            sch._init_step_index(timestep)
        if not self._active(int(sch.step_index)):
            return self._orig_step(model_output, timestep, sample, *a, return_dict=return_dict, **k)
        return super()._sde_step(model_output, timestep, sample, *a, return_dict=return_dict, **k)


def translate(member: str):
    """-> (real mosaic spec string, window, variant set or None)."""
    head, sep, opts = member.partition("|")
    m = _HEAD.match(head)
    if not m:
        return member, 1.0, None
    kind, val, lora = m.groups()
    real = lora + (sep + opts if opts else "")
    if kind == "ew":
        w = float(val)
        if not 0 < w <= 1:
            raise ValueError(f"window {w} in {member!r}")
        return real, w, None
    return real, 1.0, val


def install_early_controller(fam):
    """Replace the family's Controller by an EarlyController (same denoiser / scheduler / LoRAs)."""
    fam.denoiser.forward = fam.ctrl.orig_forward
    fam.ctrl = EarlyController(fam.denoiser, fam.pipe.scheduler, fulls=fam.ctrl.fulls,
                               cfg_batched=fam.ctrl.cfg_batched, flow=fam.ctrl.flow)
    fam.ctrl.switch.use(None)
    return fam.ctrl


def load_variants(vset: str):
    p = os.path.join(VARIANT_DIR, f"v{vset}.jsonl")
    return {r["id"]: r["variants"] for r in read_jsonl(p)}


def main(argv=None):
    from .preview import Capture, generate_sd3
    ap = argparse.ArgumentParser()
    ap.add_argument("--family", default="sd35m")
    ap.add_argument("--members", required=True, help="';'-separated member strings")
    ap.add_argument("--bench", default="geneval200")
    ap.add_argument("--split", default="dev", choices=["dev", "test", "all"])
    ap.add_argument("--ids", default="")
    ap.add_argument("--n_prompts", type=int, default=0)
    ap.add_argument("--n", type=int, default=16)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--shard", default=None)
    ap.add_argument("--tag", default="")
    ap.add_argument("--done_marker", default="")
    args = ap.parse_args(argv)
    members = [s.strip() for s in args.members.split(";") if s.strip()]
    tr = {m: translate(m) for m in members}
    specs = {m: MemberSpec.parse(tr[m][0]) for m in members}
    tags = {m: MemberSpec.parse(m).tag for m in members}
    prompts = prompts_for(args.split, args.bench)
    if args.ids:
        prompts = [p for p in prompts if p["id"] in args.ids.split(",")]
    if args.n_prompts:
        prompts = prompts[:args.n_prompts]
    allp = list(prompts)
    if args.shard and args.shard.startswith("auto/"):
        args.shard = f"{int(os.environ['SLURM_ARRAY_TASK_ID'])}/{args.shard.split('/')[1]}"
    prompts = shard(prompts, args.shard)
    shard_name = "shard" + (args.shard.replace("/", "of") if args.shard else "0of1") + f"_{args.split}"
    loras = sorted({s.sharp for s in specs.values() if s.sharp})
    fam = Family(args.family, loras=loras)
    ctrl = install_early_controller(fam)
    variants = {m: load_variants(tr[m][2]) for m in members if tr[m][2] is not None}
    d = fam.cfg["defaults"]
    res, steps = d["res"], d["steps"]
    print(f"[highacc.early] members={members} split={args.split} prompts={len(prompts)} n={args.n} "
          f"host={socket.gethostname()} load={fam.load_seconds:.0f}s", flush=True)
    for pi, p in enumerate(prompts):
        for m in members:
            real, w, vset = tr[m]
            rd = run_dir(args.family, tags[m], args.bench, args.tag)
            have = {(r["id"], r["j"]) for r in read_jsonl_glob(os.path.join(rd, "index", "*.jsonl")) if os.path.exists(r["path"])}
            todo = [j for j in range(args.n) if (p["id"], j) not in have]
            if not todo:
                continue
            idir = os.path.join(image_dir(args.family, tags[m], args.bench, args.tag), p["id"])
            os.makedirs(idir, exist_ok=True)
            for b0 in range(0, len(todo), args.batch):
                jb = todo[b0:b0 + args.batch]
                seeds = [image_seed(p["id"], j) for j in jb]
                text = p["prompt"] if vset is None else [variants[m][p["id"]][j] for j in jb]
                ctrl.window = w
                cap = Capture(fam.pipe.scheduler, [])
                t0 = time.time()
                imgs = generate_sd3(fam, text, seeds, specs[m], res, steps, capture=cap)
                dt = time.time() - t0
                rows = []
                for t, (j, s, im) in enumerate(zip(jb, seeds, imgs)):
                    path = os.path.join(idir, f"{j:03d}.jpg")
                    im.save(path, quality=92)
                    r = dict(id=p["id"], j=j, seed=s, path=path, member=m, family=args.family, bench=args.bench, res=res,
                             steps=steps, sec=dt / len(jb), nfe=cap.rows / len(jb), window=w)
                    if vset is not None:
                        r["prompt_used"] = text[t]
                    rows.append(r)
                append_jsonl(os.path.join(rd, "index", shard_name + ".jsonl"), rows)
                if pi < 2:
                    print(f"  {p['id']} {m} batch={len(jb)} {dt:.1f}s nfe/img={cap.rows / len(jb):.0f}", flush=True)
        if pi % 5 == 0:
            print(f"[highacc.early] {pi + 1}/{len(prompts)} prompts", flush=True)
    if args.done_marker:
        missing = 0
        for m in members:
            rd = run_dir(args.family, tags[m], args.bench, args.tag)
            have = {(r["id"], r["j"]) for r in read_jsonl_glob(os.path.join(rd, "index", "*.jsonl")) if os.path.exists(r["path"])}
            missing += sum(1 for p in allp for j in range(args.n) if (p["id"], j) not in have)
        if missing == 0:
            os.makedirs(os.path.dirname(os.path.abspath(args.done_marker)), exist_ok=True)
            with open(args.done_marker, "w") as f:
                f.write(json.dumps(dict(members=members, split=args.split, n=args.n, time=time.ctime())) + "\n")
            print(f"[highacc.early] complete -> {args.done_marker}", flush=True)
        else:
            print(f"[highacc.early] {missing} images missing over the split (other shards running?)", flush=True)
    print("[highacc.early] DONE", flush=True)


if __name__ == "__main__":
    sys.exit(main())
