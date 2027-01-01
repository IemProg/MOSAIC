"""Preview capture and the online diverse-seed sampler (SD3.5-M; mosaic env, 1 GPU).

Preview of a seed after p steps = the sampler's own x0-prediction at step p-1, x0 = x_{p-1} - sigma_{p-1} v_{p-1}
(v = the guided velocity the scheduler receives, i.e. exactly what the member uses; captured by wrapping
scheduler.step, so it is valid for every member incl. time switches, CADS, SDE). Embeddings of a preview:
  dino : facebook/dinov2-base CLS of the VAE-decoded x0 (same preprocessing as mosaic.embed)
  lat8 : the x0 latent average-pooled to 16 x 8 x 8 (no decode)

Modes
  pool    : generate full images for seeds j0..j0+n-1 in the standard mosaic layout (bench dir geneval200__<tag>) and
            store the previews of every seed on the way (no extra NFE).
  preview : previews only for seeds of an EXISTING pool (stops after p_max steps; NFE 2 p_max per seed). Same batch
            composition as mosaic.sample (batches of --batch in j order), so the first p steps match the pool.
  online  : the deployable method on a few prompts: per block, m * |block| candidates are run for p steps in ONE batch,
            the chosen |block| are selected on their previews (select.select_blocks) and the batch shrinks to them
            (pipeline callback) and finishes; NFE counted from the transformer calls. Used by the smoke test to show
            that the chosen images equal the pool images of the same seeds (up to bf16 batch-composition noise).

Previews are saved to results/highacc/previews/<member_tag>/<bench>/<id>__j<first j>.npz with js, P, dino, lat8.

python -m mosaic.highacc.preview pool    --member geneval_nokl --j0 32 --n 32 --tag ha --split all [--shard auto/4]
python -m mosaic.highacc.preview preview --member geneval_nokl --j0 0 --n 32 --split all
python -m mosaic.highacc.preview online  --member geneval_nokl --m 2 --p 6 --ids geneval_0110 --out DIR
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import socket
import sys
import time

import numpy as np

from ..io import append_jsonl, read_jsonl_glob, shard
from ..members import Family, MemberSpec
from ..paths import IMAGES, RESULTS, image_dir, run_dir
from ..seeding import image_seed, initial_noise
from ..compose.splits import prompts_for
from . import select as S

PREVIEW_DIR = os.path.join(RESULTS, "highacc", "previews")
PREVIEW_IMG = os.path.join(IMAGES, "highacc_previews")
DEFAULT_P = (4, 8, 12, 16)


class StopSampling(Exception):
    pass


class Capture:
    """Wraps scheduler.step: records x0-predictions (float32, on GPU) after the steps in P; optional early stop.
    Also counts transformer rows (NFE) by wrapping nothing: NFE = sum over steps of the CFG batch rows."""

    def __init__(self, scheduler, P, stop_after=None):
        self.sch, self.P, self.stop_after = scheduler, sorted(set(P)), stop_after
        self.x0 = {}
        self.inner = None
        self.rows = 0

    def install(self):
        self.inner = self.sch.step
        self.sch.step = self.step

    def remove(self):
        if self.inner is not None:
            self.sch.step = self.inner

    def step(self, model_output, timestep, sample, *a, **k):
        if self.sch.step_index is None:
            self.sch._init_step_index(timestep)
        i = int(self.sch.step_index)
        p = i + 1                                    # previews after p model evaluations
        self.rows += 2 * sample.shape[0]             # CFG: uncond + cond rows per item
        if p in self.P:
            sig = float(self.sch.sigmas[i])
            self.x0[p] = (sample.float() - sig * model_output.float()).detach()
        out = self.inner(model_output, timestep, sample, *a, **k)
        if self.stop_after is not None and p >= self.stop_after:
            raise StopSampling()
        return out


class PreviewEmbedder:
    def __init__(self, fam):
        from ..embed import Embedder
        self.fam = fam
        self.dino = Embedder("dinov2", device=fam.device)

    def decode(self, x0):
        import torch
        vae = self.fam.pipe.vae
        c = vae.config
        with torch.inference_mode():
            z = x0.to(vae.dtype) / c.scaling_factor + c.shift_factor
            img = vae.decode(z, return_dict=False)[0]
        return self.fam.pipe.image_processor.postprocess(img, output_type="pil")

    def __call__(self, x0):
        import torch
        pils = []
        for i in range(0, len(x0), 8):
            pils += self.decode(x0[i:i + 8])
        dino = self.dino(pils)
        lat8 = torch.nn.functional.adaptive_avg_pool2d(x0.float(), 8).flatten(1).cpu().numpy()
        self.last_pils = pils
        return dino.astype(np.float16), lat8.astype(np.float16)


def generate_sd3(fam, prompt, seeds, spec, res, steps, capture: Capture | None = None, callback=None):
    """Mirror of mosaic.members.Family.generate (sd3 branch) with optional capture and step callback.
    Returns PIL images (or None if stopped early)."""
    import torch
    if isinstance(spec, str):
        spec = MemberSpec.parse(spec)
    fam.check_spec(spec)
    cfg = spec.cfg if spec.cfg is not None else fam.cfg["defaults"]["cfg"]
    lat = initial_noise(seeds, fam.latent_shape(res)) * spec.temp
    fam.ctrl.begin(spec, steps, seeds)
    if capture is not None:
        capture.install()
    kw = {}
    if callback is not None:
        kw = dict(callback_on_step_end=callback,
                  callback_on_step_end_tensor_inputs=["latents", "prompt_embeds", "pooled_prompt_embeds"])
    try:
        with torch.inference_mode():
            if isinstance(prompt, (list, tuple)):         # one prompt per image (prompt variants)
                assert len(prompt) == len(seeds)
                pk = dict(prompt=list(prompt), negative_prompt=[""] * len(seeds), num_images_per_prompt=1)
            else:
                pk = dict(prompt=prompt, negative_prompt="", num_images_per_prompt=len(seeds))
            out = fam.pipe(**pk, height=res, width=res,
                           num_inference_steps=steps, guidance_scale=cfg, latents=lat.to(fam.device, fam.dtype),
                           output_type="pil", **kw)
        return out.images
    except StopSampling:
        return None
    finally:
        if capture is not None:
            capture.remove()
        fam.ctrl.end()


def preview_image_path(member_tag, bench, pid, j, p):
    return os.path.join(PREVIEW_IMG, member_tag, bench, pid, f"{j:03d}_p{p}.jpg")


def save_previews(member_tag, bench, pid, js, P, dino, lat8, pils=None):
    """pils: decoded previews in (j, p) row-major order; saved as JPEG (q90) for later feature extraction."""
    if pils is not None:
        os.makedirs(os.path.dirname(preview_image_path(member_tag, bench, pid, 0, 0)), exist_ok=True)
        for t, (j, p) in enumerate([(j, p) for j in js for p in P]):
            pils[t].save(preview_image_path(member_tag, bench, pid, j, p), quality=90)
    d = os.path.join(PREVIEW_DIR, member_tag, bench)
    os.makedirs(d, exist_ok=True)
    np.savez(os.path.join(d, f"{pid}__j{js[0]:03d}.npz"), js=np.array(js), P=np.array(P), dino=dino, lat8=lat8)


def load_previews(member_tag, bench="geneval200"):
    """-> {(id, j): {"dino": (len(P), 768), "lat8": (len(P), 1024), "P": P of that file}}, P of the last file"""
    out, P = {}, None
    for f in sorted(glob.glob(os.path.join(PREVIEW_DIR, member_tag, bench, "*.npz"))):
        z = np.load(f)
        pid = os.path.basename(f).split("__j")[0]
        P = tuple(int(x) for x in z["P"])
        for t, j in enumerate(z["js"]):
            out[(pid, int(j))] = dict(dino=z["dino"][t], lat8=z["lat8"][t], P=P)
    return out, P


def have_previews(member_tag, bench, pid):
    have = set()
    for f in glob.glob(os.path.join(PREVIEW_DIR, member_tag, bench, f"{pid}__j*.npz")):
        have |= {int(j) for j in np.load(f)["js"]}
    return have


def _stack_previews(cap, P):
    return {p: cap.x0[p] for p in P}


def run_pool(args, fam, prompts, spec, P, res, steps, pe):
    bench_dir = args.bench + (f"__{args.tag}" if args.tag else "")
    rd = run_dir(args.family, spec.tag, args.bench, args.tag)
    shard_name = "shard" + (args.shard.replace("/", "of") if args.shard else "0of1")
    done = {(r["id"], r["j"]) for r in read_jsonl_glob(os.path.join(rd, "index", "*.jsonl")) if os.path.exists(r["path"])}
    js_all = list(range(args.j0, args.j0 + args.n))
    for pi, p in enumerate(prompts):
        hp = have_previews(spec.tag, args.bench, p["id"])
        todo = [j for j in js_all if (p["id"], j) not in done or j not in hp]
        idir = os.path.join(image_dir(args.family, spec.tag, args.bench, args.tag), p["id"])
        os.makedirs(idir, exist_ok=True)
        for b0 in range(0, len(todo), args.batch):
            jb = todo[b0:b0 + args.batch]
            seeds = [image_seed(p["id"], j) for j in jb]
            cap = Capture(fam.pipe.scheduler, P)
            t0 = time.time()
            imgs = generate_sd3(fam, p["prompt"], seeds, spec, res, steps, capture=cap)
            dt = time.time() - t0
            x0 = __import__("torch").stack([cap.x0[q] for q in P], 1)        # (B, |P|, C, H, W)
            B = x0.shape[0]
            dino, lat8 = pe(x0.flatten(0, 1))
            save_previews(spec.tag, args.bench, p["id"], jb, P, dino.reshape(B, len(P), -1), lat8.reshape(B, len(P), -1),
                          pils=pe.last_pils)
            rows = []
            for j, s, im in zip(jb, seeds, imgs):
                path = os.path.join(idir, f"{j:03d}.jpg")
                im.save(path, quality=92)
                rows.append(dict(id=p["id"], j=j, seed=s, path=path, member=spec.raw, family=args.family, bench=args.bench,
                                 res=res, steps=steps, sec=dt / len(jb), nfe=cap.rows / len(jb)))
            append_jsonl(os.path.join(rd, "index", shard_name + ".jsonl"), rows)
            if pi < 2:
                print(f"  {p['id']} {spec.raw} j{jb[0]}.. {dt:.1f}s nfe/img={cap.rows / len(jb):.0f}", flush=True)
        if pi % 10 == 0:
            print(f"[pool] {pi + 1}/{len(prompts)} prompts", flush=True)


def run_preview(args, fam, prompts, spec, P, res, steps, pe):
    js_all = list(range(args.j0, args.j0 + args.n))
    for pi, p in enumerate(prompts):
        hp = have_previews(spec.tag, args.bench, p["id"])
        if all(j in hp for j in js_all):
            continue
        for b0 in range(0, len(js_all), args.batch):        # fixed j-aligned batches (as mosaic.sample)
            jb = js_all[b0:b0 + args.batch]
            if all(j in hp for j in jb):
                continue
            seeds = [image_seed(p["id"], j) for j in jb]
            cap = Capture(fam.pipe.scheduler, P, stop_after=max(P))
            t0 = time.time()
            generate_sd3(fam, p["prompt"], seeds, spec, res, steps, capture=cap)
            x0 = __import__("torch").stack([cap.x0[q] for q in P], 1)
            B = x0.shape[0]
            dino, lat8 = pe(x0.flatten(0, 1))
            save_previews(spec.tag, args.bench, p["id"], jb, P, dino.reshape(B, len(P), -1), lat8.reshape(B, len(P), -1),
                          pils=pe.last_pils)
            if pi < 2:
                print(f"  {p['id']} preview j{jb[0]}.. {time.time() - t0:.1f}s nfe/img={cap.rows / len(jb):.0f}", flush=True)
        if pi % 10 == 0:
            print(f"[preview] {pi + 1}/{len(prompts)} prompts", flush=True)


def preview_features(pe, x0, feat, meta=None, judge=None, with_soft=False):
    """Selection features of a batch of previews: dino / lat8 (cosine) or owl (OWLv2 + SigLIP layout-colour, Euclidean).
    with_soft: also return the OWLv2/SigLIP soft verdict of each preview (quality term; owl only, else None)."""
    dino, lat8 = pe(x0)
    if feat in ("dino", "lat8"):
        E = (dino if feat == "dino" else lat8).astype(np.float64)
        return (E, None) if with_soft else E
    res = judge.score(pe.last_pils, meta)
    E = np.stack([S.layout_feature(meta, r["top"], r.get("colp")) for r in res])
    return (E, np.array([float(r["soft"]) for r in res])) if with_soft else E


def online_select(fam, prompt, pid, spec, m, p, res, steps, pe, feat="dino", method="fps", k_max=16, meta=None, judge=None,
                  qw=0.0, prior_js=None):
    """The deployable sampler. Returns dict(js=chosen image indices in grid order, images, nfe).
    prior_js: extend an existing grid whose first len(prior_js) slots (complete blocks) were chosen earlier: their preview
    features are recomputed (p steps, counted in nfe_prior, not in nfe) and only the later blocks are sampled."""
    import torch
    chosen_js, chosen_emb, images, nfe = [], [], [], 0
    nfe_prior, b0 = 0, 0
    if prior_js:
        cap0 = Capture(fam.pipe.scheduler, [p], stop_after=p)
        generate_sd3(fam, prompt, [image_seed(pid, j) for j in prior_js], spec, res, steps, capture=cap0)
        nfe_prior = cap0.rows
        E0 = preview_features(pe, cap0.x0[p], feat, meta, judge)
        chosen_js, chosen_emb = list(prior_js), [E0[i] for i in range(len(prior_js))]
        b0 = S.block_of(len(prior_js))
    for b, cand_js in enumerate(S.online_candidates(m, k_max)):
        if b < b0:
            continue
        n_pick = S.BLOCKS[b]
        seeds = [image_seed(pid, j) for j in cand_js]
        cap = Capture(fam.pipe.scheduler, [p])
        state = {}

        def cb(pipe, i, t, kwargs):
            if i + 1 != p or len(cand_js) == n_pick:
                return {}
            E, soft = preview_features(pe, cap.x0[p], feat, meta, judge, with_soft=True)
            ref = np.stack(chosen_emb) if chosen_emb else None
            if feat == "owl":   # same objective as mosaic.highacc.sim (greedy: qw * soft + 1.0 * min distance)
                loc = S.fps_euclid(E, n_pick, ref, score=(qw * soft if qw > 0 else None), beta=1.0)
            elif method == "fps":
                loc = S.fps_pick(E, n_pick, ref)
            else:
                loc = S.dpp_pick(E, n_pick, ref)
            state["loc"], state["E"] = loc, E
            keep = torch.tensor(loc, device=kwargs["latents"].device)
            Bn = len(cand_js)
            rows = torch.cat([keep, keep + Bn])      # [uncond; cond] halves of the CFG batch
            return dict(latents=kwargs["latents"].index_select(0, keep),
                        prompt_embeds=kwargs["prompt_embeds"].index_select(0, rows),
                        pooled_prompt_embeds=kwargs["pooled_prompt_embeds"].index_select(0, rows))

        imgs = generate_sd3(fam, prompt, seeds, spec, res, steps, capture=cap, callback=cb)
        nfe += cap.rows
        if "loc" in state:
            loc = state["loc"]
            chosen_js += [cand_js[i] for i in loc]
            chosen_emb += [state["E"][i] for i in loc]
        else:                                        # m = 1: every candidate is kept (plain sampling)
            loc = list(range(len(cand_js)))
            E = preview_features(pe, cap.x0[p], feat, meta, judge)
            chosen_js += list(cand_js)
            chosen_emb += [E[i] for i in loc]
        images += imgs
    return dict(js=chosen_js, images=images, nfe=nfe, nfe_prior=nfe_prior, first_new_slot=len(prior_js or []))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["pool", "preview", "online"])
    ap.add_argument("--family", default="sd35m")
    ap.add_argument("--member", required=True)
    ap.add_argument("--bench", default="geneval200")
    ap.add_argument("--split", default="all", choices=["dev", "test", "all"])
    ap.add_argument("--ids", default="")
    ap.add_argument("--n_prompts", type=int, default=0)
    ap.add_argument("--j0", type=int, default=0)
    ap.add_argument("--n", type=int, default=32)
    ap.add_argument("--tag", default="")
    ap.add_argument("--shard", default=None)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--P", default=",".join(map(str, DEFAULT_P)))
    ap.add_argument("--m", type=int, default=2)
    ap.add_argument("--p", type=int, default=6)
    ap.add_argument("--feat", default="dino")
    ap.add_argument("--qw", type=float, default=0.0, help="online: weight of the preview filter verdict (owl only)")
    ap.add_argument("--k_max", type=int, default=16, help="online: number of grid slots (block boundary 4/8/16)")
    ap.add_argument("--extend", action="store_true", help="online: extend existing --write_tag grids (complete blocks) up to --k_max")
    ap.add_argument("--write_tag", default="", help="online: also write the grid in the standard mosaic layout under this member tag")
    ap.add_argument("--out", default="")
    ap.add_argument("--done_marker", default="", help="write this file when every prompt of the split is complete")
    args = ap.parse_args(argv)
    spec = MemberSpec.parse(args.member)
    prompts = prompts_for(args.split, args.bench)
    if args.ids:
        want = args.ids.split(",")
        prompts = [p for p in prompts if p["id"] in want]
    if args.n_prompts:
        prompts = prompts[:args.n_prompts]
    allp = list(prompts)
    if args.shard and args.shard.startswith("auto/"):
        args.shard = f"{int(os.environ['SLURM_ARRAY_TASK_ID'])}/{args.shard.split('/')[1]}"
    prompts = shard(prompts, args.shard)
    loras = [spec.sharp] if spec.sharp else []
    fam = Family(args.family, loras=loras)
    d = fam.cfg["defaults"]
    res, steps = d["res"], d["steps"]
    P = tuple(int(x) for x in args.P.split(","))
    pe = PreviewEmbedder(fam)
    print(f"[highacc.preview] {args.mode} member={spec.raw} prompts={len(prompts)} j={args.j0}..{args.j0 + args.n - 1} P={P} "
          f"host={socket.gethostname()} load={fam.load_seconds:.0f}s", flush=True)
    if args.mode == "pool":
        run_pool(args, fam, prompts, spec, P, res, steps, pe)
    elif args.mode == "preview":
        run_preview(args, fam, prompts, spec, P, res, steps, pe)
    else:
        out = args.out or os.path.join(RESULTS, "highacc", "online", spec.tag)
        os.makedirs(out, exist_ok=True)
        judge = None
        if args.feat == "owl":
            from .verifier_owl import OwlSiglipJudge
            judge = OwlSiglipJudge(fam.device)
        for p in prompts:
            t0 = time.time()
            prior = None
            if args.write_tag:
                rd = run_dir(args.family, args.write_tag, args.bench, args.tag)
                have = {}
                for r_ in read_jsonl_glob(os.path.join(rd, "index", "*.jsonl")):
                    if r_["id"] == p["id"]:
                        have[r_["j"]] = r_
                if len(have) >= args.k_max:
                    continue
                if have and not args.extend:
                    continue
                if have:
                    prior = [have[s_]["cand_j"] for s_ in range(len(have))]
            r = online_select(fam, p["prompt"], p["id"], spec, args.m, args.p, res, steps, pe, feat=args.feat, meta=p, judge=judge,
                              k_max=args.k_max, qw=args.qw, prior_js=prior)
            dt = time.time() - t0
            d = os.path.join(out, f"m{args.m}_p{args.p}_{args.feat}_qw{args.qw}", p["id"])
            os.makedirs(d, exist_ok=True)
            f0 = r["first_new_slot"]
            for slot, (j, im) in enumerate(zip(r["js"][f0:], r["images"]), start=f0):
                im.save(os.path.join(d, f"slot{slot:02d}_j{j:03d}.png"))
            expect = sum(S.nfe_grid(b, args.m, args.p, steps) for b in S.BLOCKS[S.block_of(f0) if f0 else 0:S.block_of(args.k_max)])
            if args.write_tag:
                idir = os.path.join(image_dir(args.family, args.write_tag, args.bench, args.tag), p["id"])
                os.makedirs(idir, exist_ok=True)
                rows = []
                for slot, (j, im) in enumerate(zip(r["js"][f0:], r["images"]), start=f0):
                    path = os.path.join(idir, f"{slot:03d}.jpg")
                    im.save(path, quality=92)
                    rows.append(dict(id=p["id"], j=slot, cand_j=int(j), seed=image_seed(p["id"], j), path=path, member=args.write_tag,
                                     family=args.family, bench=args.bench, res=res, steps=steps, nfe_grid=r["nfe"],
                                     nfe_expected=expect, nfe_prior_recompute=r["nfe_prior"], extended_from_slot=f0, online=dict(m=args.m, p=args.p, feat=args.feat, qw=args.qw, base=spec.raw)))
                append_jsonl(os.path.join(run_dir(args.family, args.write_tag, args.bench, args.tag), "index",
                                          (("shard" + args.shard.replace("/", "of")) if args.shard else "shard0of1") + ".jsonl"), rows)
            json.dump(dict(id=p["id"], js=r["js"], nfe=r["nfe"], nfe_expected=expect, nfe_prior=r["nfe_prior"], first_new_slot=f0, sec=dt),
                      open(os.path.join(d, f"online_from{f0}.json"), "w"))
            print(f"  online {p['id']} m={args.m} p={args.p}: js={r['js']} nfe={r['nfe']} (expected {expect}) {dt:.1f}s", flush=True)
    if args.done_marker and args.mode in ("pool", "preview"):
        js_all = range(args.j0, args.j0 + args.n)
        rd = run_dir(args.family, spec.tag, args.bench, args.tag)
        have_img = {(r["id"], r["j"]) for r in read_jsonl_glob(os.path.join(rd, "index", "*.jsonl")) if os.path.exists(r["path"])}
        missing = 0
        for p in allp:
            hp = have_previews(spec.tag, args.bench, p["id"])
            missing += sum(1 for j in js_all if j not in hp or (args.mode == "pool" and (p["id"], j) not in have_img))
        if missing == 0:
            os.makedirs(os.path.dirname(os.path.abspath(args.done_marker)), exist_ok=True)
            with open(args.done_marker, "w") as f:
                f.write(json.dumps(dict(mode=args.mode, member=spec.raw, j0=args.j0, n=args.n, tag=args.tag, time=time.ctime())) + "\n")
            print(f"[highacc.preview] complete -> {args.done_marker}", flush=True)
        else:
            print(f"[highacc.preview] {missing} (prompt, j) still missing over the split", flush=True)
    print("[highacc.preview] DONE", flush=True)


if __name__ == "__main__":
    sys.exit(main())
