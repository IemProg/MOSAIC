"""E7 reward pool with the TRAINING sampler (fix I3): the frozen no-KL GenEval LoRA sampled exactly like the complement's
training images (Flow-GRPO SDE sampler: 10 steps, noise 0.7, CFG 4.5, 512 px, fp32 transformer + PEFT LoRA, as in
train_sd3_e7.py), 16 images x the 512 E7 training prompts, seeds image_seed(id, j). flowgrpo env, 1 GPU.

python code/scripts/e7_pool_sde.py --shard i/4
-> images  $MOSAIC_DATA/images/sd35m/e7pool_sde10/e7train512/<id>/<j>.jpg (q92)
   index   results/sd35m/e7pool_sde10/e7train512/index/shard<i>of4.jsonl (mosaic format, so score_geneval / embed apply)
"""
import argparse
import glob
import json
import os
import sys
import time

import torch

_ROOT = os.environ.get("MOSAIC_ROOT", os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
sys.path.insert(0, os.path.join(_ROOT, "code", "third_party", "flow_grpo"))
sys.path.insert(0, os.path.join(_ROOT, "code"))
from flow_grpo.diffusers_patch.sd3_pipeline_with_logprob import pipeline_with_logprob  # noqa: E402
from flow_grpo.diffusers_patch.train_dreambooth_lora_sd3 import encode_prompt  # noqa: E402
from mosaic.io import append_jsonl, read_jsonl, read_jsonl_glob, shard  # noqa: E402
from mosaic.paths import image_dir, run_dir  # noqa: E402
from mosaic.seeding import image_seed  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--shard", required=True)
ap.add_argument("--n", type=int, default=16)
ap.add_argument("--batch", type=int, default=8)
a = ap.parse_args()
MEMBER, BENCH = "e7pool_sde10", "e7train512"
prompts = shard(read_jsonl(os.path.join(_ROOT, "results", "e7", "e7train512.jsonl")), a.shard)
from diffusers import StableDiffusion3Pipeline  # noqa: E402
from peft import PeftModel  # noqa: E402

dev = "cuda"
pipe = StableDiffusion3Pipeline.from_pretrained("stabilityai/stable-diffusion-3.5-medium")
pipe.vae.to(dev, dtype=torch.float32)
for te in (pipe.text_encoder, pipe.text_encoder_2, pipe.text_encoder_3):
    te.to(dev, dtype=torch.float16)
lora = sorted(glob.glob(os.path.expanduser("~/.cache/huggingface/hub/models--jieliu--SD3.5M-FlowGRPO-GenEval-without-KL/snapshots/*")))[0]
pipe.transformer = PeftModel.from_pretrained(pipe.transformer, lora).to(dev)
pipe.transformer.eval()
pipe.set_progress_bar_config(disable=True)
tes = [pipe.text_encoder, pipe.text_encoder_2, pipe.text_encoder_3]
toks = [pipe.tokenizer, pipe.tokenizer_2, pipe.tokenizer_3]
neg, neg_pooled = encode_prompt(tes, toks, [""], 128)
idx_path = os.path.join(run_dir("sd35m", MEMBER, BENCH), "index", "shard" + a.shard.replace("/", "of") + ".jsonl")
done = {(r["id"], r["j"]) for r in read_jsonl_glob(os.path.join(run_dir("sd35m", MEMBER, BENCH), "index", "*.jsonl"))}
print(f"[e7-sde-pool] {len(prompts)} prompts, lora {lora}, done {len(done)}", flush=True)
t0 = time.time()
for pi, p in enumerate(prompts):
    js = [j for j in range(a.n) if (p["id"], j) not in done]
    if not js:
        continue
    idir = os.path.join(image_dir("sd35m", MEMBER, BENCH), p["id"])
    os.makedirs(idir, exist_ok=True)
    for b0 in range(0, len(js), a.batch):
        jb = js[b0:b0 + a.batch]
        pe, pp = encode_prompt(tes, toks, [p["prompt"]] * len(jb), 128)
        gens = [torch.Generator().manual_seed(image_seed(p["id"], j)) for j in jb]
        # train_sd3_e7.py runs under accelerate's fp16 autocast (mixed_precision fp16, fp32 weights): same here
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
            imgs, _, _ = pipeline_with_logprob(pipe, prompt_embeds=pe.to(dev), pooled_prompt_embeds=pp.to(dev),
                                               negative_prompt_embeds=neg.repeat(len(jb), 1, 1).to(dev),
                                               negative_pooled_prompt_embeds=neg_pooled.repeat(len(jb), 1).to(dev),
                                               num_inference_steps=10, guidance_scale=4.5, output_type="pt",
                                               height=512, width=512, noise_level=0.7, generator=gens)
        rows = []
        from PIL import Image
        for j, im in zip(jb, imgs):
            arr = (im.float().clamp(0, 1) * 255).round().to(torch.uint8).permute(1, 2, 0).cpu().numpy()
            path = os.path.join(idir, f"{j:03d}.jpg")
            Image.fromarray(arr).save(path, quality=92)
            rows.append(dict(id=p["id"], j=j, seed=image_seed(p["id"], j), path=path, member=MEMBER, family="sd35m",
                             bench=BENCH, res=512, steps=10, sampler="flowgrpo_sde_noise0.7_cfg4.5"))
        append_jsonl(idx_path, rows)
    if pi % 16 == 0:
        print(f"[e7-sde-pool] {pi + 1}/{len(prompts)} prompts {(time.time() - t0) / 60:.1f} min", flush=True)
print("E7_SDE_POOL_SHARD_DONE", a.shard)
