"""Image-quality / preference scores (run in the `geneval` env: transformers 4.46 for ImageReward).

python -m mosaic.score_quality --family sd35m --members base,geneval_kl --bench geneval200 [--models pickscore,imagereward,hpsv21]

Writes results/<family>/<member>/<bench>/scores_quality.jsonl rows {id, j, pickscore, imagereward, hpsv21}.
Used for (i) grid quality per k and (ii) the best-of-N baseline (select by reward).
  pickscore   : yuvalkirstain/PickScore_v1 (processor laion/CLIP-ViT-H-14-laion2B-s32B-b79K), logit_scale * cos
  imagereward : THUDM/ImageReward (ImageReward.pt + med_config.json)
  hpsv21      : xswu/HPSv2 HPS_v2.1_compressed.pt on open_clip ViT-H-14, cosine * 100
"""
from __future__ import annotations

import argparse
import glob
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from mosaic.io import append_jsonl, load_prompts, read_jsonl, read_jsonl_glob  # noqa: E402
from mosaic.paths import run_dir  # noqa: E402
from mosaic.tags import member_tag  # noqa: E402

HUB = os.path.expanduser("~/.cache/huggingface/hub")


def _snap(repo, fname):
    hits = glob.glob(os.path.join(HUB, "models--" + repo.replace("/", "--"), "snapshots", "*", fname))
    if not hits:
        raise FileNotFoundError(f"{repo}/{fname} not in HF cache (run code/scripts/download_models.sh scorers)")
    return hits[0]


class PickScore:
    def __init__(self, device="cuda"):
        import torch
        from transformers import AutoModel, AutoProcessor
        self.torch, self.device = torch, device
        self.proc = AutoProcessor.from_pretrained("laion/CLIP-ViT-H-14-laion2B-s32B-b79K")
        self.model = AutoModel.from_pretrained("yuvalkirstain/PickScore_v1").eval().to(device).half()

    def __call__(self, prompt, pils):
        t = self.torch
        im = self.proc(images=pils, return_tensors="pt")["pixel_values"].to(self.device).half()
        tx = self.proc(text=[prompt], padding=True, truncation=True, max_length=77, return_tensors="pt").to(self.device)
        with t.no_grad():
            ie = self.model.get_image_features(pixel_values=im); ie = ie / ie.norm(dim=-1, keepdim=True)
            te = self.model.get_text_features(**tx); te = te / te.norm(dim=-1, keepdim=True)
            s = self.model.logit_scale.exp() * (ie @ te.T)[:, 0]
        return s.float().cpu().tolist()


class ImageRewardScorer:
    def __init__(self, device="cuda"):
        import ImageReward as RM
        f = _snap("THUDM/ImageReward", "ImageReward.pt")
        self.m = RM.load(f, med_config=os.path.join(os.path.dirname(f), "med_config.json"), device=device)

    def __call__(self, prompt, pils):
        s = self.m.score(prompt, pils)
        return s if isinstance(s, list) else [s]


class HPSv21:
    def __init__(self, device="cuda"):
        import open_clip
        import torch
        self.torch, self.device = torch, device
        self.model, _, self.pre = open_clip.create_model_and_transforms("ViT-H-14", pretrained=None, precision="amp",
                                                                        device=device)
        ck = torch.load(_snap("xswu/HPSv2", "HPS_v2.1_compressed.pt"), map_location="cpu")
        self.model.load_state_dict(ck["state_dict"])
        self.model.eval()
        self.tok = open_clip.get_tokenizer("ViT-H-14")

    def __call__(self, prompt, pils):
        t = self.torch
        x = t.stack([self.pre(p) for p in pils]).to(self.device)
        tx = self.tok([prompt]).to(self.device)
        with t.no_grad(), t.cuda.amp.autocast():
            ie = self.model.encode_image(x, normalize=True)
            te = self.model.encode_text(tx, normalize=True)
            s = (ie @ te.T)[:, 0] * 100
        return s.float().cpu().tolist()


SCORERS = {"pickscore": PickScore, "imagereward": ImageRewardScorer, "hpsv21": HPSv21}


def main(argv=None):
    from PIL import Image
    ap = argparse.ArgumentParser()
    ap.add_argument("--family", required=True)
    ap.add_argument("--members", required=True)
    ap.add_argument("--bench", required=True)
    ap.add_argument("--tag", default="")
    ap.add_argument("--models", default="pickscore,imagereward,hpsv21")
    args = ap.parse_args(argv)
    prompts = {p["id"]: p["prompt"] for p in load_prompts(args.bench)}
    models = {m: SCORERS[m]() for m in args.models.split(",")}
    sep = ";" if ";" in args.members else ","
    for m in args.members.split(sep):
        rd = run_dir(args.family, member_tag(m), args.bench, args.tag)
        idx = read_jsonl_glob(os.path.join(rd, "index", "*.jsonl"))
        outp = os.path.join(rd, "scores_quality.jsonl")
        done = {(r["id"], r["j"]) for r in read_jsonl(outp)} if os.path.exists(outp) else set()
        by_prompt = {}
        for r in idx:
            if (r["id"], r["j"]) not in done:
                by_prompt.setdefault(r["id"], {})[r["j"]] = r["path"]
        print(f"[quality] {m}: {sum(len(v) for v in by_prompt.values())} to score", flush=True)
        for pid, jp in by_prompt.items():
            js = sorted(jp)
            pils = [Image.open(jp[j]).convert("RGB") for j in js]
            res = {name: sc(prompts[pid], pils) for name, sc in models.items()}
            append_jsonl(outp, [dict(id=pid, j=j, **{k: float(v[i]) for k, v in res.items()}) for i, j in enumerate(js)])
    print("[quality] DONE", flush=True)


if __name__ == "__main__":
    main()
