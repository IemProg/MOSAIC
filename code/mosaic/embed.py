"""Image embeddings for mode clustering / novelty (mosaic env).

python -m mosaic.embed --family sd35m --members base,geneval_kl --bench geneval200 [--models dinov2,clip]

Writes results/<family>/<member>/<bench>/emb_<model>.npz with arrays ids (str), js (int), emb (float16,
L2-normalised). Resume: recomputes only missing (id, j) and rewrites the file.
  dinov2 : facebook/dinov2-base CLS token (768-d)
  clip   : openai/clip-vit-large-patch14 image embeds (768-d)
"""
from __future__ import annotations

import argparse
import os

import numpy as np

from .io import read_jsonl_glob
from .paths import run_dir
from .tags import member_tag

MODELS = {"dinov2": "facebook/dinov2-base", "clip": "openai/clip-vit-large-patch14"}


class Embedder:
    def __init__(self, name, device="cuda"):
        import torch
        from transformers import AutoImageProcessor, AutoModel, CLIPModel
        self.name, self.device = name, device
        repo = MODELS[name]
        self.proc = AutoImageProcessor.from_pretrained(repo)
        if name == "clip":
            self.model = CLIPModel.from_pretrained(repo, torch_dtype=torch.float16).to(device).eval()
        else:
            self.model = AutoModel.from_pretrained(repo, torch_dtype=torch.float16).to(device).eval()

    def __call__(self, pils):
        import torch
        x = self.proc(images=pils, return_tensors="pt")["pixel_values"].to(self.device, torch.float16)
        with torch.no_grad():
            if self.name == "clip":
                f = self.model.get_image_features(pixel_values=x)
                if not torch.is_tensor(f):
                    f = f.pooler_output if getattr(f, "pooler_output", None) is not None else f[0]
            else:
                f = self.model(pixel_values=x).last_hidden_state[:, 0]
        f = f.float()
        return (f / f.norm(dim=-1, keepdim=True)).cpu().numpy()


def load_emb(family, member, bench, model="dinov2", tag=""):
    p = os.path.join(run_dir(family, member_tag(member), bench, tag), f"emb_{model}.npz")
    if not os.path.exists(p):
        return None
    z = np.load(p, allow_pickle=False)
    return {(str(i), int(j)): e for i, j, e in zip(z["ids"], z["js"], z["emb"].astype(np.float32))}


def main(argv=None):
    from PIL import Image
    ap = argparse.ArgumentParser()
    ap.add_argument("--family", required=True)
    ap.add_argument("--members", required=True)
    ap.add_argument("--bench", required=True)
    ap.add_argument("--tag", default="")
    ap.add_argument("--models", default="dinov2,clip")
    ap.add_argument("--batch", type=int, default=64)
    args = ap.parse_args(argv)
    sep = ";" if ";" in args.members else ","
    for mname in args.models.split(","):
        emb = Embedder(mname)
        for m in args.members.split(sep):
            rd = run_dir(args.family, member_tag(m), args.bench, args.tag)
            idx = read_jsonl_glob(os.path.join(rd, "index", "*.jsonl"))
            outp = os.path.join(rd, f"emb_{mname}.npz")
            have = {}
            if os.path.exists(outp):
                z = np.load(outp)
                have = {(str(i), int(j)): e for i, j, e in zip(z["ids"], z["js"], z["emb"])}
            todo = {}
            for r in idx:
                if (r["id"], r["j"]) not in have:
                    todo[(r["id"], r["j"])] = r["path"]
            keys = list(todo)
            print(f"[embed] {mname} {m}: {len(have)} cached, {len(keys)} to embed", flush=True)
            for b0 in range(0, len(keys), args.batch):
                kb = keys[b0: b0 + args.batch]
                E = emb([Image.open(todo[k]).convert("RGB") for k in kb])
                for k, e in zip(kb, E):
                    have[k] = e.astype(np.float16)
            if keys:
                ks = sorted(have)
                np.savez(outp, ids=np.array([k[0] for k in ks]), js=np.array([k[1] for k in ks]),
                         emb=np.stack([have[k] for k in ks]).astype(np.float16))
    print("[embed] DONE", flush=True)


if __name__ == "__main__":
    main()
