"""Extra image embeddings for standard diversity metrics (WS M, R4-ii). mosaic env, 1 GPU.

  inception : torchvision Inception-v3 (IMAGENET1K_V1) pool3 features (2048-d), 299 px, L2-normalised (Vendi
              "Inception kernel" as in Friedman & Dieng 2023)
  dreamsim  : DreamSim ensemble (dino_vitb16 + clip_vitb16 + open_clip_vitb32, v0.2.1) embedding (1792-d),
              L2-normalised; DreamSim distance = 1 - cosine of these embeddings (as in dreamsim.model)
  cliptext  : CLIP ViT-L/14 text embeddings of the prompts (for Scendi / conditional Vendi), one file per bench
Outputs results/metrics/emb/<family>/<member>/<bench>/emb_<model>.npz (ids, js, emb float16) — same format as
mosaic.embed; resume: recomputes only missing (id, j).
DreamSim is imported from the private target dir $MOSAIC_DATA/ext/pylibs_m (pip --no-deps; deps already in env);
weights in $MOSAIC_DATA/weights/dreamsim.

python -m mosaic.metrics.embed_extra --family sd35m --bench geneval200 --members base,geneval_kl,geneval_nokl \
       --models inception,dreamsim,cliptext [--limit_prompts 1]
"""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np

from ..io import load_prompts, read_jsonl_glob
from ..paths import DATA, RESULTS, run_dir
from ..tags import member_tag

sys.path.insert(0, os.path.join(DATA, "ext", "pylibs_m"))
DS_CACHE = os.path.join(DATA, "weights", "dreamsim")


def emb_path(family, member, bench, model):
    return os.path.join(RESULTS, "metrics", "emb", family, member_tag(member), bench, f"emb_{model}.npz")


def load_emb_m(family, member, bench, model):
    p = emb_path(family, member, bench, model)
    if not os.path.exists(p):
        return None
    z = np.load(p)
    return {(str(i), int(j)): e for i, j, e in zip(z["ids"], z["js"], z["emb"].astype(np.float32))}


class Inception:
    def __init__(self, device="cuda"):
        import torch
        import torchvision
        from torchvision import transforms as T
        self.t = torch
        m = torchvision.models.inception_v3(weights=torchvision.models.Inception_V3_Weights.IMAGENET1K_V1)
        m.fc = torch.nn.Identity()
        self.m = m.to(device).eval()
        self.tf = T.Compose([T.Resize((299, 299)), T.ToTensor(), T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])
        self.device = device

    def __call__(self, pils):
        x = self.t.stack([self.tf(p) for p in pils]).to(self.device)
        with self.t.no_grad():
            f = self.m(x).float()
        return (f / f.norm(dim=-1, keepdim=True)).cpu().numpy()


class DreamSim:
    def __init__(self, device="cuda"):
        import torch
        from dreamsim import dreamsim
        self.t = torch
        self.m, self.pre = dreamsim(pretrained=True, device=device, cache_dir=DS_CACHE)
        self.device = device

    def __call__(self, pils):
        x = self.t.cat([self.pre(p) for p in pils]).to(self.device)
        with self.t.no_grad():
            f = self.m.embed(x).float()
        return (f / f.norm(dim=-1, keepdim=True)).cpu().numpy()


def clip_text(bench, device="cuda"):
    import torch
    from transformers import CLIPModel, CLIPTokenizer
    repo = "openai/clip-vit-large-patch14"
    tok = CLIPTokenizer.from_pretrained(repo)
    m = CLIPModel.from_pretrained(repo).to(device).eval()
    P = load_prompts(bench)
    out = []
    for s in range(0, len(P), 64):
        b = tok([p["prompt"] for p in P[s:s + 64]], padding=True, truncation=True, return_tensors="pt").to(device)
        with torch.no_grad():
            f = m.get_text_features(**b)
            if not torch.is_tensor(f):
                f = f.pooler_output if getattr(f, "pooler_output", None) is not None else f[0]
        f = f.float()
        out.append((f / f.norm(dim=-1, keepdim=True)).cpu().numpy())
    p = os.path.join(RESULTS, "metrics", "emb", f"cliptext_{bench}.npz")
    os.makedirs(os.path.dirname(p), exist_ok=True)
    np.savez(p, ids=np.array([q["id"] for q in P]), emb=np.concatenate(out).astype(np.float16))
    print(f"[emb] cliptext {bench}: {len(P)}")


def main(argv=None):
    from PIL import Image
    ap = argparse.ArgumentParser()
    ap.add_argument("--family", default="sd35m")
    ap.add_argument("--bench", default="geneval200")
    ap.add_argument("--members", required=True)
    ap.add_argument("--models", default="inception,dreamsim,cliptext")
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--limit_prompts", type=int, default=0)
    args = ap.parse_args(argv)
    sep = ";" if ";" in args.members else ","
    for name in args.models.split(","):
        if name == "cliptext":
            clip_text(args.bench); continue
        E = {"inception": Inception, "dreamsim": DreamSim}[name]()
        for m in args.members.split(sep):
            idx = read_jsonl_glob(os.path.join(run_dir(args.family, member_tag(m), args.bench), "index", "*.jsonl"))
            idx = sorted({(r["id"], r["j"]): r for r in idx}.values(), key=lambda r: (r["id"], r["j"]))
            if args.limit_prompts:
                keep = sorted({r["id"] for r in idx})[:args.limit_prompts]
                idx = [r for r in idx if r["id"] in keep]
            outp = emb_path(args.family, m, args.bench, name)
            have = load_emb_m(args.family, m, args.bench, name) or {}
            todo = [r for r in idx if (r["id"], r["j"]) not in have]
            print(f"[emb] {name} {m}: {len(todo)} to embed", flush=True)
            for s in range(0, len(todo), args.batch):
                ch = todo[s:s + args.batch]
                f = E([Image.open(r["path"]).convert("RGB") for r in ch])
                for r, e in zip(ch, f):
                    have[(r["id"], r["j"])] = e
                if (s // args.batch) % 50 == 49 or s + args.batch >= len(todo):
                    os.makedirs(os.path.dirname(outp), exist_ok=True)
                    ks = sorted(have)
                    tmp = outp + ".tmp.npz"
                    np.savez(tmp, ids=np.array([k[0] for k in ks]), js=np.array([k[1] for k in ks]),
                             emb=np.stack([have[k] for k in ks]).astype(np.float16))
                    os.replace(tmp, outp)
        del E
    print("[emb] DONE", flush=True)


if __name__ == "__main__":
    main()
