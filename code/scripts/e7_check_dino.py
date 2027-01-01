"""E7: trainer-side DINOv2 (flowgrpo env, transformers 4.40, JPEG q92 round trip) vs stored pool embeddings
(mosaic env mosaic.embed). Prints cosine agreement on 32 pool images; exit 1 if min cos < 0.98."""
import os
import sys

import numpy as np
import torch

_ROOT = os.environ.get("MOSAIC_ROOT", os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
sys.path.insert(0, os.path.join(_ROOT, "code", "third_party", "flow_grpo"))
sys.path.insert(0, os.path.join(_ROOT, "code"))
from flow_grpo import mosaic_e7 as e7  # noqa: E402
from mosaic.io import read_jsonl_glob  # noqa: E402
from PIL import Image  # noqa: E402

d = os.path.join(_ROOT, "results", "sd35m", e7.POOL_MEMBER, "e7train512")
z = np.load(os.path.join(d, "emb_dinov2.npz"))
ref = {(str(i), int(j)): e.astype(np.float32) for i, j, e in zip(z["ids"], z["js"], z["emb"])}
idx = {(r["id"], r["j"]): r["path"] for r in read_jsonl_glob(os.path.join(d, "index", "*.jsonl"))}
keys = sorted(k for k in ref if k in idx)[:32]
arr = np.stack([np.array(Image.open(idx[k]).convert("RGB")) for k in keys])
dino = e7.Dino("cuda" if torch.cuda.is_available() else "cpu")
emb = dino(arr)
cos = np.array([float(emb[i] @ ref[k] / np.linalg.norm(ref[k])) for i, k in enumerate(keys)])
pool, st = e7.load_pool()
print(f"[e7-dino] n={len(keys)} cos mean={cos.mean():.4f} min={cos.min():.4f}; pool {st}; prompts with correct pool images {len(pool)}")
sys.exit(0 if cos.min() >= 0.98 else 1)
