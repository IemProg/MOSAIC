"""E7 portfolio-aware complement training (patch #6, revised after the V review): reward = unbiased leave-one-out
marginal coverage gain of a complement image (results/e7/THEORY.md E1, E2(iii)).

A new adapter Gamma (the "complement") is trained on the base (theta + Gamma) or on the corridor point
(theta + 0.5 Delta + Gamma, Delta = released tuned LoRA, merged and frozen). The tuned model is never changed.

Per prompt group (G = 16 complement images, one sampling batch), with a cached pool of N = 16 tuned images per prompt
(DINOv2 embeddings + GenEval correctness; sampled with the TRAINING sampler, see results/e7/DECISION.md amendment):
  n_i  = number of CORRECT pool images within DINOv2 cosine distance tau of image i (tau = 0.16 = tau_train, results/e7/pool/tau_calib.md:
                                          granularity of the evaluation modes on the tuned pool; 0.34 covers 99.9%)
  W_i  = C(N - n_i, rho) / C(N, rho)      probability that rho random tuned images all miss i's mode (UMVUE of F_L^rho, E1(ii));
                                          rho = E7_RHO (default 4 = tuned images in a k = 8 grid split 4 + 4)
  d_i  = number of OTHER correct group images in i's mode (group mode = average-linkage cluster of the correct group images at tau)
  B_i  = C(G - 1 - d_i, c - 1) / C(G - 1, c - 1)   leave-one-out block credit for c = E7_C complement images per grid (default 4),
                                          so the summed score-function gradient is grad B^c / c exactly (E2(iii)); c = 1 -> B = 1
  r_i  = 1[correct_i] * (W_i * B_i + eps)  eps = E7_EPS (default 0.1) for EVERY correct image (Lagrangian accuracy term,
                                          Prop. S6(ii)); monotone in novelty: a correct image never earns less for being newer
Training modes (DINOv2) are deliberately NOT the evaluation modes (detector layout x colour, protocol v1).
"""
from __future__ import annotations

import io
import json
import os
import sys

import numpy as np
import torch

_ROOT = os.environ.get("MOSAIC_ROOT", os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", "..")))
_MOSAIC = os.path.join(_ROOT, "code")
if _MOSAIC not in sys.path:
    sys.path.insert(0, _MOSAIC)

TAU = float(os.environ.get("E7_TAU", 0.16))   # tau_train, calibrated on the tuned SDE pool (results/e7/pool/tau_calib.md)
EPS = float(os.environ.get("E7_EPS", 0.1))
RHO = int(os.environ.get("E7_RHO", 4))
CBLK = int(os.environ.get("E7_C", 4))
POOL_MEMBER = os.environ.get("E7_POOL_MEMBER", "e7pool_sde10")


def _groups(keys):
    g = {}
    for i, k in enumerate(keys):
        g.setdefault(k, []).append(i)
    return g


def cluster(emb, tau):
    from mosaic.coverage import cluster_labels
    return cluster_labels(emb, tau)


def _comb(n, r):
    from math import comb
    return comb(n, r) if 0 <= r <= n else 0


def marginal_gain_rewards(group_keys, correct, emb, pool, tau=TAU, eps=EPS, rho=RHO, c=CBLK):
    """group_keys: (B,) prompt id per image; correct: (B,) bool; emb: (B, d) L2-normalised;
    pool: {prompt id: (E, N)} with E = (m, d) L2-normalised embeddings of the CORRECT pool images and N = pool size
    (all pool images, correct or not). Returns (rewards (B,), info dict)."""
    correct = np.asarray(correct, bool)
    emb = np.asarray(emb, np.float64)
    B = len(correct)
    r = np.zeros(B)
    ncov = np.zeros(B, int)
    W = np.zeros(B)
    Bc = np.zeros(B)
    d = np.zeros(B, int)
    for k, idx in _groups(list(group_keys)).items():
        E, N = pool.get(k, (np.zeros((0, emb.shape[1])), 16))
        E = np.asarray(E, np.float64)
        G = len(idx)
        cor = [i for i in idx if correct[i]]
        if not cor:
            continue
        lab = cluster(emb[cor], tau) if len(cor) > 1 else np.zeros(1, int)
        for j, i in enumerate(cor):
            ncov[i] = int(((1.0 - E @ emb[i]) <= tau).sum()) if len(E) else 0
            rr = min(rho, N)
            W[i] = _comb(N - ncov[i], rr) / _comb(N, rr)
            d[i] = int((lab == lab[j]).sum()) - 1
            cc = min(c, G)
            Bc[i] = _comb(G - 1 - d[i], cc - 1) / _comb(G - 1, cc - 1)
            r[i] = W[i] * Bc[i] + eps
    return r, dict(covered=(ncov > 0) & correct, novel=(ncov == 0) & correct, ncov=ncov, W=W, Bc=Bc, d=d)


class Dino:
    """DINOv2-base CLS embeddings (mosaic.embed recipe), images JPEG-q92 round-tripped like the pool files."""

    def __init__(self, device):
        from transformers import AutoImageProcessor, AutoModel
        self.proc = AutoImageProcessor.from_pretrained("facebook/dinov2-base")
        self.model = AutoModel.from_pretrained("facebook/dinov2-base", torch_dtype=torch.float16).to(device).eval()
        self.device = device

    @torch.no_grad()
    def __call__(self, arr_u8):
        from PIL import Image
        pils = []
        for a in arr_u8:
            buf = io.BytesIO()
            Image.fromarray(a).save(buf, format="JPEG", quality=92)
            pils.append(Image.open(io.BytesIO(buf.getvalue())).convert("RGB"))
        x = self.proc(images=pils, return_tensors="pt")["pixel_values"].to(self.device, torch.float16)
        out = self.model(pixel_values=x)
        e = out.last_hidden_state[:, 0].float()
        e = e / e.norm(dim=-1, keepdim=True)
        return e.cpu().numpy()


def load_pool(bench="e7train512", member=None):
    """{prompt id: (E, N)}: DINOv2 embeddings of the correct pool images and the pool size, from
    results/sd35m/<member>/<bench>/{emb_dinov2.npz, scores_geneval.jsonl}."""
    from mosaic.io import read_jsonl
    member = member or POOL_MEMBER
    d = os.path.join(_ROOT, "results", "sd35m", member, bench)
    z = np.load(os.path.join(d, "emb_dinov2.npz"), allow_pickle=True)
    ids, js, E = z["ids"], z["js"], z["emb"].astype(np.float32)
    cor = {(r["id"], r["j"]): bool(r["correct"]) for r in read_jsonl(os.path.join(d, "scores_geneval.jsonl"))}
    emb_c, size, stats = {}, {}, {"n": 0, "correct": 0, "member": member}
    for i, j, e in zip(ids, js, E):
        i = str(i)
        if (i, int(j)) not in cor:
            continue
        stats["n"] += 1
        size[i] = size.get(i, 0) + 1
        emb_c.setdefault(i, [])
        if cor[(i, int(j))]:
            stats["correct"] += 1
            emb_c[i].append(e / (np.linalg.norm(e) + 1e-12))
    pool = {i: (np.stack(v) if v else np.zeros((0, E.shape[1]), np.float32), size[i]) for i, v in emb_c.items()}
    return pool, stats


class E7Reward:
    """GenEval correctness (reward server) + DINOv2 marginal-gain reward against the cached tuned pool."""

    def __init__(self, device, pool):
        from flow_grpo.mosaic_geneval import GenevalModeReward
        self.server = GenevalModeReward()
        self.dino = Dino(device)
        self.pool = pool

    def __call__(self, images, prompts, metadatas):
        if isinstance(images, torch.Tensor):
            arr = (images.float() * 255).round().clamp(0, 255).to(torch.uint8).permute(0, 2, 3, 1).cpu().numpy()
        else:
            arr = np.asarray(images)
        metas = [dict(m) for m in metadatas]
        r = self.server.query(arr, metas)
        emb = self.dino(arr)
        keys = [m["id"] for m in metas]
        rew, info = marginal_gain_rewards(keys, r["correct"], emb, self.pool)
        out = dict(reward=rew.tolist(), avg=rew.tolist(), geneval=list(map(float, r["scores"])),
                   correct=[float(c) for c in r["correct"]], covered=info["covered"].astype(float).tolist(),
                   novel=info["novel"].astype(float).tolist(), W=info["W"].tolist(), Bc=info["Bc"].tolist())
        return out, {}
