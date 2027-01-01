"""E6 trained corridor on GenEval (PLAN.md §5 corrected objective, method.tex eq:trained). Patch #5.

Used only by scripts/train_sd3_e6.py (a copy of train_sd3.py; train_sd3.py itself is unchanged).

Per GRPO group (one prompt, G images, one sampling batch):
  * alpha ~ U(A), A = FLOWGRPO_ALPHA_GRID (default 0.25,0.5,0.75,1.0); for alpha < 1 the first G/2 images of
    the group run the LoRA at scale alpha and the other G/2 at scale 1, and image r of the alpha half shares
    its initial noise with image r of the scale-1 half ("same prompt and seeds"); alpha = 1 -> all G at 1.
  * J_i = Flow-GRPO soft GenEval reward (reward server, e6_geneval_server.py).
  * n_i = 1[image i is GenEval-correct (official binary) and its mode (frozen protocol v1, configs/modes.yaml,
    modes_v1_nobg: layout x open colours, mosaic.modes.geneval_mode_key) occurs exactly once among the
    correct images of the whole group] -- pooled over both halves, so a singleton can never be a mode the
    alpha = 1 images produced; only alpha-half images (alpha < 1) can earn it.
  * reward_i = J_i + lambda(alpha_i) n_i, lambda = FLOWGRPO_ALPHA_LAMBDA (default 1.0,0.5,0,0 -> >0 only at
    small alpha).
  * advantages: GRPO mean per (prompt, alpha) sub-group, std over all rewards of the epoch (global_std as in
    the released GenEval recipe). The two halves of a group are normalised separately so that the alpha
    half is not penalised for being compared with the LoRA (same expected gradient, lower variance).
  * policy loss of an image sampled at scale alpha is weighted by 1/alpha (LoRA output alpha*B*A*x, so its
    gradient w.r.t. (A, B) is multiplied by alpha).
"""
from __future__ import annotations

import hashlib
import io
import os
import pickle
import sys

import numpy as np
import torch

_ROOT = os.environ.get("MOSAIC_ROOT", os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", "..")))
_MOSAIC = os.path.join(_ROOT, "code")
if _MOSAIC not in sys.path:
    sys.path.insert(0, _MOSAIC)


# ------------------------------------------------------------------ alpha grid
def grid():
    a = [float(x) for x in os.environ.get("FLOWGRPO_ALPHA_GRID", "0.25,0.5,0.75,1.0").split(",")]
    lam = [float(x) for x in os.environ.get("FLOWGRPO_ALPHA_LAMBDA", "1.0,0.5,0,0").split(",")]
    assert len(lam) == len(a), "FLOWGRPO_ALPHA_LAMBDA must match FLOWGRPO_ALPHA_GRID"
    return a, dict(zip(a, lam))


def probs(A):
    """Sampling probabilities of the alpha grid (env FLOWGRPO_ALPHA_PROBS, same order; default uniform)."""
    e = os.environ.get("FLOWGRPO_ALPHA_PROBS")
    if not e:
        return None
    p = np.array([float(x) for x in e.split(",")])
    assert len(p) == len(A) and abs(p.sum() - 1) < 1e-6, "FLOWGRPO_ALPHA_PROBS must match the grid and sum to 1"
    return p


def _groups(prompts):
    g = {}
    for i, p in enumerate(prompts):
        g.setdefault(p, []).append(i)
    return g


def _prompt_seed(prompt, base_seed):
    h = int.from_bytes(hashlib.sha256(prompt.encode()).digest()[:4], "big")
    return (base_seed + h) % (2 ** 31)


def assign_alphas_paired(prompts, rng, base_seed, A=None):
    """-> (alphas (B,), seeds (B,)). Groups = identical prompts, must be complete within the batch."""
    A = A if A is not None else grid()[0]
    alphas = np.ones(len(prompts))
    seeds = np.zeros(len(prompts), dtype=np.int64)
    for p, idx in _groups(prompts).items():
        a = float(rng.choice(A, p=probs(A)))
        s0 = _prompt_seed(p, base_seed)
        if a < 1.0:
            assert len(idx) % 2 == 0, "alpha groups need an even group size"
            h = len(idx) // 2
            for r in range(h):
                alphas[idx[r]] = a
                seeds[idx[r]] = seeds[idx[h + r]] = (s0 + 7919 * r) % (2 ** 31)
        else:
            for r, i in enumerate(idx):
                seeds[i] = (s0 + 7919 * r) % (2 ** 31)
    return alphas, seeds


def generators(seeds):
    return [torch.Generator().manual_seed(int(s)) for s in seeds]


# ------------------------------------------------------------------ bonus / advantages / loss (pure)
def novelty_bonus(prompts, alphas, correct, keys, lam):
    """n_i * lambda(alpha_i); keys[i] = mode key (None if not correct / no mode)."""
    bonus = np.zeros(len(prompts))
    for idx in _groups(prompts).values():
        ck = [keys[i] for i in idx if correct[i] and keys[i] is not None]
        for i in idx:
            if alphas[i] < 1.0 and correct[i] and keys[i] is not None and ck.count(keys[i]) == 1:
                bonus[i] = lam.get(float(alphas[i]), 0.0)
    return bonus


def subgroup_advantages(prompts, alphas, rewards, global_std=True):
    """GRPO advantages: mean per (prompt, alpha) sub-group; std global (or per sub-group)."""
    rewards = np.asarray(rewards, np.float64)
    adv = np.zeros_like(rewards)
    keys = [(p, float(a)) for p, a in zip(prompts, alphas)]
    gstd = rewards.std(axis=0, keepdims=True) + 1e-4
    for k in set(keys):
        m = np.array([kk == k for kk in keys])
        mean = rewards[m].mean(axis=0, keepdims=True)
        std = gstd if global_std else rewards[m].std(axis=0, keepdims=True) + 1e-4
        adv[m] = (rewards[m] - mean) / std
    return adv


def policy_loss(advantages, ratio, clip_range, alphas=None):
    """Clipped GRPO surrogate (to minimise); per-image 1/alpha weight when alphas is given."""
    unclipped = -advantages * ratio
    clipped = -advantages * torch.clamp(ratio, 1.0 - clip_range, 1.0 + clip_range)
    per = torch.maximum(unclipped, clipped)
    if alphas is not None:
        per = per / alphas
    return per.mean()


# ------------------------------------------------------------------ reward
class GenevalModeReward:
    """Soft GenEval reward J (server) + official correctness + mode key + alpha novelty bonus."""

    def __init__(self, url=None, batch_size=64):
        import requests
        from requests.adapters import HTTPAdapter, Retry
        self.url = url or os.environ.get("E6_REWARD_URL", "http://127.0.0.1:18085")
        self.batch_size = batch_size
        self.jpeg_quality = int(os.environ.get("E6_JPEG_Q", 92))
        self.sess = requests.Session()
        self.sess.mount("http://", HTTPAdapter(max_retries=Retry(total=8, backoff_factor=2,
                                                                 status_forcelist=[500], allowed_methods=False)))

    def query(self, arr, metas):
        from PIL import Image
        out = {"scores": [], "rewards": [], "strict_rewards": [], "correct": [], "sig": [], "dets": []}
        for b0 in range(0, len(arr), self.batch_size):
            jpgs = []
            for im in arr[b0:b0 + self.batch_size]:
                buf = io.BytesIO()
                # q92 = how evaluation images are stored (mosaic.sample), so the training reward sees the same
                # encoding as the evaluation scorer (upstream geneval_score uses PIL's default q75)
                Image.fromarray(im).save(buf, format="JPEG", quality=self.jpeg_quality)
                jpgs.append(buf.getvalue())
            data = pickle.dumps({"images": jpgs, "meta_datas": list(metas[b0:b0 + self.batch_size]),
                                 "only_strict": False})
            resp = self.sess.post(self.url, data=data, timeout=600)
            resp.raise_for_status()
            r = pickle.loads(resp.content)
            for k in out:
                out[k] += list(r[k])
        return out

    def query_bytes(self, jpgs, metas):
        data = pickle.dumps({"images": list(jpgs), "meta_datas": list(metas), "only_strict": False})
        resp = self.sess.post(self.url, data=data, timeout=600)
        resp.raise_for_status()
        return pickle.loads(resp.content)

    def __call__(self, images, prompts, metadatas, alphas):
        from mosaic.modes import geneval_mode_key
        _, lam = grid()
        if isinstance(images, torch.Tensor):
            arr = (images.float() * 255).round().clamp(0, 255).to(torch.uint8).permute(0, 2, 3, 1).cpu().numpy()
        else:
            arr = np.asarray(images)
        metas = [dict(m) for m in metadatas]
        r = self.query(arr, metas)
        H, W = arr.shape[1:3]
        keys = [geneval_mode_key(m, dict(correct=c, sig=s, dets=d), size=(W, H))
                for m, c, s, d in zip(metas, r["correct"], r["sig"], r["dets"])]
        J = np.asarray(r["scores"], float)
        bonus = novelty_bonus(prompts, alphas, r["correct"], keys, lam)
        a = np.asarray(alphas, float)
        out = dict(geneval=J.tolist(), correct=[float(c) for c in r["correct"]], strict=list(r["strict_rewards"]),
                   bonus=bonus.tolist(), avg=(J + bonus).tolist(), alpha=a.tolist())
        return out, {"keys": keys}
