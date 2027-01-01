"""Trained weight corridor (PLAN.md §5, E6): alpha-sampled Flow-GRPO with a new-mode bonus.

Enabled by env FLOWGRPO_ALPHA_GRID (e.g. "0.25,0.5,0.75,1.0"); FLOWGRPO_ALPHA_LAMBDA gives lambda(alpha)
in the same order (default "1.0,0.5,0,0"). Per GRPO group (one prompt, k images in one sampling batch):
  * alpha ~ U(grid); for alpha < 1 the first k/2 images are sampled with the LoRA at scale alpha and the
    other k/2 at scale 1 (same prompt); for alpha = 1 all k images use scale 1;
  * reward_i = J_i + lambda(alpha_i) * n_i for images at scale alpha_i < 1, where
    n_i = 1[image i correct and its mode occurs exactly once among the correct images of the whole group]
    (pooled over both halves, so a singleton cannot be a mode the alpha = 1 images produced);
  * the policy loss of an image sampled at scale alpha is weighted by 1/alpha (LoRA gradients scale with alpha).
The LoRA scale is per sample: each peft LoraLayer's scaling becomes a (B, 1, 1) tensor (all Flow-GRPO SD3 LoRA
targets are attention projections with (B, tokens, dim) inputs). OCR task only: J = Flow-GRPO OCR reward,
correct = reward == 1, mode = placement (3x3 cell of the OCR text box) x case pattern (frozen protocol v1
without the DINOv2 term; mosaic.modes).
"""
from __future__ import annotations

import os
import sys

import numpy as np
import torch

_ROOT = os.environ.get("MOSAIC_ROOT", os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", "..")))
_MOSAIC = os.path.join(_ROOT, "code")
if _MOSAIC not in sys.path:
    sys.path.insert(0, _MOSAIC)


def enabled() -> bool:
    return bool(os.environ.get("FLOWGRPO_ALPHA_GRID"))


def grid():
    a = [float(x) for x in os.environ["FLOWGRPO_ALPHA_GRID"].split(",")]
    lam = [float(x) for x in os.environ.get("FLOWGRPO_ALPHA_LAMBDA", "1.0,0.5,0,0").split(",")]
    assert len(lam) == len(a), "FLOWGRPO_ALPHA_LAMBDA must match FLOWGRPO_ALPHA_GRID"
    return a, dict(zip(a, lam))


def assign_alphas(prompts, rng):
    """Per-sample LoRA scales for one sampling batch; groups = identical prompts (must be complete in the batch)."""
    A, _ = grid()
    alphas = np.ones(len(prompts))
    groups = {}
    for i, p in enumerate(prompts):
        groups.setdefault(p, []).append(i)
    for p, idx in groups.items():
        a = float(rng.choice(A))
        if a < 1.0:
            for i in idx[: len(idx) // 2]:
                alphas[i] = a
    return alphas


class LoraScaler:
    """Sets a per-sample LoRA scale on every peft LoraLayer (scaling dict entry becomes a (B,1,1) tensor)."""

    def __init__(self, module, adapter="default"):
        from peft.tuners.lora import LoraLayer
        self.adapter = adapter
        self.layers = [m for m in module.modules() if isinstance(m, LoraLayer) and adapter in m.scaling]
        self.base = [float(m.scaling[adapter]) for m in self.layers]
        assert self.layers, "no LoRA layers found"

    def set(self, alphas, repeat=1, device=None, dtype=None):
        a = torch.as_tensor(np.asarray(alphas, dtype=np.float32))
        if repeat > 1:
            a = torch.cat([a] * repeat)
        a = a.view(-1, 1, 1)
        if device is not None:
            a = a.to(device=device, dtype=dtype or torch.float32)
        for m, b in zip(self.layers, self.base):
            m.scaling[self.adapter] = a * b

    def reset(self):
        for m, b in zip(self.layers, self.base):
            m.scaling[self.adapter] = b


class OcrModeReward:
    """Flow-GRPO OCR reward + correctness + mode key per image, plus the alpha new-mode bonus."""

    def __init__(self):
        from paddleocr import PaddleOCR
        self.ocr = PaddleOCR(use_angle_cls=False, lang="en", use_gpu=False, show_log=False)

    def score(self, image_u8, target):
        from Levenshtein import distance

        from mosaic import modes as md
        H, W = image_u8.shape[:2]
        try:
            res = self.ocr.ocr(image_u8, cls=False)
            lines = (res[0] or []) if res else []
        except Exception:  # Flow-GRPO fallback: maximum penalty
            lines = []
        text = "".join([r[1][0] if r[1][1] > 0 else "" for r in lines])
        rec, tgt = text.replace(" ", "").lower(), target.replace(" ", "").lower()
        dist = 0 if tgt in rec else distance(rec, tgt)
        reward = 1 - min(dist, len(tgt)) / len(tgt)
        row = dict(correct=reward == 1.0, ocr=text, size=[W, H],
                   lines=[[[float(v) for pt in r[0] for v in pt], r[1][0], float(r[1][1])] for r in lines])
        return reward, row["correct"], md.ocr_mode_key(row)

    def __call__(self, images, prompts, alphas):
        """images: (B, 3, H, W) float in [0, 1]; returns ({'ocr','bonus','avg','alpha'}, {})."""
        _, lam = grid()
        if isinstance(images, torch.Tensor):
            arr = (images.float().clamp(0, 1) * 255).round().to(torch.uint8).permute(0, 2, 3, 1).cpu().numpy()
        else:
            arr = images
        targets = [p.split('"')[1] for p in prompts]
        out = [self.score(arr[i], targets[i]) for i in range(len(prompts))]
        J = np.array([o[0] for o in out], float)
        cor = [o[1] for o in out]
        keys = [o[2] for o in out]
        bonus = np.zeros(len(prompts))
        groups = {}
        for i, p in enumerate(prompts):
            groups.setdefault(p, []).append(i)
        for idx in groups.values():
            ck = [keys[i] for i in idx if cor[i] and keys[i] is not None]
            for i in idx:
                if alphas[i] < 1.0 and cor[i] and keys[i] is not None and ck.count(keys[i]) == 1:
                    bonus[i] = lam.get(float(alphas[i]), 0.0)
        total = J + bonus
        return dict(ocr=J.tolist(), bonus=bonus.tolist(), avg=total.tolist(), alpha=list(map(float, alphas))), {}
