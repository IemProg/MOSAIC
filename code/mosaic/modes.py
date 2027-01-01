"""Correct-mode protocol v1 (configs/modes.yaml). Frozen before any pilot coverage number was read.

python -m mosaic.modes --hash                      # sha256 of configs/modes.yaml
python -m mosaic.modes --calibrate --family sd35m --bench geneval200 [--bench ocr150]
       -> configs/modes_calibrated.json  {bench: {"tau": ..., "mean_clusters": ..., "prompts": [...]}}
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re

import numpy as np

from .coverage import cluster_labels
from .paths import ROOT

MODES_YAML = os.path.join(ROOT, "configs", "modes.yaml")
CALIB_JSON = os.path.join(ROOT, "configs", "modes_calibrated.json")
POSITION_THRESHOLD = 0.1


def modes_hash() -> str:
    return hashlib.sha256(open(MODES_YAML, "rb").read()).hexdigest()


def load_tau(bench: str) -> float | None:
    if not os.path.exists(CALIB_JSON):
        return None
    d = json.load(open(CALIB_JSON))
    return d.get(bench, {}).get("tau")


# ------------------------------------------------------------------ GenEval
def _relative_position(box_a, box_b):
    """GenEval rule (score_geneval.GenEvalScorer.relative_position) on [x1,y1,x2,y2,...] boxes."""
    boxes = np.array([box_a[:4], box_b[:4]], float).reshape(2, 2, 2)
    center_a, center_b = boxes.mean(axis=-2)
    dim_a, dim_b = np.abs(np.diff(boxes, axis=-2))[..., 0, :]
    offset = center_a - center_b
    revised = np.maximum(np.abs(offset) - POSITION_THRESHOLD * (dim_a + dim_b), 0) * np.sign(offset)
    if np.all(np.abs(revised) < 1e-3):
        return set()
    dx, dy = revised / np.linalg.norm(offset)
    rel = set()
    if dx < -0.5: rel.add("left of")
    if dx > 0.5: rel.add("right of")
    if dy < -0.5: rel.add("above")
    if dy > 0.5: rel.add("below")
    return rel


def _area(b):
    return max(b[2] - b[0], 0) * max(b[3] - b[1], 0)


def _grid3(cx, cy, W, H):
    return f"{min(int(3 * cx / W), 2)}{min(int(3 * cy / H), 2)}"


def _sig_colours(sig: str):
    """'cls:count:colour;...#rel' -> {cls: colour}"""
    out = {}
    for part in sig.split("#")[0].split(";"):
        if part.count(":") >= 2:
            cls, _, col = part.rsplit(":", 2)
            out[cls] = col
    return out


def geneval_mode_key(meta: dict, row: dict, size=(512, 512), bg: str | None = None):
    """Mode key of a correct GenEval image (None if not correct)."""
    if not row.get("correct"):
        return None
    W, H = size
    named = [r["class"] for r in meta.get("include", [])]
    uniq = list(dict.fromkeys(named))
    dets = row.get("dets", {})
    parts = []
    if len(uniq) >= 2:
        a, b = uniq[0], uniq[1]
        if a in dets and b in dets:
            ba, bb = dets[a][0], dets[b][0]
            rel = "+".join(sorted(_relative_position(ba, bb))) or "overlap"
            r = _area(ba) / max(_area(bb), 1e-6)
            rb = "<0.5" if r < 0.5 else (">2" if r > 2 else "0.5-2")
            parts.append(f"L:{rel}|{rb}")
        else:
            parts.append("L:?")
    elif len(uniq) == 1:
        a = uniq[0]
        if a in dets:
            bx = dets[a][0]
            cx, cy = (bx[0] + bx[2]) / 2, (bx[1] + bx[3]) / 2
            fr = _area(bx) / (W * H)
            sb = "<0.1" if fr < 0.1 else (">0.35" if fr > 0.35 else "0.1-0.35")
            parts.append(f"L:{_grid3(cx, cy, W, H)}|{sb}")
        else:
            parts.append("L:?")
    cols = _sig_colours(row.get("sig", ""))
    specified = {r["class"] for r in meta.get("include", []) if "color" in r}
    for c in uniq:
        if c not in specified:
            parts.append(f"C:{c}={cols.get(c, '?')}")
    if bg is not None:
        parts.append(f"B:{bg}")
    return "/".join(parts)


# ------------------------------------------------------------------ OCR
def case_pattern(text: str) -> str:
    letters = re.sub(r"[^A-Za-z ]", "", text)
    lt = letters.replace(" ", "")
    if not lt:
        return "none"
    if lt.isupper():
        return "upper"
    if lt.islower():
        return "lower"
    words = [w for w in letters.split() if w]
    if words and all(w[0].isupper() and (w[1:].islower() or len(w) == 1) for w in words):
        return "title"
    return "mixed"


def ocr_placement(row: dict) -> str:
    lines = row.get("lines") or []
    W, H = row.get("size") or (512, 512)
    if not lines or not W:
        return "?"
    xs = [v for l in lines for v in l[0][0::2]]
    ys = [v for l in lines for v in l[0][1::2]]
    cx, cy = (min(xs) + max(xs)) / 2, (min(ys) + max(ys)) / 2
    return _grid3(cx, cy, W, H)


def ocr_mode_key(row: dict):
    """Discrete part of the OCR mode (placement x case); the DINOv2 style cluster is added by mode_labels."""
    if not row.get("correct"):
        return None
    return f"P:{ocr_placement(row)}/K:{case_pattern(row.get('ocr', ''))}"


# ------------------------------------------------------------------ pooled labels for one prompt
def mode_labels(keys_by_member: dict, emb_by_member: dict | None = None, tau: float | None = None):
    """keys_by_member: member -> list of discrete keys (None = not correct).
    emb_by_member (optional): member -> (n, d) DINOv2 embeddings; then the mode is (key, DINO cluster of
    the pooled correct images at tau). Returns member -> (n,) int labels (-1 = not in any mode)."""
    owner, pos, keys, embs = [], [], [], []
    for m, ks in keys_by_member.items():
        for i, k in enumerate(ks):
            if k is None:
                continue
            owner.append(m); pos.append(i); keys.append(k)
            if emb_by_member is not None:
                embs.append(emb_by_member[m][i])
    out = {m: -np.ones(len(ks), int) for m, ks in keys_by_member.items()}
    if not keys:
        return out
    if emb_by_member is not None:
        cl = cluster_labels(np.stack(embs), tau)
        keys = [f"{k}/D:{c}" for k, c in zip(keys, cl)]
    lut = {}
    for m, i, k in zip(owner, pos, keys):
        out[m][i] = lut.setdefault(k, len(lut))
    return out


# ------------------------------------------------------------------ calibration
def calibration_prompts(ids, n=50):
    return sorted(ids, key=lambda i: hashlib.sha256(i.encode()).hexdigest())[:n]


def calibrate(family, bench, member="base", target=8.0, grid=(0.02, 0.60, 0.01), tag=""):
    from .embed import load_emb
    E = load_emb(family, member, bench, "dinov2", tag)
    if E is None:
        raise SystemExit(f"no DINOv2 embeddings for {family}/{member}/{bench}")
    by = {}
    for (i, j), e in E.items():
        by.setdefault(i, []).append(e)
    ids = calibration_prompts([i for i, v in by.items() if len(v) >= 32])
    taus = np.arange(grid[0], grid[1] + 1e-9, grid[2])
    means = []
    for t in taus:
        means.append(float(np.mean([len(set(cluster_labels(np.stack(by[i][:32]), t))) for i in ids])))
    k = int(np.argmin([abs(m - target) for m in means]))
    return dict(tau=round(float(taus[k]), 4), mean_clusters=means[k], target=target, member=member, family=family,
                prompts=ids, curve=dict(zip([round(float(t), 3) for t in taus], means)), modes_sha256=modes_hash())


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--hash", action="store_true")
    ap.add_argument("--calibrate", action="store_true")
    ap.add_argument("--family", default="sd35m")
    ap.add_argument("--bench", action="append", default=[])
    ap.add_argument("--force", action="store_true", help="overwrite an existing calibration entry")
    args = ap.parse_args(argv)
    if args.hash:
        print(modes_hash())
    if args.calibrate:
        d = json.load(open(CALIB_JSON)) if os.path.exists(CALIB_JSON) else {}
        for b in args.bench:
            if b in d and not args.force:
                print(f"{b}: already calibrated (tau={d[b]['tau']}), frozen; use --force to overwrite")
                continue
            d[b] = calibrate(args.family, b)
            print(f"{b}: tau={d[b]['tau']} mean clusters={d[b]['mean_clusters']:.2f}")
        json.dump(d, open(CALIB_JSON, "w"), indent=1)


if __name__ == "__main__":
    main()
