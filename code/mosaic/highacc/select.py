"""Diverse seed selection: which k of the m*k candidate initial noises to finish (pure numpy; shared by the online
sampler and the CPU simulation, so both run the same algorithm).

Block-prefix layout (exact for k in {4, 8, 16}): the 16 grid slots are split into blocks [4, 4, 8]. Block b draws
m * |b| candidates; the |b| chosen ones are picked greedily, each maximising the minimum cosine distance to every
image already chosen (earlier blocks included). Hence the first 4 / 8 / 16 chosen images are exactly the grid the
method shows for k = 4 / 8 / 16, each with m candidates per slot. The very first pick (empty reference set) is the
first candidate (first='index0', default: the plain seed j = 0 online, a random candidate in the simulation) or, with
first='atypical', the candidate with the largest mean distance to the others of its block.

m = 1: every candidate is chosen, so the method reduces to plain sampling of the same seeds (unit test).

Candidate seeds (online sampler): slot s, candidate c -> image index j = s + 16 c, so c = 0 is the plain seed j = s.

NFE per grid of k (transformer evaluations; CFG counts 2 per step; S = sampling steps, p = preview steps):
  resume (online sampler finishes the chosen trajectories from step p):   2 p m k + 2 (S - p) k = 2 S k + 2 p (m - 1) k
  finish f k candidates (f >= 1, e.g. to filter them afterwards):        2 p m k + 2 (S - p) f k
"""
from __future__ import annotations

import numpy as np

BLOCKS = (4, 4, 8)


def block_of(k: int):
    """Number of leading blocks whose sizes sum to k (k must be a block boundary)."""
    s = 0
    for i, b in enumerate(BLOCKS):
        s += b
        if s == k:
            return i + 1
    raise ValueError(f"k={k} is not a block boundary of {BLOCKS}")


def _unit(X):
    X = np.asarray(X, dtype=np.float64)
    return X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-12)


def fps_pick(cand_emb, n_pick: int, ref_emb=None, first: str = "index0", score=None, beta: float = 0.0):
    """Greedy farthest-point picks of n_pick rows of cand_emb (cosine distance), conditioned on ref_emb.

    score (optional, per candidate): additive quality term; the objective of a pick is
    score_i + beta * min_dist(i, chosen) when score is given (beta weighs novelty), else min_dist alone.
    Returns the list of picked row indices in pick order.
    """
    C = _unit(cand_emb)
    n = len(C)
    if n_pick >= n:
        return list(range(n))
    R = _unit(ref_emb) if ref_emb is not None and len(ref_emb) else np.zeros((0, C.shape[1]))
    mind = np.full(n, np.inf)
    if len(R):
        mind = (1.0 - C @ R.T).min(1)
    picked = []
    avail = np.ones(n, bool)
    for _ in range(n_pick):
        if not np.isfinite(mind).any():           # nothing chosen yet
            if score is not None:
                obj = np.asarray(score, float).copy()
            elif first == "index0":
                obj = -np.arange(n, dtype=float)
            else:
                obj = (1.0 - C @ C.T).mean(1)
        else:
            d = np.where(np.isfinite(mind), mind, 2.0)
            obj = d if score is None else np.asarray(score, float) + beta * d
        obj = np.where(avail, obj, -np.inf)
        i = int(np.argmax(obj))
        picked.append(i)
        avail[i] = False
        mind = np.minimum(np.where(np.isfinite(mind), mind, np.inf), 1.0 - C @ C[i])
    return picked


def dpp_pick(cand_emb, n_pick: int, ref_emb=None, bandwidth: float = 0.5):
    """Greedy MAP of a conditional DPP with RBF kernel on cosine distance (Chen et al. 2018 style, small n)."""
    C = _unit(cand_emb)
    n = len(C)
    if n_pick >= n:
        return list(range(n))
    R = _unit(ref_emb) if ref_emb is not None and len(ref_emb) else np.zeros((0, C.shape[1]))
    A = np.concatenate([R, C], 0)
    K = np.exp(-(1.0 - A @ A.T) / bandwidth) + 1e-6 * np.eye(len(A))
    chosen = list(range(len(R)))
    picked = []
    for _ in range(n_pick):
        best, bv = None, -np.inf
        for i in range(n):
            if i in picked:
                continue
            S = chosen + [len(R) + i]
            v = np.linalg.slogdet(K[np.ix_(S, S)])[1]
            if v > bv:
                best, bv = i, v
        picked.append(best)
        chosen.append(len(R) + best)
    return picked


def select_blocks(emb, block_cands, method: str = "fps", **kw):
    """emb: (N, d) embeddings of all candidates; block_cands: list over blocks of candidate row-index arrays
    (block b has m * BLOCKS[b] rows). Returns the chosen row indices, block by block (prefix-exact)."""
    chosen = []
    for b, cands in enumerate(block_cands):
        cands = np.asarray(cands)
        n_pick = BLOCKS[b]
        ref = emb[chosen] if chosen else None
        if method == "fps":
            loc = fps_pick(emb[cands], n_pick, ref, **kw)
        elif method == "euclid":
            loc = fps_euclid(emb[cands], n_pick, ref, **kw)
        elif method == "dpp":
            loc = dpp_pick(emb[cands], n_pick, ref, **kw)
        elif method == "random":
            loc = list(range(n_pick))                 # candidates arrive in random order
        else:
            raise ValueError(method)
        chosen += [int(cands[i]) for i in sorted(loc)] if method == "random" else [int(cands[i]) for i in loc]
    return chosen


def online_candidates(m: int, n_slots: int = 16):
    """Candidate image indices per block for the online sampler: slot s, candidate c -> j = s + 16 c."""
    out, s0 = [], 0
    for b in BLOCKS:
        if s0 >= n_slots:
            break
        slots = range(s0, min(s0 + b, n_slots))
        out.append([s + 16 * c for c in range(m) for s in slots])
        s0 += b
    return out


def nfe_grid(k: int, m: int, p: int, steps: int = 40, f: float = 1.0, cfg_mult: int = 2) -> float:
    """Transformer evaluations for one grid of k (see module docstring)."""
    if m == 1 and f == 1.0:
        return cfg_mult * steps * k
    return cfg_mult * (p * m * k + (steps - p) * f * k)


# ------------------------------------------------------------------ layout / colour feature (mode-aware selection)
GENEVAL_COLORS = ["red", "orange", "yellow", "green", "blue", "purple", "pink", "brown", "black", "white"]


def layout_feature(meta, top, colp=None, size=512, colour_w=0.7):
    """Deployable layout/colour descriptor of one image from detections of the prompt's named classes.

    top : class -> [x1, y1, x2, y2, score] top box (missing class = not detected)
    colp: class -> 10 colour probabilities (GenEval colour order) or a colour name (one-hot), used only for classes whose
          colour the prompt leaves open.
    Per named class: (centre x, centre y, sqrt(area)) / size and a presence flag; + colour_w * colour vector for open-colour
    classes. Euclidean distances on this vector are what the selection maximises."""
    v = []
    specified = {r["class"] for r in meta["include"] if "color" in r}
    for c in dict.fromkeys(r["class"] for r in meta["include"]):
        b = top.get(c) if top else None
        if b is not None:
            w, h = max(b[2] - b[0], 1.0), max(b[3] - b[1], 1.0)
            v += [(b[0] + b[2]) / (2 * size), (b[1] + b[3]) / (2 * size), float(np.sqrt(w * h)) / size, 1.0]
        else:
            v += [0.0, 0.0, 0.0, 0.0]
        if c not in specified:
            cv = np.zeros(len(GENEVAL_COLORS))
            x = (colp or {}).get(c)
            if isinstance(x, str):
                if x in GENEVAL_COLORS:
                    cv[GENEVAL_COLORS.index(x)] = 1.0
            elif x is not None:
                cv = np.asarray(x, float)
            v += list(colour_w * cv)
    return np.asarray(v, float)


def fps_euclid(X, n_pick, ref=None, score=None, beta=1.0, first="index0"):
    """Greedy farthest-point picks on Euclidean distance (layout features); same contract as fps_pick."""
    X = np.asarray(X, float)
    n = len(X)
    if n_pick >= n:
        return list(range(n))
    mind = np.full(n, np.inf)
    if ref is not None and len(ref):
        mind = np.linalg.norm(X[:, None, :] - np.asarray(ref, float)[None], axis=-1).min(1)
    picked, avail = [], np.ones(n, bool)
    for _ in range(n_pick):
        if not np.isfinite(mind).any():
            obj = np.asarray(score, float).copy() if score is not None else (-np.arange(n, dtype=float) if first == "index0"
                                                                              else np.linalg.norm(X[:, None] - X[None], axis=-1).mean(1))
        else:
            d = np.where(np.isfinite(mind), mind, 10.0)
            obj = d if score is None else np.asarray(score, float) + beta * d
        obj = np.where(avail, obj, -np.inf)
        i = int(np.argmax(obj))
        picked.append(i)
        avail[i] = False
        mind = np.minimum(mind, np.linalg.norm(X - X[i], axis=1))
    return picked
