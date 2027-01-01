"""Coverage of distinct correct modes by a grid of k images.

A prompt has modes m (clusters of *correct* images: DINOv2/CLIP clusters, OCR strings, detector scene
signatures). With per-image hit probability q_m, the expected number of modes a k-grid covers is
Cov_k = sum_m [1 - (1 - q_m)^k]. From n images of a member with n_m in mode m, the term
(1 - q_m)^k has the unbiased estimator C(n - n_m, k) / C(n, k) (the pass@k argument applied to the
indicator "image is in mode m"), so

    Cov_hat_k = sum_m [1 - C(n - n_m, k) / C(n, k)]                     (unbiased for Cov_k)
    Cov_hat_{a,b} = sum_m [1 - F_S,m(a) F_C,m(b)]                       (portfolio, disjoint pools)

Modes must be shared across members: cluster the pooled correct images of all compared members of a
prompt together (`pooled_modes`). The estimate is then unbiased conditionally on the clustering.
pass@k is the special case where every correct image is in one mode.
"""
from __future__ import annotations

import numpy as np

from .passk import fail_all


# ---------------------------------------------------------------- clustering
def cluster_labels(emb, thr: float, linkage: str = "average"):
    """Agglomerative clustering of L2-normalised embeddings, cutting at cosine distance thr."""
    emb = np.asarray(emb, dtype=np.float64)
    n = len(emb)
    if n == 0:
        return np.zeros(0, int)
    if n == 1:
        return np.zeros(1, int)
    from scipy.cluster.hierarchy import fcluster, linkage as _linkage
    from scipy.spatial.distance import pdist
    x = emb / (np.linalg.norm(emb, axis=1, keepdims=True) + 1e-12)
    d = np.clip(pdist(x, "cosine"), 0, 2)
    Z = _linkage(d, method=linkage)
    return fcluster(Z, t=thr, criterion="distance").astype(int) - 1


def factorize(keys):
    """Discrete signatures (strings / tuples) -> integer labels."""
    lut, out = {}, []
    for k in keys:
        out.append(lut.setdefault(k, len(lut)))
    return np.array(out, int)


def pooled_modes(members: dict, thr: float | None = None, correct_only: bool = True):
    """Shared mode labels for one prompt.

    members: name -> dict(correct=(n,) bool, emb=(n, d) array) or dict(correct=..., key=list of signatures)
    Returns name -> (n,) int labels, -1 for images outside every mode (incorrect, if correct_only).
    """
    names = list(members)
    feats, owner, pos = [], [], []
    use_key = "key" in members[names[0]]
    for nm in names:
        d = members[nm]
        cor = np.asarray(d["correct"], bool)
        for i in range(len(cor)):
            if correct_only and not cor[i]:
                continue
            feats.append(d["key"][i] if use_key else d["emb"][i])
            owner.append(nm); pos.append(i)
    out = {nm: -np.ones(len(members[nm]["correct"]), int) for nm in names}
    if not feats:
        return out
    lab = factorize(feats) if use_key else cluster_labels(np.stack(feats), thr)
    for nm, i, l in zip(owner, pos, lab):
        out[nm][i] = l
    return out


def mode_counts(labels, n_modes):
    """labels (n,) with -1 = none -> counts per mode (n_modes,)."""
    lab = np.asarray(labels)
    return np.bincount(lab[lab >= 0], minlength=n_modes)[:n_modes] if n_modes else np.zeros(0, int)


# ---------------------------------------------------------------- estimators
def coverage_at_k(n, counts, k):
    """Unbiased expected number of modes hit by k images (one prompt, one member)."""
    counts = np.asarray(counts)
    if counts.size == 0:
        return 0.0
    return float(np.sum(1.0 - fail_all(n, counts, k)))


def portfolio_coverage(ns, counts_list, budgets):
    """Unbiased coverage of a grid with budgets[m] images from member m (shared mode labels)."""
    f = None
    for n, cnt, b in zip(ns, counts_list, budgets):
        t = fail_all(n, np.asarray(cnt), b)
        f = t if f is None else f * t
    return float(np.sum(1.0 - f)) if f is not None and np.size(f) else 0.0


def coverage_table(prompts, k):
    """prompts: list of dict(nS, nC, cntS (M,), cntC (M,)) -> (P, k+1) coverage for split a (a from S)."""
    T = np.zeros((len(prompts), k + 1))
    for i, p in enumerate(prompts):
        for a in range(k + 1):
            T[i, a] = portfolio_coverage([p["nS"], p["nC"]], [p["cntS"], p["cntC"]], [a, k - a])
    return T


def heldout_from_table(table, n_rep=50, seed=0):
    """Generic held-out split selection on a (P, k+1) per-prompt value table (column a = a from S)."""
    P, K1 = table.shape
    k = K1 - 1
    rng = np.random.default_rng(seed)
    gains, vals, As = [], [], []
    for _ in range(n_rep):
        perm = rng.permutation(P)
        sel, ev = perm[: P // 2], perm[P // 2:]
        a_hat = int(np.argmax(table[sel].mean(0)))
        end_hat = k if table[sel, k].mean() >= table[sel, 0].mean() else 0
        gains.append(table[ev, a_hat].mean() - table[ev, end_hat].mean())
        vals.append(table[ev, a_hat].mean()); As.append(a_hat)
    return dict(gain=float(np.mean(gains)), gain_sd=float(np.std(gains)), value=float(np.mean(vals)), a=As)


def correct_coverage_prompts(per_prompt: dict, S: str, C: str, thr: float | None = None, correct_only=True):
    """per_prompt: id -> {member: dict(correct, emb|key)} -> list of dict(id, nS, nC, cntS, cntC, n_modes)."""
    out = []
    for pid, mem in per_prompt.items():
        if S not in mem or C not in mem:
            continue
        lab = pooled_modes({S: mem[S], C: mem[C]}, thr=thr, correct_only=correct_only)
        M = int(max(lab[S].max(initial=-1), lab[C].max(initial=-1)) + 1)
        out.append(dict(id=pid, nS=len(lab[S]), nC=len(lab[C]), cntS=mode_counts(lab[S], M),
                        cntC=mode_counts(lab[C], M), n_modes=M))
    return out


# ---------------------------------------------------------------- Vendi score
def vendi(emb):
    """Vendi score (Friedman & Dieng 2023) of L2-normalised embeddings with the cosine kernel; 0 for empty."""
    X = np.asarray(emb, float)
    if len(X) == 0:
        return 0.0
    K = X @ X.T / len(X)
    w = np.clip(np.linalg.eigvalsh(K), 0, None)
    w = w[w > 1e-12]
    w = w / w.sum()
    return float(np.exp(-(w * np.log(w)).sum()))


def vendi_correct_grid(embS, corS, embC, corC, a, b, R=100, seed=0):
    """E[Vendi of the correct images] of a grid with a random images from S and b from C (MC over subsets)."""
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(R):
        iS = rng.choice(len(corS), a, replace=False) if a else np.zeros(0, int)
        iC = rng.choice(len(corC), b, replace=False) if b else np.zeros(0, int)
        parts = [embS[iS][np.asarray(corS)[iS]], embC[iC][np.asarray(corC)[iC]]]
        vals.append(vendi(np.concatenate(parts, 0)))
    return float(np.mean(vals))
