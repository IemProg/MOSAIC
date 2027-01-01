"""Best-of-N selection baselines on stored pools (compute-matched axis of PLAN.md §3.3).

From a member's n images of a prompt, draw a random N-subset (N <= n), show the user k of them:
  topk    : the k with the highest reward (ImageReward / PickScore / HPSv2)
  diverse : greedy: highest reward first, then repeatedly the highest-reward image whose DINOv2 cosine
            distance to every already chosen image exceeds tau (if none, the highest remaining reward)
Monte Carlo over R random N-subsets gives E[success] (any correct among the k shown) and E[#correct
modes covered by the k shown].
"""
from __future__ import annotations

import numpy as np


def _select(rew, emb, idx, k, mode, tau):
    order = idx[np.argsort(-rew[idx], kind="stable")]
    if mode == "topk" or emb is None:
        return order[:k]
    chosen = [order[0]]
    for _ in range(1, k):
        rest = [i for i in order if i not in chosen]
        if not rest:
            break
        ok = [i for i in rest if all(1 - float(emb[i] @ emb[c]) > tau for c in chosen)]
        chosen.append(ok[0] if ok else rest[0])
    return np.array(chosen)


def best_of_n_grid(cor, rew, modes, k, N, mode="topk", emb=None, tau=0.2, R=200, seed=0):
    """cor (n,), rew (n,), modes (n,) int (-1 = none), emb (n, d) or None -> (E[success], E[coverage])."""
    cor = np.asarray(cor, bool); rew = np.asarray(rew, float); modes = np.asarray(modes)
    n = len(cor)
    assert k <= N <= n
    rng = np.random.default_rng(seed)
    s = c = 0.0
    for _ in range(R):
        idx = rng.choice(n, N, replace=False)
        sel = _select(rew, emb, idx, k, mode, tau)
        s += cor[sel].any()
        m = modes[sel]
        c += len(set(m[m >= 0].tolist()))
    return s / R, c / R
