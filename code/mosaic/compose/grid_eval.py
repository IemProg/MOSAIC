"""Grid estimators for workstream C (CPU): U-statistic and prefix estimators, multi-member shares chosen on dev
and evaluated on test, paired bootstrap over test prompts.

Two estimators of a member's (or grid's) pass@k / correct-mode coverage@k:
  * U-statistic (mosaic.coverage / passk): average over all k-subsets of the n paired-seed images. Valid for
    i.i.d. members; used for batch-coupled members (PG, OSCAR) as E2 does (a k-subset of a coupled batch of n).
  * prefix: the grid is images j = 0..k-1 (one realisation). Exact for block-causal joint samplers (CMG): with
    block size 4, the prefix of length k in {4, 8, 16} is exactly the grid the method shows for that k. For a
    two-member grid with a role schedule, the prefix takes base image j where role_j = B and LoRA image j where
    role_j = L ("MOSAIC-prefix"), i.e. exactly CMG at strength 0 on the same seeds: the paired control.
Mode labels: frozen protocol v1 (configs/modes.yaml) GenEval keys (layout x open colours), discrete, so a
member's coverage does not depend on which other members are loaded.
"""
from __future__ import annotations

import os

import numpy as np

from .. import modes as md
from ..analyze import load_scores
from ..io import load_prompts, read_jsonl_glob
from ..passk import compositions, fail_all
from ..paths import run_dir
from ..tags import member_tag


class Pools:
    def __init__(self, members, ids, bench="geneval200", n=16, family="sd35m", score="geneval", min_frac=1.0):
        self.n, self.bench, self.family = n, bench, family
        meta = {p["id"]: p for p in load_prompts(bench)}
        sc = {m: load_scores(family, m, bench, score) for m in members}
        self.missing = {m: sum(1 for pid in ids for j in range(n) if (pid, j) not in sc[m]) for m in members}
        if min_frac < 1.0:
            # keep members that cover >= min_frac of the prompts, and only the prompts complete for all kept members
            full = {m: {pid for pid in ids if all((pid, j) in sc[m] for j in range(n))} for m in members}
            keep = [m for m in members if len(full[m]) >= min_frac * len(ids)]
            ids = [pid for pid in ids if all(pid in full[m] for m in keep)]
            self.missing = {m: (0 if m in keep else self.missing[m]) for m in members}
        self.members = [m for m in members if self.missing[m] == 0]
        self.ids = list(ids)
        self.cor, self.lab, self.roles = {}, {}, {}
        for m in self.members:
            self.cor[m] = np.array([[bool(sc[m][(pid, j)]["correct"]) for j in range(n)] for pid in ids])
            idx = read_jsonl_glob(os.path.join(run_dir(family, member_tag(m), bench), "index", "*.jsonl"))
            rr = {(r["id"], r["j"]): r.get("role") for r in idx}
            if m.startswith("cmg-") and any(rr.get((ids[0], j)) for j in range(n)):   # block-causal joint pools only
                self.roles[m] = [rr.get((ids[0], j)) for j in range(n)]
        self.M = []
        for pi, pid in enumerate(ids):
            lut = {}
            for m in self.members:
                keys = [md.geneval_mode_key(meta[pid], sc[m][(pid, j)]) for j in range(n)]
                self.lab.setdefault(m, []).append(np.array([-1 if k is None else lut.setdefault(k, len(lut)) for k in keys]))
            self.M.append(len(lut))
        self._F = {}

    # ---- per-prompt fail tables ----
    def F(self, m, pi, b):
        key = (m, pi, b)
        if key not in self._F:
            l = self.lab[m][pi]
            cnt = np.bincount(l[l >= 0], minlength=self.M[pi])[: self.M[pi]] if self.M[pi] else np.zeros(0, int)
            self._F[key] = fail_all(self.n, cnt, b)
        return self._F[key]

    def counts_correct(self, m):
        return self.cor[m].sum(1)

    # ---- U-statistic grids ----
    def grid_table(self, ms, k, kind="cov", buds=None):
        """(P, len(buds)) per-prompt value of grids with budgets over members ms (disjoint pools)."""
        buds = list(buds) if buds is not None else list(compositions(k, len(ms)))
        P = len(self.ids)
        T = np.zeros((P, len(buds)))
        if kind == "pass":
            fc = {(m, b): fail_all(self.n, self.counts_correct(m), b) for m in ms for b in range(k + 1)}
            for bi, bud in enumerate(buds):
                f = np.ones(P)
                for m, b in zip(ms, bud):
                    f = f * fc[(m, b)]
                T[:, bi] = 1 - f
            return T, buds
        for pi in range(P):
            if not self.M[pi]:
                continue
            for bi, bud in enumerate(buds):
                f = np.ones(self.M[pi])
                for m, b in zip(ms, bud):
                    if b:
                        f = f * self.F(m, pi, b)
                T[pi, bi] = (1 - f).sum()
        return T, buds

    # ---- prefix grids ----
    def prefix(self, m, k, kind="cov", roles=None, base="base"):
        """(P,) value of the grid made of images j < k. roles (list 'B'/'L'): take `base` where B, m where L."""
        P = len(self.ids)
        out = np.zeros(P)
        for pi in range(P):
            labs, cors = [], []
            for j in range(k):
                src = base if (roles is not None and roles[j] == "B") else m
                labs.append(self.lab[src][pi][j]); cors.append(self.cor[src][pi][j])
            out[pi] = float(any(cors)) if kind == "pass" else len({l for l in labs if l >= 0})
        return out


# ------------------------------------------------------------------ selection + bootstrap
def choose_on_dev(T_dev: np.ndarray) -> int:
    return int(np.argmax(T_dev.mean(0)))


def boot_ci(x: np.ndarray, B: int = 1000, seed: int = 0, alpha: float = 0.05):
    """Mean and percentile CI of a per-prompt vector (paired differences: pass the difference vector)."""
    x = np.asarray(x, float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(x), size=(B, len(x)))
    bs = x[idx].mean(1)
    return dict(mean=float(x.mean()), lo=float(np.quantile(bs, alpha / 2)), hi=float(np.quantile(bs, 1 - alpha / 2)))
