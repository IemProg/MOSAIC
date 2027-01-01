"""GenEval150 and its fixed dev / test split (workstream C).

GenEval150 = the geneval200 prompts that E2 samples: shards 0..5 of the round-robin 8-way shard
(mosaic.io.shard), i.e. prompt positions p with p % 8 < 6. dev = 50 prompts, test = 100, stratified by
GenEval tag; inside each tag prompts are ordered by sha256(id) and every third goes to dev. Fixed before any
composition result was read; every knob (strength, share, tau, member) is chosen on dev and reported on test.
"""
from __future__ import annotations

import hashlib

from ..io import load_prompts


def geneval150(bench: str = "geneval200"):
    ps = load_prompts(bench)
    return [p for i, p in enumerate(ps) if i % 8 < 6]


def split_ids(bench: str = "geneval200"):
    ps = geneval150(bench) if bench == "geneval200" else load_prompts(bench)   # other benches: tests only
    by = {}
    for p in ps:
        by.setdefault(p["tag"], []).append(p["id"])
    dev, test = [], []
    for tag in sorted(by):
        ids = sorted(by[tag], key=lambda i: hashlib.sha256(("wsC-split-" + i).encode()).hexdigest())
        for r, i in enumerate(ids):
            (dev if r % 3 == 0 else test).append(i)
    return dict(dev=sorted(dev), test=sorted(test), all=sorted(dev + test))


def prompts_for(split: str, bench: str = "geneval200"):
    ids = set(split_ids(bench)[split])
    return [p for p in load_prompts(bench) if p["id"] in ids]
