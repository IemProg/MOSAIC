"""jsonl helpers and prompt loading."""
from __future__ import annotations

import glob
import json
import os


def read_jsonl(path):
    out = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                try:
                    out.append(json.loads(line))
                except json.JSONDecodeError:  # truncated last line of a killed job
                    pass
    return out


def read_jsonl_glob(pattern):
    rows = []
    for p in sorted(glob.glob(pattern)):
        rows += read_jsonl(p)
    return rows


def append_jsonl(path, rows):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "a") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
        f.flush()
        os.fsync(f.fileno())


def load_prompts(bench: str):
    from .paths import PROMPTS
    p = bench if bench.endswith(".jsonl") else os.path.join(PROMPTS, bench + ".jsonl")
    return read_jsonl(p)


def shard(items, spec: str | None):
    """spec 'i/N' -> items[i::N] (round-robin keeps categories balanced across shards)."""
    if not spec:
        return items
    i, n = (int(x) for x in spec.split("/"))
    assert 0 <= i < n
    return items[i::n]
