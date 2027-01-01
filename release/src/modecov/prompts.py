"""Frozen prompt sets shipped with the package (byte-identical copies, sha256 in protocol/SHA256SUMS)."""
from __future__ import annotations

import hashlib
import json
import os

PROTO = os.path.join(os.path.dirname(os.path.abspath(__file__)), "protocol")
PROMPT_DIR = os.path.join(PROTO, "data", "prompts")

# public name -> (file stem, description). geneval150 = rows of geneval200 kept in the paper (index mod 8 < 6).
SETS = {
    "geneval150": ("geneval150_e2", "150 GenEval prompts (6 tags), compositional; held-out verifier Soft-TIFA atoms built from GenEval metadata"),
    "diversity_v3": ("diversity_v3", "150 under-specified prompts (PartiPrompts 100, DrawBench 30, GenEval2 20) with Soft-TIFA atoms"),
    "diversity_v3_100": ("diversity_v3_100", "100-prompt subset of diversity_v3 (index mod 3 != 2), used for 1024 px models"),
    "ocr150": ("ocr150", "150 Flow-GRPO text-rendering prompts with the longest targets"),
}


def resolve(spec):
    """'geneval150' | 'diversity_v3' | ... | path.jsonl -> (bench stem, rows)."""
    if spec in SETS:
        stem = SETS[spec][0]
        path = os.path.join(PROMPT_DIR, stem + ".jsonl")
    elif os.path.exists(str(spec)):
        path = str(spec)
        stem = os.path.splitext(os.path.basename(path))[0]
    else:
        raise ValueError(f"unknown prompt set {spec!r}; choose one of {sorted(SETS)} or a .jsonl path")
    rows = [json.loads(l) for l in open(path) if l.strip()]
    return stem, rows


def load(name):
    return resolve(name)[1]


def sha256_of(stem):
    p = os.path.join(PROMPT_DIR, stem + ".jsonl")
    if not os.path.exists(p):
        return None
    return hashlib.sha256(open(p, "rb").read()).hexdigest()
