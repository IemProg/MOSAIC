#!/usr/bin/env python
"""Vendor the evaluation logic of the research code into the release package WITHOUT forking it.

Every file listed in CORE is copied from <project>/code/mosaic/ to src/modecov/_core/ byte-for-byte, except for a
short, fixed list of string substitutions (SUBS) that only touch (a) the two default filesystem roots in paths.py
(which contain a local home directory) and (b) docstrings/comments that name internal projects (anonymity).
Protocol files and prompt sets are copied byte-for-byte into src/modecov/protocol/ (a self-contained MOSAIC_ROOT).

The manifest src/modecov/MANIFEST.json records sha256(source), sha256(vendored), the substitutions applied, and the
code_sha of the vendored core. tests/test_core_identical.py re-applies SUBS to the live sources and checks equality,
so any drift between the research code and the release is caught.

python tools/sync_core.py [--project /path/to/project] [--check]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PKG = os.path.join(HERE, "src", "modecov")
CORE_DIR = os.path.join(PKG, "_core")
PROTO_DIR = os.path.join(PKG, "protocol")

# mosaic files needed by the estimators, the mode protocol, the audit statistics and the verifier/featurizer
# entry points (no sampling code, no GenEval-detector / OCR scorers: those need their own environments).
CORE = [
    "__init__.py", "passk.py", "coverage.py", "modes.py", "io.py", "paths.py", "embed.py", "tags.py", "members.py",
    "seeding.py", "score_vqa.py",
    "backbones/__init__.py", "backbones/audit.py", "backbones/vlm_attrs.py",
    "metrics/__init__.py", "metrics/verifier_score.py",
]
# (file, old, new): applied in order; each `old` must occur in the source (else the sync fails loudly).
SUBS = [
    ("paths.py",
     'ROOT = os.environ.get("MOSAIC_ROOT") or _default_root()',
     'ROOT = os.environ.get("MOSAIC_ROOT") or os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "protocol")'),
    ("paths.py",
     'DATA = os.environ.get("MOSAIC_DATA") or _default_data(ROOT)',
     'DATA = os.environ.get("MOSAIC_DATA") or os.path.join(ROOT, "_data")'),
    ("__init__.py",
     "MOSAIC: budget-indexed sampling and grid calibration for text-to-image models.",
     "Vendored evaluation core (estimators, mode protocol, audit statistics, verifier entry points)."),
]
# protocol files (project-relative path -> same path under protocol/), byte-identical
PROTOCOL = [
    "configs/modes.yaml", "configs/modes_calibrated.json", "results/audit/PROTOCOL.md",
    "data/prompts/geneval200.jsonl", "data/prompts/geneval150_e2.jsonl", "data/prompts/diversity_v3.jsonl",
    "data/prompts/diversity_v3_100.jsonl", "data/prompts/ocr150.jsonl",
]


def sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def vendored_bytes(project: str, rel: str) -> tuple[bytes, bytes, list]:
    src = open(os.path.join(project, "code", "mosaic", rel), "rb").read()
    txt = src.decode()
    applied = []
    for f, old, new in SUBS:
        if f != rel:
            continue
        if old not in txt:
            raise SystemExit(f"sync_core: substitution source not found in {rel}: {old[:60]!r}")
        txt = txt.replace(old, new)
        applied.append([old, new])
    return src, txt.encode(), applied


def build(project: str, check: bool = False) -> dict:
    man = dict(project_layout="code/mosaic -> src/modecov/_core", core={}, protocol={})
    for rel in CORE:
        src, out, applied = vendored_bytes(project, rel)
        dst = os.path.join(CORE_DIR, rel)
        if check:
            if not os.path.exists(dst) or open(dst, "rb").read() != out:
                raise SystemExit(f"sync_core --check: {rel} differs from the live source (+SUBS); run tools/sync_core.py")
        else:
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            open(dst, "wb").write(out)
        man["core"][rel] = dict(source_sha256=sha(src), vendored_sha256=sha(out), substitutions=len(applied))
    for rel in PROTOCOL:
        b = open(os.path.join(project, rel), "rb").read()
        if rel == "results/audit/PROTOCOL.md":
            b = b.replace(b"gridport", b"mosaic")
        dst = os.path.join(PROTO_DIR, rel)
        if check:
            if not os.path.exists(dst) or open(dst, "rb").read() != b:
                raise SystemExit(f"sync_core --check: protocol file {rel} differs from the project copy")
        else:
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            open(dst, "wb").write(b)
        man["protocol"][rel] = sha(b)
    # same aggregation as mosaic.backbones.audit.code_provenance (sorted file + hash, sha256 of the concatenation)
    man["core_code_sha"] = sha("".join(f + d["source_sha256"] for f, d in sorted(man["core"].items())).encode())
    # the replaced text contains a local path / internal names: record only its hash (anonymity), plus the new text
    man["substitutions"] = [dict(file=f, old_sha256=sha(o.encode()), new=n) for f, o, n in SUBS]
    if not check:
        json.dump(man, open(os.path.join(PKG, "MANIFEST.json"), "w"), indent=1, sort_keys=True)
        with open(os.path.join(PROTO_DIR, "SHA256SUMS"), "w") as fh:
            for rel, h in sorted(man["protocol"].items()):
                fh.write(f"{h}  {rel}\n")
    return man


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--project", default=os.environ.get("MODECOV_PROJECT", os.path.dirname(HERE)))
    ap.add_argument("--check", action="store_true", help="verify only, write nothing")
    a = ap.parse_args(argv)
    man = build(a.project, a.check)
    print(f"{'checked' if a.check else 'synced'} {len(man['core'])} core files, {len(man['protocol'])} protocol files; "
          f"core_code_sha {man['core_code_sha'][:12]}")


if __name__ == "__main__":
    sys.exit(main())
