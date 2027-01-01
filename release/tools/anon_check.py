#!/usr/bin/env python
"""Anonymity + size check of a directory (the supplementary bundle). Exit 1 on any hit or if over budget.

python tools/anon_check.py supp_bundle [--budget_mb 100]
Patterns: author / account names, local paths, e-mail addresses, institution, internal project names that could link
to other submissions, and our HF org names. Binary files are checked by name only (images: EXIF/comments too).
"""
from __future__ import annotations

import argparse
import os
import re
import sys

PATTERNS = [
    r"/[h]ome/", r"/[u]sers?/", r"@gmail", r"@[a-z0-9-]+\.(fr|edu|com|org)\b",
]
if os.environ.get("ANON_EXTRA_PATTERNS"):
    PATTERNS.extend(p for p in os.environ["ANON_EXTRA_PATTERNS"].split("|") if p)
TEXT_EXT = {".py", ".md", ".txt", ".json", ".jsonl", ".yaml", ".yml", ".toml", ".tex", ".sh", ".cfg", ".csv", ""}


def scan(root):
    hits = []
    rx = re.compile("|".join(PATTERNS), re.I)
    total = 0
    for d, _, fs in os.walk(root):
        for f in fs:
            p = os.path.join(d, f)
            total += os.path.getsize(p)
            rel = os.path.relpath(p, root)
            if rx.search(rel):
                hits.append((rel, 0, "filename"))
            ext = os.path.splitext(f)[1].lower()
            if f.endswith(".gz"):
                import gzip
                data = gzip.open(p, "rt", errors="replace").read()
            elif ext in TEXT_EXT:
                data = open(p, errors="replace").read()
            elif ext in {".jpg", ".jpeg", ".png", ".npy", ".npz"}:
                data = open(p, "rb").read().decode("latin-1")      # EXIF / text chunks / pickled strings
            else:
                data = open(p, "rb").read().decode("latin-1")
            for m in rx.finditer(data):
                line = data.count("\n", 0, m.start()) + 1
                hits.append((rel, line, data[max(0, m.start() - 40): m.end() + 40].replace("\n", " ")))
    return hits, total


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("root")
    ap.add_argument("--budget_mb", type=float, default=100)
    a = ap.parse_args(argv)
    hits, total = scan(a.root)
    for h in hits[:200]:
        print("HIT", *h)
    mb = total / 2 ** 20
    print(f"{len(hits)} anonymity hits; size {mb:.1f} MB (budget {a.budget_mb} MB)")
    return 1 if hits or mb > a.budget_mb else 0


if __name__ == "__main__":
    sys.exit(main())
