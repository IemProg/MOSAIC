#!/usr/bin/env python
"""Build the 20 fixed verifier-test images (tests/fixtures/) from the paper's SD3.5-M GenEval150 pools.

Rule (no hand-picking): for each member in (base, geneval_nokl), rank all (id, j<16) of geneval150 by
sha256("modecov-fixture|<member>|<id>|<j>") and take the first 5 judged correct and the first 5 judged incorrect by
the held-out Soft-TIFA verifier (one image per prompt id). Expected outputs = the stored per-image Soft-TIFA atoms /
verdicts and DINOv2 embeddings computed for the paper.
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import sys

import numpy as np

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PROJECT = os.environ.get("MOSAIC_ROOT", os.path.dirname(HERE))
OUT = os.path.join(HERE, "tests", "fixtures")


def rj(p):
    return [json.loads(l) for l in open(p) if l.strip()]


def main():
    ids = {r["id"] for r in rj(os.path.join(PROJECT, "data", "prompts", "geneval150_e2.jsonl"))}
    rows_out, embs = [], []
    os.makedirs(os.path.join(OUT, "images"), exist_ok=True)
    for m in ("base", "geneval_nokl"):
        rd = os.path.join(PROJECT, "results", "sd35m", m, "geneval200")
        idx = {}
        for f in sorted(os.listdir(os.path.join(rd, "index"))):
            for r in rj(os.path.join(rd, "index", f)):
                idx[(r["id"], r["j"])] = r
        sc = {(r["id"], r["j"]): r for r in rj(os.path.join(PROJECT, "results", "metrics", "verifier", "scores", "sd35m", m,
                                                             "geneval200", "scores_softtifa_qwen3vl.jsonl"))}
        z = np.load(os.path.join(rd, "emb_dinov2.npz"))
        E = {(str(i), int(j)): e for i, j, e in zip(z["ids"], z["js"], z["emb"].astype(np.float32))}
        cand = sorted([k for k in idx if k[0] in ids and k[1] < 16 and k in sc and k in E],
                      key=lambda k: hashlib.sha256(f"modecov-fixture|{m}|{k[0]}|{k[1]}".encode()).hexdigest())
        got = {True: [], False: []}
        used = set()
        for k in cand:
            c = bool(sc[k]["correct"])
            if len(got[c]) < 5 and k[0] not in used:
                got[c].append(k); used.add(k[0])
            if all(len(v) == 5 for v in got.values()):
                break
        for k in got[True] + got[False]:
            fn = f"{m}__{k[0]}__{k[1]:03d}.jpg"
            shutil.copyfile(idx[k]["path"], os.path.join(OUT, "images", fn))
            rows_out.append(dict(file="images/" + fn, member=m, id=k[0], j=k[1], softtifa_correct=bool(sc[k]["correct"]),
                                 softtifa_atoms=sc[k]["atoms"], questions=sc[k]["questions"],
                                 image_sha256=hashlib.sha256(open(idx[k]["path"], "rb").read()).hexdigest()))
            embs.append(E[k])
    with open(os.path.join(OUT, "expected.jsonl"), "w") as f:
        for r in rows_out:
            f.write(json.dumps(r) + "\n")
    np.save(os.path.join(OUT, "expected_dinov2.npy"), np.stack(embs).astype(np.float32))
    print(f"{len(rows_out)} fixtures, correct {sum(r['softtifa_correct'] for r in rows_out)}")


if __name__ == "__main__":
    sys.exit(main())
