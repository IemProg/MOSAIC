#!/usr/bin/env python
"""Export compact per-image verdicts + pooled mode labels of every audited pair (for the supp / public release).

For pair P, writes <out>/<P>/{S,C}.jsonl.gz with one row per image:
  {"id", "j", "correct": <training/primary verifier>, "modes": {def: label or -1},
   "correct_heldout": <Soft-TIFA, GenEval pairs>, "modes_heldout": {"dino_only": label or -1}}
Labels are the integer pooled mode labels of mosaic.modes.mode_labels (first-occurrence order over S then C), so
evaluate_verdicts(correct, keys=labels) reproduces the audit's coverage tables bit-for-bit without the embeddings
(tools/reproduce_from_bundle.py). Also copies summary.json (minus local paths in `models`).

MOSAIC_ROOT=<project> python tools/export_verdicts.py --out supp_bundle/data
"""
from __future__ import annotations

import argparse
import glob
import gzip
import json
import os
import sys

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PROJECT = os.environ.setdefault("MOSAIC_ROOT", os.path.dirname(HERE))
sys.path.insert(0, os.path.join(HERE, "src"))

import numpy as np  # noqa: E402

from modecov._core import modes as md  # noqa: E402
from modecov._core.backbones import audit as A  # noqa: E402
from modecov._core.backbones import vlm_attrs as va  # noqa: E402


def labels_for(ids, keys, emb, tau):
    """keys[m] P x n (None = not correct) -> labels[m] (P, n) ints, -1 = no mode (exactly audit.mode_prompts)."""
    out = {m: [] for m in ("S", "C")}
    for i in range(len(ids)):
        lab = md.mode_labels({m: keys[m][i] for m in ("S", "C")}, {m: emb[m][i] for m in ("S", "C")} if emb is not None else None, tau)
        for m in ("S", "C"):
            out[m].append(lab[m].tolist())
    return out


def scrub(o):
    if isinstance(o, dict):
        return {k: scrub(v) for k, v in o.items() if not (k == "path" or (isinstance(v, str) and os.path.isabs(v)))}
    if isinstance(o, list):
        return [scrub(v) for v in o]
    return o


def export(name, out):
    spec = A.PAIRS[name]
    fam, ver = spec["family"], spec["ver"]
    mem = {r: A.load_member(fam, *spec[r], ver) for r in ("S", "C")}
    meta = {p["id"]: p for p in A.load_prompts(spec["meta"])}
    keep = {p["id"] for p in A.load_prompts(spec["ids"])} if spec["ids"] else set(meta)
    js = list(range(A.N))
    ids = sorted(i for i in keep if all((i, j) in mem[r]["sc"] for r in ("S", "C") for j in js))
    rows = {r: [[mem[r]["sc"][(i, j)] for j in js] for i in ids] for r in ("S", "C")}
    cor = {r: np.array([[bool(x["correct"]) for x in rr] for rr in rows[r]]) for r in ("S", "C")}
    E = None
    if mem["S"]["emb"] is not None and mem["C"]["emb"] is not None:
        E = {r: np.stack([[mem[r]["emb"][(i, j)] for j in js] for i in ids]) for r in ("S", "C")}
    corkeys = lambda c: {r: [["c" if x else None for x in row] for row in c[r]] for r in ("S", "C")}
    defs = {}
    if ver == "geneval":
        defs["modes_v1_nobg"] = labels_for(ids, {r: [[md.geneval_mode_key(meta[i], x) for x in rr] for i, rr in zip(ids, rows[r])] for r in ("S", "C")}, None, None)
    if ver == "ocr" and E is not None:
        defs["modes_v1"] = labels_for(ids, {r: [[md.ocr_mode_key(x) for x in rr] for rr in rows[r]] for r in ("S", "C")}, E, A.TAU_OCR)
    if ver == "softtifa" and all((i, j) in mem[r]["attrs"] for r in ("S", "C") for i in ids for j in js):
        for nm, attrs in (("vlm_attr", va.ATTRS_MAIN), ("vlm_attr_coarse", va.ATTRS_COARSE)):
            defs[nm] = labels_for(ids, {r: [[va.mode_key(mem[r]["attrs"][(i, j)], attrs) if cor[r][ii, j] else None for j in js]
                                            for ii, i in enumerate(ids)] for r in ("S", "C")}, None, None)
    if E is not None:
        defs["dino_only"] = labels_for(ids, corkeys(cor), E, A.TAU_DINO)
    held = None
    if ver == "geneval" and E is not None:
        hv = {r: A.heldout_verifier(fam, *spec[r]) for r in ("S", "C")}
        if all(all((i, j) in hv[r] for i in ids for j in js) for r in ("S", "C")):
            hcor = {r: np.array([[bool(hv[r][(i, j)]["correct"]) for j in js] for i in ids]) for r in ("S", "C")}
            held = (hcor, labels_for(ids, corkeys(hcor), E, A.TAU_DINO))
    d = os.path.join(out, name)
    os.makedirs(d, exist_ok=True)
    for r in ("S", "C"):
        with gzip.open(os.path.join(d, f"{r}.jsonl.gz"), "wt") as f:
            for ii, i in enumerate(ids):
                for j in js:
                    row = dict(id=i, j=j, correct=bool(cor[r][ii, j]), modes={nm: L[r][ii][j] for nm, L in defs.items()})
                    if held is not None:
                        row["correct_heldout"] = bool(held[0][r][ii, j])
                        row["modes_heldout"] = {"dino_only": held[1][r][ii][j]}
                    f.write(json.dumps(row) + "\n")
    s = json.load(open(os.path.join(PROJECT, "results", "audit", name, "summary.json")))
    json.dump(scrub(s), open(os.path.join(d, "summary.json"), "w"), indent=1)
    return len(ids), list(defs), held is not None


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    for p in sorted(glob.glob(os.path.join(PROJECT, "results", "audit", "*", "summary.json"))):
        name = os.path.basename(os.path.dirname(p))
        if name in A.PAIRS:
            P, defs, h = export(name, a.out)
            print(f"{name}: P={P} defs={defs} heldout={h}", flush=True)


if __name__ == "__main__":
    main()
