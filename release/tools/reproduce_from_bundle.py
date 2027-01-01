#!/usr/bin/env python
"""Reproduce every audit number from the released per-image verdicts and mode labels (CPU, no images, no GPU).

python tools/reproduce_from_bundle.py [--data data] [--pair NAME]
For each data/<pair>/{S,C}.jsonl.gz + summary.json: recompute pass@k, coverage@k (every mode definition), collapse k,
pass-loss k, MOSAIC held-out gains and grid accuracies with modecov.evaluate_verdicts and compare with summary.json
exactly (tolerance 0). B and H are taken from the command recorded in summary.json (the paper uses B=1000, H=10).
"""
from __future__ import annotations

import argparse
import glob
import gzip
import json
import os
import re
import sys

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(HERE, "src"))

import numpy as np  # noqa: E402

from modecov import evaluate_verdicts  # noqa: E402
from modecov._core.backbones.audit import _jsonable  # noqa: E402


def diff(a, b, path=""):
    out, n = [], 0
    if isinstance(a, dict) and isinstance(b, dict):
        for k in sorted(set(a) | set(b)):
            if k not in a or k not in b:
                out.append((path + "/" + k, k in a, k in b)); continue
            o, c = diff(a[k], b[k], path + "/" + k); out += o; n += c
    elif isinstance(a, list) and isinstance(b, list) and len(a) == len(b):
        for i, (x, y) in enumerate(zip(a, b)):
            o, c = diff(x, y, f"{path}[{i}]"); out += o; n += c
    else:
        n += 1
        if a != b:
            out.append((path, a, b))
    return out, n


def load(p):
    rows = [json.loads(l) for l in gzip.open(p, "rt")]
    ids = sorted({r["id"] for r in rows})
    n = max(r["j"] for r in rows) + 1
    by = {(r["id"], r["j"]): r for r in rows}
    return ids, n, by


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=os.path.join(HERE, "data"))
    ap.add_argument("--pair", action="append", default=[])
    a = ap.parse_args(argv)
    ok_all = True
    for d in sorted(glob.glob(os.path.join(a.data, "*", "summary.json"))):
        d = os.path.dirname(d); name = os.path.basename(d)
        if a.pair and name not in a.pair:
            continue
        s = json.load(open(os.path.join(d, "summary.json")))
        B = int((re.search(r"--B (\d+)", s["command"]) or [0, 1000])[1]); H = int((re.search(r"--H (\d+)", s["command"]) or [0, 10])[1])
        ids, n, S = load(os.path.join(d, "S.jsonl.gz")); _, _, C = load(os.path.join(d, "C.jsonl.gz"))
        mat = lambda D, f: [[f(D[(i, j)]) for j in range(n)] for i in ids]
        cS, cC = np.array(mat(S, lambda r: r["correct"])), np.array(mat(C, lambda r: r["correct"]))
        mism, cnt, pas = [], 0, None
        for nm in S[(ids[0], 0)]["modes"]:
            kS, kC = mat(S, lambda r: r["modes"][nm]), mat(C, lambda r: r["modes"][nm])
            r = json.loads(json.dumps(_jsonable(evaluate_verdicts(cS, kS, reference=dict(correct=cC, keys=kC), ids=ids, B=B, H=H, seed=0))))
            pas = r
            for x, y, p in ((s["coverage"][nm], r["coverage"], f"/coverage/{nm}"), (s["collapse_k"][nm], r["collapse_k"], f"/collapse_k/{nm}"),
                            (s["n_modes"][nm], r["n_modes_pooled"], f"/n_modes/{nm}")):
                o, c = diff(x, y, p); mism += o; cnt += c
        for k in ("pass", "pass_loss_k", "accuracy"):
            o, c = diff(s[k], pas[k], "/" + k); mism += o; cnt += c
        if "heldout_verifier" in s and "correct_heldout" in S[(ids[0], 0)]:
            h = s["heldout_verifier"]
            hS, hC = np.array(mat(S, lambda r: r["correct_heldout"])), np.array(mat(C, lambda r: r["correct_heldout"]))
            kS, kC = mat(S, lambda r: r["modes_heldout"]["dino_only"]), mat(C, lambda r: r["modes_heldout"]["dino_only"])
            r1 = json.loads(json.dumps(_jsonable(evaluate_verdicts(hS, reference=dict(correct=hC), ids=ids, B=B, H=H, seed=0, grid_acc=False))))
            r2 = json.loads(json.dumps(_jsonable(evaluate_verdicts(hS, kS, reference=dict(correct=hC, keys=kC), ids=ids, B=B, H=H, seed=0, grid_acc=False))))
            for x, y, p in ((h["pass"], r1["pass"], "/heldout/pass"), (h["pass_loss_k"], r1["pass_loss_k"], "/heldout/pass_loss_k"),
                            (h["accuracy"], r1["accuracy"], "/heldout/accuracy"), (h["coverage_dino_only"], r2["coverage"], "/heldout/coverage"),
                            (h["collapse_k_dino_only"], r2["collapse_k"], "/heldout/collapse_k")):
                o, c = diff(x, y, p); mism += o; cnt += c
        ok_all &= not mism
        print(f"{name}: B={B} H={H} {cnt} numbers compared, {len(mism)} mismatches {'EXACT' if not mism else mism[:5]}", flush=True)
    print("ALL EXACT" if ok_all else "MISMATCHES FOUND")
    return 0 if ok_all else 1


if __name__ == "__main__":
    sys.exit(main())
