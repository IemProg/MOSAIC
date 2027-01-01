"""End-to-end pipeline: images -> frozen verifier + mode featurizers (vendored entry points, unchanged) -> statistics.

The vendored research code expects the layout <ROOT>/data/prompts/<bench>.jsonl and
<ROOT>/results/<family>/<member>/<bench>/index/*.jsonl (rows {id, j, path}). We build that layout in a work
directory and call the original command-line entry points as subprocesses with MOSAIC_ROOT=<workdir>, so the
scoring logic is byte-identical to the one used for the paper (see MANIFEST.json).
"""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import tempfile

import numpy as np

from . import prompts as P
from .api import TAU_DINO, evaluate_verdicts
from ._core.backbones import vlm_attrs as va
from ._core.io import read_jsonl

FAMILY = "user"
VERIFIERS = ("softtifa", "vqascore_blip2")
MODES = ("auto", "dino", "vlm_attr", "vlm_attr_coarse", "none")
BLIP2_THR = 0.5   # pre-registered threshold (held-out verifier analysis)


def _run(mod, args, root, python):
    src = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))     # make `modecov` importable without install
    env = dict(os.environ, MOSAIC_ROOT=root, PYTHONNOUSERSITE="1",
               PYTHONPATH=os.pathsep.join([src] + [p for p in os.environ.get("PYTHONPATH", "").split(os.pathsep) if p]))
    cmd = [python or sys.executable, "-m", "modecov._core." + mod] + args
    print("[modecov] " + " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True, env=env)


def _materialise(images_by_prompt, ids, n, root, member):
    rows = []
    for i in ids:
        for j, im in enumerate(list(images_by_prompt[i])[:n]):
            if isinstance(im, (str, os.PathLike)):
                path = os.path.abspath(os.fspath(im))
            else:  # PIL image
                path = os.path.join(root, "images", member, i, f"{j:03d}.png")
                os.makedirs(os.path.dirname(path), exist_ok=True)
                im.save(path)
            rows.append(dict(id=i, j=j, path=path))
    return rows


def _by_key(rows):
    return {(r["id"], r["j"]): r for r in rows}


def run(images_by_prompt, prompts, verifier, modes, reference, workdir, k_max, B, H, seed, python):
    bench, meta_rows = P.resolve(prompts)
    meta = {r["id"]: r for r in meta_rows}
    has_vqa = all(r.get("vqa_list") for r in meta_rows)
    if modes == "auto":
        modes = "vlm_attr" if has_vqa else "dino"
    if modes not in MODES:
        raise ValueError(f"modes must be one of {MODES}")
    if not callable(verifier) and verifier not in VERIFIERS:
        raise ValueError(f"verifier must be one of {VERIFIERS} or a callable")
    sets = {"model": images_by_prompt}
    if reference is not None:
        sets["reference"] = reference
    ids = sorted(set(meta).intersection(*[set(s) for s in sets.values()]))
    if not ids:
        raise ValueError("no prompt id of the prompt set has images")
    n = min(len(list(s[i])) for s in sets.values() for i in ids)
    root = workdir or tempfile.mkdtemp(prefix="modecov_")
    os.makedirs(os.path.join(root, "data", "prompts"), exist_ok=True)
    with open(os.path.join(root, "data", "prompts", bench + ".jsonl"), "w") as f:
        for r in meta_rows:
            f.write(json.dumps(r) + "\n")
    rows = {}
    for m, s in sets.items():
        rows[m] = _materialise(s, ids, n, root, m)
        rd = os.path.join(root, "results", FAMILY, m, bench, "index")
        os.makedirs(rd, exist_ok=True)
        with open(os.path.join(rd, "000.jsonl"), "w") as f:
            for r in rows[m]:
                f.write(json.dumps(r) + "\n")
    members = ",".join(sets)
    rdir = lambda m: os.path.join(root, "results", FAMILY, m, bench)

    # ---- verifier
    verdict = {}
    if callable(verifier):
        for m in sets:
            verdict[m] = {(r["id"], r["j"]): bool(verifier(r["path"], meta[r["id"]])) for r in rows[m]}
        vname = getattr(verifier, "__name__", "callable")
    elif verifier == "softtifa" and has_vqa:
        _run("score_vqa", ["--family", FAMILY, "--members", members, "--bench", bench, "--task", "soft_tifa"], root, python)
        for m in sets:
            verdict[m] = {k: bool(r["correct"]) for k, r in _by_key(read_jsonl(os.path.join(rdir(m), "scores_vqa_soft_tifa.jsonl"))).items()}
        vname = "softtifa_qwen3vl (prompt vqa_list; mosaic.score_vqa)"
    else:
        vs = "softtifa_qwen3vl" if verifier == "softtifa" else "vqascore_blip2"
        _run("metrics.verifier_score", ["--family", FAMILY, "--bench", bench, "--members", members, "--verifiers", vs], root, python)
        for m in sets:
            p = os.path.join(root, "results", "metrics", "verifier", "scores", FAMILY, m, bench, f"scores_{vs}.jsonl")
            sc = _by_key(read_jsonl(p))
            verdict[m] = {k: (bool(r["correct"]) if vs == "softtifa_qwen3vl" else r["vqascore"] >= BLIP2_THR) for k, r in sc.items()}
        vname = vs + (" (atoms from GenEval metadata; mosaic.metrics.verifier_score)" if vs == "softtifa_qwen3vl" else f" (P(yes) >= {BLIP2_THR})")

    # ---- mode features
    keys, emb, tau = None, None, None
    if modes == "dino":
        _run("embed", ["--family", FAMILY, "--members", members, "--bench", bench, "--models", "dinov2"], root, python)
        emb, tau = {}, TAU_DINO
        for m in sets:
            z = np.load(os.path.join(rdir(m), "emb_dinov2.npz"), allow_pickle=False)
            E = {(str(i), int(j)): e for i, j, e in zip(z["ids"], z["js"], z["emb"].astype(np.float32))}
            emb[m] = np.stack([[E[(i, j)] for j in range(n)] for i in ids])
    elif modes.startswith("vlm_attr"):
        _run("backbones.vlm_attrs", ["--family", FAMILY, "--members", members, "--bench", bench], root, python)
        attrs = va.ATTRS_MAIN if modes == "vlm_attr" else va.ATTRS_COARSE
        keys = {}
        for m in sets:
            A = _by_key(read_jsonl(os.path.join(rdir(m), "scores_vlmattr.jsonl")))
            keys[m] = [[va.mode_key(A[(i, j)], attrs) for j in range(n)] for i in ids]

    cor = {m: np.array([[verdict[m][(i, j)] for j in range(n)] for i in ids]) for m in sets}
    ref = None
    if reference is not None:
        ref = dict(correct=cor["reference"], keys=None if keys is None else keys["reference"],
                   emb=None if emb is None else emb["reference"])
    res = evaluate_verdicts(cor["model"], None if keys is None else keys["model"], None if emb is None else emb["model"],
                            tau, reference=ref, ids=ids, k_max=k_max, B=B, H=H, seed=seed)
    from . import provenance
    res["provenance"] = dict(prompts=bench, prompts_sha256=P.sha256_of(bench), verifier=vname, modes=modes,
                             workdir=root, **provenance.package_provenance())
    res["ids"] = ids
    return res
