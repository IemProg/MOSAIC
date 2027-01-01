"""GPU test of the verifier / featurizer wrapper on 20 fixed images (tests/fixtures, built by tools/make_fixtures.py).

The wrapper (modecov.evaluate -> vendored mosaic entry points in a work directory) must reproduce the per-image
held-out Soft-TIFA verdicts stored for the paper (20/20) and the atoms up to batching noise, and the DINOv2
embeddings up to fp16 noise. Run: bash tools/gpu_verifier_test.sh (needs 1 GPU, Qwen3-VL-8B + DINOv2 weights).
"""
import json
import os

import numpy as np
import pytest

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FIX = os.path.join(HERE, "tests", "fixtures")
ATOM_TOL = 0.02        # batched first-token probabilities: padding / batch composition differs from the paper run
COS_MIN = 0.999        # fp16 DINOv2 embeddings


def _gpu():
    if os.environ.get("MODECOV_GPU_TEST") != "1":      # opt-in: never grab a shared/interactive GPU by accident
        return False
    try:
        import torch
        return torch.cuda.is_available()
    except Exception:
        return False


@pytest.mark.gpu
@pytest.mark.skipif(not _gpu(), reason="GPU test is opt-in: MODECOV_GPU_TEST=1 (tools/gpu_verifier_test.sh)")
def test_wrapper_reproduces_stored_verdicts(tmp_path):
    from modecov import evaluate
    exp = [json.loads(l) for l in open(os.path.join(FIX, "expected.jsonl"))]
    E = np.load(os.path.join(FIX, "expected_dinov2.npy"))
    report = dict(rows=[])
    for member in ("base", "geneval_nokl"):
        rows = [(i, r) for i, r in enumerate(exp) if r["member"] == member]
        imgs = {r["id"]: [os.path.join(FIX, r["file"])] for _, r in rows}
        wd = str(tmp_path / member)
        res = evaluate(imgs, "geneval150", verifier="softtifa", modes="dino", workdir=wd, B=10, H=2)
        sc = {r["id"]: r for r in map(json.loads, open(os.path.join(
            wd, "results", "metrics", "verifier", "scores", "user", "model", "geneval150_e2", "scores_softtifa_qwen3vl.jsonl")))}
        z = np.load(os.path.join(wd, "results", "user", "model", "geneval150_e2", "emb_dinov2.npz"))
        emb = {str(i): e.astype(np.float32) for i, e in zip(z["ids"], z["emb"])}
        for i, r in rows:
            got = sc[r["id"]]
            cos = float(emb[r["id"]] @ E[i] / np.linalg.norm(emb[r["id"]]) / np.linalg.norm(E[i]))
            report["rows"].append(dict(file=r["file"], correct_expected=r["softtifa_correct"], correct_got=got["correct"],
                                       max_atom_diff=float(np.max(np.abs(np.array(got["atoms"]) - np.array(r["softtifa_atoms"])))),
                                       dino_cos=cos))
        report[member] = dict(accuracy=res["accuracy"], provenance=res["provenance"])
    out = os.environ.get("MODECOV_GPU_REPORT")
    if out:
        json.dump(report, open(out, "w"), indent=1)
    agree = sum(r["correct_expected"] == r["correct_got"] for r in report["rows"])
    assert agree == 20, report
    assert max(r["max_atom_diff"] for r in report["rows"]) < ATOM_TOL, report
    assert min(r["dino_cos"] for r in report["rows"]) > COS_MIN, report
