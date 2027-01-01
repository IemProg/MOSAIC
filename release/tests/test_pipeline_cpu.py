"""CPU test of the end-to-end pipeline plumbing (work dir layout, id alignment, reference pairing) with a callable
verifier and modes='none' (no GPU stage is launched)."""
import json
import os

import numpy as np

from modecov import evaluate, evaluate_verdicts

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FIX = os.path.join(HERE, "tests", "fixtures")


def test_callable_verifier_matches_evaluate_verdicts(tmp_path):
    exp = [json.loads(l) for l in open(os.path.join(FIX, "expected.jsonl"))]
    # 4 images per prompt for 5 prompts, reusing fixture files; verdict = stored Soft-TIFA verdict of the file
    files = [os.path.join(FIX, r["file"]) for r in exp]
    truth = {os.path.join(FIX, r["file"]): r["softtifa_correct"] for r in exp}
    from modecov import prompts
    ids = [r["id"] for r in prompts.load("geneval150")][:5]
    imgs = {i: files[4 * k: 4 * k + 4] for k, i in enumerate(ids)}
    ref = {i: list(reversed(imgs[ids[4 - k]])) for k, i in enumerate(ids)}   # base images: another prompt's files
    ver = lambda path, meta: truth[path]
    res = evaluate(imgs, "geneval150", verifier=ver, modes="none", reference=ref, workdir=str(tmp_path), B=20, H=2)
    cS = np.array([[truth[p] for p in imgs[i]] for i in sorted(ids)])
    cC = np.array([[truth[p] for p in ref[i]] for i in sorted(ids)])
    want = evaluate_verdicts(cS, reference=dict(correct=cC), B=20, H=2)
    assert res["ids"] == sorted(ids)
    for k in range(1, 5):
        assert res["pass"][k] == want["pass"][k]
        assert res["coverage"][k] == want["coverage"][k]
    assert os.path.exists(os.path.join(tmp_path, "results", "user", "model", "geneval150_e2", "index", "000.jsonl"))
    assert res["provenance"]["prompts_sha256"].startswith("c2ba60c7")
