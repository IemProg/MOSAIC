import json
import os
import subprocess
import sys

import numpy as np

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ENV = dict(os.environ, PYTHONPATH=os.path.join(HERE, "src"))


def run(*args):
    return subprocess.run([sys.executable, "-m", "modecov.cli", *args], capture_output=True, text=True, env=ENV)


def test_protocol_check():
    r = run("protocol", "--check")
    assert r.returncode == 0 and "protocol OK" in r.stdout, r.stderr


def test_prompts_listing():
    r = run("prompts")
    assert r.returncode == 0
    for name in ("geneval150", "diversity_v3", "ocr150"):
        assert name in r.stdout


def test_scores_command(tmp_path):
    rng = np.random.default_rng(0)
    for name, p, nm in (("s.jsonl", 0.9, 1), ("c.jsonl", 0.7, 4)):
        with open(tmp_path / name, "w") as f:
            for i in range(10):
                for j in range(8):
                    f.write(json.dumps(dict(id=f"p{i}", j=j, correct=bool(rng.random() < p), mode=str(rng.integers(nm)))) + "\n")
    out = tmp_path / "r.json"
    r = run("scores", "--scores", str(tmp_path / "s.jsonl"), "--reference-scores", str(tmp_path / "c.jsonl"), "--B", "20", "--H", "2", "--out", str(out))
    assert r.returncode == 0, r.stderr
    d = json.load(open(out))
    assert d["P"] == 10 and d["n"] == 8 and "collapse_k" in d
