"""The vendored core equals the research code (+ documented substitutions) and the frozen protocol is intact."""
import hashlib
import json
import os
import subprocess
import sys

import pytest

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PKG = os.path.join(HERE, "src", "modecov")


def test_manifest_matches_vendored_files():
    man = json.load(open(os.path.join(PKG, "MANIFEST.json")))
    for rel, d in man["core"].items():
        b = open(os.path.join(PKG, "_core", rel), "rb").read()
        assert hashlib.sha256(b).hexdigest() == d["vendored_sha256"], rel


def test_protocol_hashes():
    from modecov.provenance import check_protocol
    ok, bad = check_protocol()
    assert ok, bad


def test_modes_yaml_is_frozen_v1():
    from modecov.provenance import manifest
    assert manifest()["protocol"]["configs/modes.yaml"] == "d28dd168de0a98795f84f0790107243b0295f779d5af5136aed2ee0682938ef4"


@pytest.mark.skipif(not os.path.isdir(os.path.join(os.path.dirname(HERE), "code", "mosaic")),
                    reason="research code tree not present (anonymous bundle)")
def test_vendored_equals_live_research_code():
    r = subprocess.run([sys.executable, os.path.join(HERE, "tools", "sync_core.py"), "--check"], capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr
