"""Provenance: package version, vendored-core code sha, frozen protocol hashes; protocol integrity check."""
from __future__ import annotations

import hashlib
import json
import os

PKG = os.path.dirname(os.path.abspath(__file__))
PROTO = os.path.join(PKG, "protocol")


def manifest():
    return json.load(open(os.path.join(PKG, "MANIFEST.json")))


def sha256_file(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def code_sha():
    """sha256 over (relative path + sha256) of every .py file of the installed package (sorted)."""
    files = []
    for d, _, fs in os.walk(PKG):
        for f in fs:
            if f.endswith(".py"):
                p = os.path.join(d, f)
                files.append((os.path.relpath(p, PKG), sha256_file(p)))
    return hashlib.sha256("".join(a + b for a, b in sorted(files)).encode()).hexdigest()


def check_protocol():
    """Recompute sha256 of every frozen protocol file; returns (ok, list of (file, expected, actual))."""
    man = manifest()
    bad = []
    for rel, h in man["protocol"].items():
        p = os.path.join(PROTO, rel)
        a = sha256_file(p) if os.path.exists(p) else None
        if a != h:
            bad.append((rel, h, a))
    return (not bad), bad


def package_provenance():
    from . import __version__
    man = manifest()
    return dict(package_version=__version__, package_code_sha=code_sha(), core_code_sha=man["core_code_sha"],
                modes_yaml_sha256=man["protocol"]["configs/modes.yaml"],
                audit_protocol_sha256=man["protocol"]["results/audit/PROTOCOL.md"])
