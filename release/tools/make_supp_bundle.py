#!/usr/bin/env python
"""Assemble the anonymous supplementary bundle release/supp_bundle/ (<= 100 MB) and check it.

MOSAIC_ROOT=<project> python tools/make_supp_bundle.py [--no-export]
Copies the installable package (no caches), docs, tests with the 20 fixture images, leaderboard and repro report;
exports per-image verdicts + mode labels of every audited pair (tools/export_verdicts.py); runs tools/anon_check.py.
Excluded on purpose: NAMES.md, RESUME.md and DEV_TOOLS (they run only inside the authors' tree).
"""
from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(HERE, "supp_bundle")
FILES = ["pyproject.toml", "LICENSE", "README.md", "DATASHEET.md", "LICENSES.md"]
DIRS = ["src", "tools", "tests", "leaderboard"]
REPRO = ["repro/REPRO_REPORT.md", "repro/repro.json", "repro/bundle_check.log"]
IGNORE = shutil.ignore_patterns("__pycache__", "*.pyc", ".pytest_cache", "*.egg-info", "verifier_test")
# tools that only run inside the authors' research tree (they name local paths / internal projects): not shipped
DEV_TOOLS = ["sync_core.py", "anon_check.py", "make_fixtures.py", "export_verdicts.py", "reproduce_audit.py",
             "make_supp_bundle.py", "gpu_verifier_test.sh"]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-export", action="store_true")
    a = ap.parse_args(argv)
    data = os.path.join(OUT, "data")
    for e in os.listdir(OUT) if os.path.isdir(OUT) else []:
        if e != "data":
            p = os.path.join(OUT, e)
            shutil.rmtree(p) if os.path.isdir(p) else os.remove(p)
    os.makedirs(OUT, exist_ok=True)
    for f in FILES:
        shutil.copy2(os.path.join(HERE, f), OUT)
    for d in DIRS:
        shutil.copytree(os.path.join(HERE, d), os.path.join(OUT, d), ignore=IGNORE)
    for t in DEV_TOOLS:
        p = os.path.join(OUT, "tools", t)
        if os.path.exists(p):
            os.remove(p)
    os.makedirs(os.path.join(OUT, "repro"), exist_ok=True)
    for f in REPRO:
        if os.path.exists(os.path.join(HERE, f)):
            shutil.copy2(os.path.join(HERE, f), os.path.join(OUT, f))
    if not a.no_export:
        if os.path.isdir(data):
            shutil.rmtree(data)
        subprocess.run([sys.executable, os.path.join(HERE, "tools", "export_verdicts.py"), "--out", data], check=True)
    r = subprocess.run([sys.executable, os.path.join(HERE, "tools", "anon_check.py"), OUT, "--budget_mb", "100"])
    print("supp bundle", "OK" if r.returncode == 0 else "FAILED CHECK", OUT)
    return r.returncode


if __name__ == "__main__":
    sys.exit(main())
