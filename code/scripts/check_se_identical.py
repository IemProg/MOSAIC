"""Verify that a rerun added only bootstrap-SE fields (workstream A, 2026-11-04).

python scripts/check_se_identical.py OLD.json NEW.json [OLD2 NEW2 ...]
Every value of OLD must be present and identical in NEW (floats compared exactly), ignoring provenance fields; NEW may add keys ending
in '_se', 'se' or 'n_boot'. Prints OK / the first differing paths per pair.
"""
import json
import math
import sys

SKIP = {"code_sha", "code_files", "command", "created", "provenance", "git_head", "heldout_code_sha"}


def cmp(a, b, path, out):
    if isinstance(a, dict):
        if not isinstance(b, dict):
            out.append(path); return
        for k, v in a.items():
            if k in SKIP:
                continue
            if k not in b:
                out.append(f"{path}/{k} (missing)"); continue
            cmp(v, b[k], f"{path}/{k}", out)
        for k in b:
            if k not in a and not (k.endswith("_se") or k in ("se", "n_boot")) and k not in SKIP:
                out.append(f"{path}/{k} (new key)")
    elif isinstance(a, list):
        if not isinstance(b, list) or len(a) != len(b):
            out.append(path); return
        for i, (x, y) in enumerate(zip(a, b)):
            cmp(x, y, f"{path}[{i}]", out)
    elif isinstance(a, float) and isinstance(b, float) and math.isnan(a) and math.isnan(b):
        return
    elif a != b:
        out.append(f"{path}: {a!r} -> {b!r}")
        if isinstance(a, (int, float)) and isinstance(b, (int, float)) and not isinstance(a, bool):
            MAXD[0] = max(MAXD[0], abs(a - b))


args = sys.argv[1:]
bad = 0
for o, n in zip(args[::2], args[1::2]):
    out = []
    MAXD = [0.0]
    cmp(json.load(open(o)), json.load(open(n)), "", out)
    print(("OK   " if not out else "DIFF ") + n + ("" if not out else f"  ({len(out)} paths, max |diff| {MAXD[0]:.4f}): " + "; ".join(out[:3])))
    bad += bool(out)
sys.exit(1 if bad else 0)
