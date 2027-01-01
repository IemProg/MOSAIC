"""code_sha + command for every summary.json (PLAN_v3 §6)."""
import hashlib
import os
import sys

from ..paths import ROOT


def provenance(extra_files=()):
    """sha256 of every mosaic/*.py, mosaic/metrics/*.py, scripts/pilot_ci.py (+ extra) and the exact command."""
    code = os.path.join(ROOT, "code")
    files = sorted(set([os.path.join("mosaic", f) for f in os.listdir(os.path.join(code, "mosaic")) if f.endswith(".py")]
                       + [os.path.join("mosaic", "metrics", f) for f in os.listdir(os.path.join(code, "mosaic", "metrics"))
                          if f.endswith(".py")] + ["scripts/pilot_ci.py"] + list(extra_files)))
    shas = {f: hashlib.sha256(open(os.path.join(code, f), "rb").read()).hexdigest() for f in files
            if os.path.exists(os.path.join(code, f))}
    agg = hashlib.sha256("".join(f + shas[f] for f in sorted(shas)).encode()).hexdigest()
    return dict(code_sha=agg, code_files=shas, command=" ".join([os.path.basename(sys.executable)] + sys.argv))
