"""Run workstream A's E2 analyses (scripts/e2_frontier.py, scripts/analysis_q1.py, scripts/analysis_portfolio.py) UNCHANGED, but with image correctness
decided by a held-out verifier (default Soft-TIFA Qwen3-VL) instead of the GenEval detector. Modes stay protocol v1
(GenEval detections). Images without a held-out verdict are dropped (none for the E2 P0 members, all scored).

python -m mosaic.metrics.verifier_e2 --script e2_frontier|analysis_q1 --verifier softtifa_qwen3vl -- <script args>
"""
import argparse
import os
import runpy
import sys

from .. import analyze
from ..paths import ROOT
from .provenance import provenance
from .verifier_analysis import load_v

_orig = analyze.load_scores


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--script", required=True, choices=["e2_frontier", "analysis_q1", "analysis_portfolio"])
    ap.add_argument("--verifier", default="softtifa_qwen3vl")
    a, rest = ap.parse_known_args()
    rest = [x for x in rest if x != "--"]

    def patched(family, member, bench, score, tag=""):
        d = _orig(family, member, bench, score, tag)
        if score != "geneval":
            return d
        v = load_v(family, member, bench, a.verifier)
        if not v:
            raise SystemExit(f"no {a.verifier} scores for {member}")
        return {k: dict(r, correct=bool(v[k]["correct"])) for k, r in d.items() if k in v}

    if a.verifier != "geneval":          # geneval = no patch (known-answer check against A's outputs)
        analyze.load_scores = patched
    path = os.path.join(ROOT, "code", "scripts", f"{a.script}.py")
    sys.argv = [path] + rest
    print(f"[verifier_e2] {a.script} with correctness = {a.verifier}; provenance code_sha "
          f"{provenance([f'scripts/{a.script}.py'])['code_sha'][:12]}", flush=True)
    runpy.run_path(path, run_name="__main__")


if __name__ == "__main__":
    main()
