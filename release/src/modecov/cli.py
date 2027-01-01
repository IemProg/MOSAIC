"""Command line interface.

modecov eval --images DIR --prompts geneval150|diversity_v3|diversity_v3_100|ocr150 --verifier softtifa
             [--reference DIR] [--modes auto|dino|vlm_attr|vlm_attr_coarse|none] [--workdir W] [--out result.json]
    DIR layout: DIR/<prompt_id>/<j>.{png,jpg,jpeg,webp}, the same n images per prompt (sorted by j).
modecov scores --scores S.jsonl [--reference-scores C.jsonl]   CPU statistics from precomputed per-image rows
    rows {id, j, correct[, mode]}; `mode` (any string) is the discrete mode key of a correct image.
modecov protocol [--check]                                       print / verify the frozen protocol hashes
modecov prompts [NAME]                                           list prompt sets / print one
modecov leaderboard --summaries DIR [--out DIR] [--debt FILE]    leaderboard (markdown + LaTeX) from audit summaries
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys

import numpy as np

IMG_EXT = (".png", ".jpg", ".jpeg", ".webp")


def _scan(d):
    out = {}
    for pid in sorted(os.listdir(d)):
        p = os.path.join(d, pid)
        if not os.path.isdir(p):
            continue
        fs = [f for f in os.listdir(p) if f.lower().endswith(IMG_EXT)]
        num = lambda f: int(re.sub(r"\D", "", os.path.splitext(f)[0]) or 0)
        out[pid] = [os.path.join(p, f) for f in sorted(fs, key=num)]
    return out


def _summary_lines(res):
    L = []
    ks = [k for k in (1, 2, 4, 8, 16) if k in res["K"]]
    if "pass_at_k" in res:
        L.append(f"accuracy {res['accuracy']:.3f}  (P={res['P']}, n={res['n']}, pooled modes {res['n_modes_pooled']:.2f})")
        for k in ks:
            p, c = res["pass_at_k"][k], res["coverage_at_k"][k]
            L.append(f"k={k:2d}  pass@k {p['value']:.3f} [{p['ci'][0]:.3f},{p['ci'][1]:.3f}]  coverage@k {c['value']:.3f} [{c['ci'][0]:.3f},{c['ci'][1]:.3f}]")
    else:
        L.append(f"accuracy S {res['accuracy']['S']:.3f} / C {res['accuracy']['C']:.3f}; collapse k = {res['collapse_k']}, pass-loss k = {res['pass_loss_k']}")
        for k in ks:
            p, c = res["pass"][k], res["coverage"][k]
            L.append(f"k={k:2d}  pass@k S {p['S']:.3f} C {p['C']:.3f} diff {p['diff']:+.3f} [{p['diff_ci'][0]:+.3f},{p['diff_ci'][1]:+.3f}]   "
                     f"coverage@k S {c['S']:.3f} C {c['C']:.3f} diff {c['diff']:+.3f} [{c['diff_ci'][0]:+.3f},{c['diff_ci'][1]:+.3f}]")
    return "\n".join(L)


def _load_scores(path, ids=None):
    rows = [json.loads(l) for l in open(path) if l.strip()]
    by = {}
    for r in rows:
        by.setdefault(r["id"], {})[int(r["j"])] = r
    return by


def cmd_eval(a):
    from .api import evaluate
    imgs = _scan(a.images)
    ref = _scan(a.reference) if a.reference else None
    res = evaluate(imgs, a.prompts, verifier=a.verifier, modes=a.modes, reference=ref, workdir=a.workdir,
                   k_max=a.k_max, B=a.B, H=a.H, seed=a.seed, python=a.python)
    _write(res, a.out)


def cmd_scores(a):
    from .api import evaluate_verdicts
    from .provenance import package_provenance
    S = _load_scores(a.scores)
    C = _load_scores(a.reference_scores) if a.reference_scores else None
    ids = sorted(set(S) & set(C)) if C else sorted(S)
    n = min(len(S[i]) for i in ids) if not C else min(min(len(S[i]), len(C[i])) for i in ids)
    def mats(D):
        cor = np.array([[bool(D[i][j]["correct"]) for j in range(n)] for i in ids])
        has_mode = all("mode" in D[i][j] for i in ids for j in range(n))
        keys = [[D[i][j].get("mode") for j in range(n)] for i in ids] if has_mode else None
        return cor, keys
    cS, kS = mats(S)
    ref = None
    if C:
        cC, kC = mats(C)
        if (kS is None) != (kC is None):
            raise SystemExit("either both or neither score files must carry `mode`")
        ref = dict(correct=cC, keys=kC)
    res = evaluate_verdicts(cS, kS, reference=ref, ids=ids, k_max=a.k_max, B=a.B, H=a.H, seed=a.seed)
    res["provenance"] = dict(scores=os.path.basename(a.scores), **package_provenance())
    _write(res, a.out)


def _write(res, out):
    from ._core.backbones.audit import _jsonable
    print(_summary_lines(res))
    if out:
        json.dump(_jsonable(res), open(out, "w"), indent=1)
        print(f"wrote {out}")


def cmd_protocol(a):
    from .provenance import check_protocol, manifest, package_provenance
    man = manifest()
    for rel, h in sorted(man["protocol"].items()):
        print(f"{h}  {rel}")
    print(json.dumps(package_provenance(), indent=1))
    if a.check:
        ok, bad = check_protocol()
        if not ok:
            for b in bad:
                print("MISMATCH", *b)
            sys.exit(1)
        print("protocol OK")


def cmd_prompts(a):
    from . import prompts as P
    if not a.name:
        for k, (stem, d) in P.SETS.items():
            print(f"{k:18s} {len(P.load(k)):4d}  sha256 {P.sha256_of(stem)[:12]}  {d}")
        return
    for r in P.load(a.name):
        print(json.dumps(r))


def cmd_leaderboard(a):
    from .leaderboard import build
    build(a.summaries, a.out, getattr(a, "debt", None), getattr(a, "se", None))


def main(argv=None):
    ap = argparse.ArgumentParser(prog="modecov", description="correct-mode coverage@k benchmark")
    sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("eval", help="end-to-end evaluation of an image directory (GPU)")
    e.add_argument("--images", required=True)
    e.add_argument("--prompts", required=True)
    e.add_argument("--verifier", default="softtifa", choices=["softtifa", "vqascore_blip2"])
    e.add_argument("--modes", default="auto", choices=["auto", "dino", "vlm_attr", "vlm_attr_coarse", "none"])
    e.add_argument("--reference", default=None, help="image directory of the base model (same prompts, paired seeds)")
    e.add_argument("--workdir", default=None)
    e.add_argument("--python", default=None, help="interpreter for the GPU stages (default: this one)")
    s = sub.add_parser("scores", help="statistics from precomputed per-image verdicts (CPU)")
    s.add_argument("--scores", required=True)
    s.add_argument("--reference-scores", dest="reference_scores", default=None)
    for p in (e, s):
        p.add_argument("--k-max", dest="k_max", type=int, default=None)
        p.add_argument("--B", type=int, default=1000)
        p.add_argument("--H", type=int, default=10)
        p.add_argument("--seed", type=int, default=0)
        p.add_argument("--out", default=None)
    pr = sub.add_parser("protocol")
    pr.add_argument("--check", action="store_true")
    pp = sub.add_parser("prompts")
    pp.add_argument("name", nargs="?")
    lb = sub.add_parser("leaderboard")
    lb.add_argument("--summaries", required=True, help="directory with <pair>/summary.json (e.g. results/audit)")
    lb.add_argument("--out", default="leaderboard")
    lb.add_argument("--debt", default=None, help="optional debt.json (variety debt at k = 8, restricted prompts)")
    lb.add_argument("--se", default=None, help="optional dir of <pair>.json bootstrap-SE sidecars (replayed audit bootstrap)")
    a = ap.parse_args(argv)
    {"eval": cmd_eval, "scores": cmd_scores, "protocol": cmd_protocol, "prompts": cmd_prompts,
     "leaderboard": cmd_leaderboard}[a.cmd](a)


if __name__ == "__main__":
    main()
