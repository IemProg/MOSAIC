"""C1 (reviewer round 2026-11-13): audit at ONE pre-specified k (default 8) with Holm correction across the 12 primary pairs.
mosaic env, CPU only:  PYTHONNOUSERSITE=1 python code/scripts/review_checks/c1_audit_holm.py [--k 8] [--B 20000]
-> results/review_checks/c1_audit_holm.json

Per-prompt tables are rebuilt by mosaic.backbones.audit.analyze_pair UNCHANGED (same data, verifier, mode keys, seeds j<16); only
summarize_tables is replaced by a capture stub (point estimates only) so the expensive held-out mixing bootstrap is skipped. Then, for
each table (pass@k, every mode definition, held-out Soft-TIFA pass@k and DINOv2 modes), tuned - base at k uses T[k][:, k] - T[k][:, 0]
(all-tuned vs all-base grid; identical to summary.json 'diff'). Paired prompt bootstrap (B draws, seed 0) -> two-sided p =
min(1, 2 * min((#d<=0 + 1)/(B+1), (#d>=0 + 1)/(B+1))); also the normal-approximation p from the bootstrap SE. Holm (alpha 0.05)
over the 12 primary pairs, separately per metric/definition family.
"""
import argparse
import hashlib
import json
import os
import sys

import numpy as np
from scipy.stats import norm

HERE = os.path.dirname(os.path.abspath(__file__))
CODE = os.path.dirname(os.path.dirname(HERE))
ROOT = os.path.dirname(CODE)
sys.path.insert(0, CODE)
from mosaic.backbones import audit as A  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--k", type=int, default=8)
ap.add_argument("--B", type=int, default=20000)
a_ = ap.parse_args()
K0 = a_.k
PRIMARY = ["flux-geneval", "flux-ocr", "flux-pick", "flux-prefgrpo", "flux-srpo", "sd35-geneval-kl", "sd35-geneval-nokl",
           "sd35-geneval2-dppo", "sd35-ocr-kl", "sd35-pick-kl", "sd35-pick-nokl", "sdxl-dpo"]
SECONDARY = ["flux-geneval-300", "sd35-nft-div", "sd35-nft-geneval"]

CAP = []


def _stub(T, K, B, H, seed, A=None):
    CAP.append({k: np.asarray(T[k], float) for k in K})
    return {k: dict(S=float(T[k][:, k].mean()), C=float(T[k][:, 0].mean()), diff=float((T[k][:, k] - T[k][:, 0]).mean()),
                    diff_ci=[0.0, 0.0], mosaic_gain_ci=[0.0, 0.0], mosaic_heldout_gain=0.0) for k in K}


A.summarize_tables = _stub


def test(d, B, seed=0):
    rng = np.random.default_rng(seed)
    P = len(d)
    bs = np.array([d[rng.integers(0, P, P)].mean() for _ in range(B)])
    lo, hi = np.quantile(bs, [0.025, 0.975])
    p_boot = min(1.0, 2 * min((np.sum(bs <= 0) + 1) / (B + 1), (np.sum(bs >= 0) + 1) / (B + 1)))
    se = float(np.std(bs, ddof=1))
    p_norm = float(2 * norm.sf(abs(d.mean()) / se)) if se > 0 else (0.0 if d.mean() != 0 else 1.0)
    return dict(diff=float(d.mean()), se=se, ci=[float(lo), float(hi)], p_boot=float(p_boot), p_norm=p_norm, P=int(P))


def holm(ps, alpha=0.05):
    m = len(ps)
    order = np.argsort(ps)
    adj = np.empty(m)
    run = 0.0
    for r, i in enumerate(order):
        run = max(run, min(1.0, (m - r) * ps[i]))
        adj[i] = run
    return adj


res = dict(k=K0, B=a_.B, primary=PRIMARY, secondary=SECONDARY, pairs={})
for name in PRIMARY + SECONDARY:
    CAP.clear()
    r = A.analyze_pair(name, B=1, H=1)
    labels = ["pass"] + [f"coverage/{nm}" for nm in r["coverage"]]
    if "heldout_verifier" in r:
        labels += ["heldout_softtifa/pass", "heldout_softtifa/coverage_dino_only"]
    assert len(labels) == len(CAP), (name, labels, len(CAP))
    S = json.load(open(os.path.join(A.AUDIT, name, "summary.json")))
    rec = dict(modes_main=r["modes_main"], verifier=r["verifier"], P=r["P"], tests={})
    for lab, T in zip(labels, CAP):
        Tk = T[K0]
        t = test(Tk[:, K0] - Tk[:, 0], a_.B)
        t.update(base=float(Tk[:, 0].mean()), tuned=float(Tk[:, K0].mean()))
        # consistency with the stored audit summary (point estimate)
        path = {"pass": S["pass"]}.get(lab) or (S["coverage"].get(lab.split("/", 1)[1]) if lab.startswith("coverage/") else
                                                ({"heldout_softtifa/pass": S.get("heldout_verifier", {}).get("pass"),
                                                  "heldout_softtifa/coverage_dino_only": S.get("heldout_verifier", {}).get("coverage_dino_only")}[lab]))
        if path:
            st = path[str(K0)]
            t.update(stored_diff=st["diff"], stored_diff_ci=st["diff_ci"], matches_stored=bool(abs(st["diff"] - t["diff"]) < 1e-9))
        rec["tests"][lab] = t
    res["pairs"][name] = rec
    print(f"[c1] {name}: " + ", ".join("%s %+.3f p=%.4f" % (l, v["diff"], v["p_boot"]) for l, v in rec["tests"].items()), flush=True)

# families (12 primary pairs each). 'distinct_main' uses each pair's main definition (GenEval layout x colour, OCR text, VLM attributes).
FAM = {"pass@k (training verifier)": lambda r: r["tests"].get("pass"),
       "distinct correct, main definition": lambda r: r["tests"].get(f"coverage/{r['modes_main']}") if r["modes_main"] else None,
       "distinct correct, DINOv2 modes (training verifier)": lambda r: r["tests"].get("coverage/dino_only"),
       "distinct correct, coarse VLM attributes (preference pairs)": lambda r: r["tests"].get("coverage/vlm_attr_coarse"),
       "pass@k, held-out Soft-TIFA judge (GenEval pairs)": lambda r: r["tests"].get("heldout_softtifa/pass"),
       "distinct correct, held-out Soft-TIFA + DINOv2 modes (GenEval pairs)": lambda r: r["tests"].get("heldout_softtifa/coverage_dino_only")}
res["holm"] = {}
for fam, fn in FAM.items():
    names = [n for n in PRIMARY if fn(res["pairs"][n])]
    ps = np.array([fn(res["pairs"][n])["p_boot"] for n in names])
    pn = np.array([fn(res["pairs"][n])["p_norm"] for n in names])
    adj, adjn = holm(ps), holm(pn)
    rows = {}
    for n, p, a, q, b in zip(names, ps, adj, pn, adjn):
        t = fn(res["pairs"][n])
        rows[n] = dict(diff=t["diff"], se=t["se"], ci=t["ci"], base=t["base"], tuned=t["tuned"], p_boot=float(p), p_holm=float(a),
                       p_norm=float(q), p_norm_holm=float(b),
                       verdict=("tuned < base" if a < 0.05 and t["diff"] < 0 else "tuned > base" if a < 0.05 else "n.s."))
    res["holm"][fam] = dict(m=len(names), rows=rows, n_loss=sum(r["verdict"] == "tuned < base" for r in rows.values()),
                            n_gain=sum(r["verdict"] == "tuned > base" for r in rows.values()),
                            loss_pairs=[n for n, r in rows.items() if r["verdict"] == "tuned < base"],
                            n_loss_uncorrected=sum(r["ci"][1] < 0 for r in rows.values()))
    print(f"[c1] {fam}: m={len(names)}, Holm loss {res['holm'][fam]['n_loss']} {res['holm'][fam]['loss_pairs']}, gain {res['holm'][fam]['n_gain']}", flush=True)
me = os.path.abspath(__file__)
res["code_sha256"] = {os.path.relpath(p, ROOT): hashlib.sha256(open(p, "rb").read()).hexdigest()
                      for p in (me, os.path.join(CODE, "mosaic", "backbones", "audit.py"))}
res["command"] = "PYTHONNOUSERSITE=1 python code/scripts/review_checks/c1_audit_holm.py " + " ".join(sys.argv[1:])
out = os.path.join(ROOT, "results", "review_checks", "c1_audit_holm.json")
json.dump(res, open(out, "w"), indent=1)
print("wrote", out)
