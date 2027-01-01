"""Q2: does the MOSAIC coverage gain survive a held-out verifier? (workstream M, review R4-i). CPU only.

For each verifier V (GenEval detector = reference; Soft-TIFA Qwen3-VL; VQAScore Qwen3-VL; VQAScore BLIP-2;
GenEval AND Soft-TIFA) and each pair (S = LoRA, C = base) on the GenEval200 pools (n = 32):
  * correctness of every image is V's verdict; the mode of a correct image is the frozen protocol v1 key
    (layout x open colours from the GenEval detections, modes_v1_nobg) -- modes UNCHANGED, only correctness changes;
  * per-prompt tables T[p, a] for pass@k and correct-mode coverage@k, exactly as code/scripts/pilot_ci.py;
  * paired prompt bootstrap (B resamples), held-out split re-chosen inside each resample (H halvings) -> CIs for
    LoRA, base, MOSAIC held-out and its gain over the better endpoint; interior-optimum fraction;
  * agreement of V with the GenEval detector: Cohen's kappa and raw agreement per member and per category.
Outputs results/metrics/verifier/summary.json and REPORT.md (tables; the Q2 verdict is written by hand at the top
of REPORT.md from these numbers).

python -m mosaic.metrics.verifier_analysis [--B 1000] [--H 10] [--workers 8]
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from .. import coverage as cv
from .. import modes as md
from .. import passk as pk
from ..analyze import align, load_scores
from ..io import load_prompts, read_jsonl
from ..paths import RESULTS, ROOT
from .provenance import provenance
from .verifier_score import out_dir

sys.path.insert(0, os.path.join(ROOT, "code", "scripts"))
from pilot_ci import ci, heldout, interior_frac  # noqa: E402  (same protocol as the pilot CIs)

OUT = os.path.join(RESULTS, "metrics", "verifier")
VQA_THR = {"vqascore_qwen3vl": 0.7, "vqascore_blip2": 0.5}       # pre-registered (REPORT.md, before any result)
VQA_SENS = [0.5, 0.7, 0.8, 0.9]
VERIFIERS = ["geneval", "softtifa_qwen3vl", "vqascore_qwen3vl", "vqascore_blip2", "geneval_and_softtifa"]


def load_v(family, member, bench, name):
    p = os.path.join(out_dir(family, member, bench), f"scores_{name}.jsonl")
    return {(r["id"], r["j"]): r for r in read_jsonl(p)} if os.path.exists(p) else {}


def verdicts(family, member, bench, thr=None):
    """-> {verifier: {(id, j): bool}} plus raw score maps."""
    thr = thr or VQA_THR
    ge = load_scores(family, member, bench, "geneval")
    st = load_v(family, member, bench, "softtifa_qwen3vl")
    out = {"geneval": {k: bool(r["correct"]) for k, r in ge.items()},
           "softtifa_qwen3vl": {k: bool(r["correct"]) for k, r in st.items()}}
    for v in ("vqascore_qwen3vl", "vqascore_blip2"):
        d = load_v(family, member, bench, v)
        out[v] = {k: r["vqascore"] >= thr[v] for k, r in d.items()}
    out["geneval_and_softtifa"] = {k: out["geneval"][k] and out["softtifa_qwen3vl"][k]
                                   for k in out["softtifa_qwen3vl"] if k in out["geneval"]}
    return out, ge


def kappa(a, b):
    a, b = np.asarray(a, bool), np.asarray(b, bool)
    po = float(np.mean(a == b))
    pa, pb = a.mean(), b.mean()
    pe = pa * pb + (1 - pa) * (1 - pb)
    return dict(kappa=float((po - pe) / (1 - pe)) if pe < 1 else 1.0, agree=po, n=int(len(a)),
                pos_ref=float(pa), pos_v=float(pb))


def tables(family, bench, S, C, V, vd, ge_rows):
    """Per-prompt pass@k / coverage tables with correctness from verifier V, modes v1 (nobg) keys."""
    maps = []
    for m in (S, C):
        d = {}
        for k, r in ge_rows[m].items():
            if k in vd[m][V]:
                d[k] = dict(r, correct=vd[m][V][k])
        maps.append(d)
    ids, js_by, rows, n = align(maps)
    meta = {p["id"]: p for p in load_prompts(bench)}
    cor = [np.array([[bool(r["correct"]) for r in rr] for rr in mm]) for mm in rows]
    K = pk.dyadic(n)
    prom, unk = [], [0, 0]
    for i, pid in enumerate(ids):
        keys = {m: [md.geneval_mode_key(meta[pid], r) for r in rows[mi][i]] for mi, m in enumerate((S, C))}
        for ks in keys.values():
            for kk in ks:
                if kk is not None:
                    unk[1] += 1; unk[0] += "?" in kk
        lab = md.mode_labels(keys, None, None)
        M = int(max(lab[S].max(initial=-1), lab[C].max(initial=-1)) + 1)
        prom.append(dict(nS=n, nC=n, cntS=cv.mode_counts(lab[S], M), cntC=cv.mode_counts(lab[C], M)))
    T = {"pass": {}, "cov": {}}
    for k in K:
        T["pass"][k] = np.stack([pk.portfolio_pass(n, cor[0].sum(1), a, n, cor[1].sum(1), k - a)
                                 for a in range(k + 1)], 1)
        T["cov"][k] = cv.coverage_table(prom, k)
    return dict(P=len(ids), n=n, K=K, T=T, ids=ids, unknown_key_frac=unk[0] / max(unk[1], 1),
                acc=dict(S=float(cor[0].mean()), C=float(cor[1].mean())))


def boot_one(args):
    T, k, B, H, seed = args
    P = T.shape[0]
    rng = np.random.default_rng(seed)
    pt_v, pt_g = heldout(T, np.random.default_rng(1), 50)
    st = dict(S=[], C=[], mosaic=[], gain=[], interior=[])
    for _ in range(B):
        idx = rng.integers(0, P, P)
        Tb = T[idx]
        v, g = heldout(Tb, rng, H)
        st["S"].append(Tb[:, k].mean()); st["C"].append(Tb[:, 0].mean())
        st["mosaic"].append(v); st["gain"].append(g); st["interior"].append(interior_frac(Tb))
    return dict(S=float(T[:, k].mean()), S_ci=ci(st["S"]), C=float(T[:, 0].mean()), C_ci=ci(st["C"]),
                mosaic_heldout=pt_v, mosaic_heldout_ci=ci(st["mosaic"]), gain_heldout=pt_g,
                gain_heldout_ci=ci(st["gain"]), interior_frac=interior_frac(T), interior_frac_ci=ci(st["interior"]),
                p_gain_le0=float(np.mean(np.array(st["gain"]) <= 0)))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--family", default="sd35m")
    ap.add_argument("--bench", default="geneval200")
    ap.add_argument("--pairs", default="geneval_nokl:base,geneval_kl:base")
    ap.add_argument("--verifiers", default=",".join(VERIFIERS))
    ap.add_argument("--B", type=int, default=1000)
    ap.add_argument("--H", type=int, default=10)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--out", default=OUT)
    args = ap.parse_args(argv)
    pairs = [tuple(p.split(":")) for p in args.pairs.split(",")]
    members = sorted({m for p in pairs for m in p})
    vd, ge_rows = {}, {}
    for m in members:
        vd[m], ge_rows[m] = verdicts(args.family, m, args.bench)
    res = dict(family=args.family, bench=args.bench, B=args.B, H=args.H, modes="modes_v1_nobg (unchanged)",
               modes_sha256=md.modes_hash(), vqa_thresholds=VQA_THR, **provenance(), agreement={}, accuracy_sensitivity={}, pairs={})
    meta = {p["id"]: p for p in load_prompts(args.bench)}
    # ---------------- agreement with the GenEval detector
    for V in args.verifiers.split(","):
        if V == "geneval":
            continue
        res["agreement"][V] = {}
        for m in members:
            ks = sorted(set(vd[m]["geneval"]) & set(vd[m][V]))
            if not ks:
                continue
            a = [vd[m]["geneval"][k] for k in ks]; b = [vd[m][V][k] for k in ks]
            row = dict(all=kappa(a, b))
            for tag in sorted({meta[k[0]]["tag"] for k in ks}):
                kt = [k for k in ks if meta[k[0]]["tag"] == tag]
                row[tag] = kappa([vd[m]["geneval"][k] for k in kt], [vd[m][V][k] for k in kt])
            res["agreement"][V][m] = row
    # VQAScore threshold sensitivity (accuracy per member)
    for v in ("vqascore_qwen3vl", "vqascore_blip2"):
        res["accuracy_sensitivity"][v] = {}
        for m in members:
            d = load_v(args.family, m, args.bench, v)
            if d:
                s = np.array([r["vqascore"] for r in d.values()])
                res["accuracy_sensitivity"][v][m] = {str(t): float(np.mean(s >= t)) for t in VQA_SENS}
    # ---------------- pass@k / coverage under each verifier
    jobs, keys = [], []
    tabs = {}
    for S, C in pairs:
        for V in args.verifiers.split(","):
            if not all(vd[m][V] for m in (S, C)):
                print(f"[q2] skip {S}:{C} {V} (no scores yet)", flush=True)
                continue
            d = tables(args.family, args.bench, S, C, V, vd, ge_rows)
            tabs[(S, C, V)] = d
            for metric in ("pass", "cov"):
                for k in d["K"]:
                    jobs.append((d["T"][metric][k], k, args.B, args.H, 0)); keys.append((S, C, V, metric, k))
    with ProcessPoolExecutor(args.workers) as ex:
        outs = list(ex.map(boot_one, jobs, chunksize=1))
    for (S, C, V, metric, k), o in zip(keys, outs):
        d = tabs[(S, C, V)]
        e = res["pairs"].setdefault(f"{S}:{C}", {}).setdefault(V, dict(P=d["P"], n=d["n"], acc=d["acc"],
                                                                       unknown_key_frac=d["unknown_key_frac"],
                                                                       pass_at_k={}, coverage={}))
        e["pass_at_k" if metric == "pass" else "coverage"][str(k)] = o
    os.makedirs(args.out, exist_ok=True)
    json.dump(res, open(os.path.join(args.out, "summary.json"), "w"), indent=1)
    open(os.path.join(args.out, "TABLES.md"), "w").write(to_md(res))
    print(to_md(res))


def to_md(res):
    L = [f"# Held-out verifier tables (auto-generated by mosaic.metrics.verifier_analysis; B = {res['B']}, "
         f"H = {res['H']}, paired over prompts, 95% percentile CIs; modes = {res['modes']}, "
         f"sha256 {res['modes_sha256'][:12]})", ""]
    L += ["## Agreement with the GenEval detector (Cohen's kappa / raw agreement / positive rate GenEval -> verifier)", "",
          "| verifier | member | all | " + " | ".join(["single_object", "two_object", "counting", "colors", "position",
                                                         "color_attr"]) + " |", "|---|---|---|---|---|---|---|---|---|"]
    for V, mm in res["agreement"].items():
        for m, row in mm.items():
            a = row["all"]
            cells = [f"{a['kappa']:.2f} / {a['agree']:.2f} / {a['pos_ref']:.2f}->{a['pos_v']:.2f}"]
            for t in ["single_object", "two_object", "counting", "colors", "position", "color_attr"]:
                cells.append(f"{row[t]['kappa']:.2f}" if t in row else "-")
            L.append(f"| {V} | {m} | " + " | ".join(cells) + " |")
    L.append("")
    if res.get("accuracy_sensitivity"):
        L += ["## VQAScore accuracy at other thresholds (pre-registered: Qwen3-VL 0.7, BLIP-2 0.5)", ""]
        for v, mm in res["accuracy_sensitivity"].items():
            for m, d in mm.items():
                L.append(f"- {v} {m}: " + ", ".join(f"t={t}: {x:.3f}" for t, x in d.items()))
        L.append("")
    for pair, vv in res["pairs"].items():
        for V, e in vv.items():
            for key, label, f in (("coverage", "correct-mode coverage@k", "{:.2f}"), ("pass_at_k", "pass@k", "{:.3f}")):
                L += [f"## {pair} | verifier {V} | {label} (P = {e['P']}, n = {e['n']}, acc LoRA {e['acc']['S']:.3f} / "
                      f"base {e['acc']['C']:.3f}, unknown-layout keys {100 * e['unknown_key_frac']:.1f}%)", "",
                      "| k | LoRA [CI] | base [CI] | MOSAIC held-out [CI] | gain over better endpoint [CI] | P(gain<=0) | interior [CI] |",
                      "|---|---|---|---|---|---|---|"]
                for k, r in e[key].items():
                    F = f.format
                    L.append(f"| {k} | {F(r['S'])} [{F(r['S_ci'][0])}, {F(r['S_ci'][1])}] | {F(r['C'])} [{F(r['C_ci'][0])}, "
                             f"{F(r['C_ci'][1])}] | {F(r['mosaic_heldout'])} [{F(r['mosaic_heldout_ci'][0])}, "
                             f"{F(r['mosaic_heldout_ci'][1])}] | {r['gain_heldout']:+.3f} [{r['gain_heldout_ci'][0]:+.3f}, "
                             f"{r['gain_heldout_ci'][1]:+.3f}] | {r['p_gain_le0']:.3f} | {100 * r['interior_frac']:.1f}% "
                             f"[{100 * r['interior_frac_ci'][0]:.1f}, {100 * r['interior_frac_ci'][1]:.1f}] |")
                L.append("")
    return "\n".join(L) + "\n"


if __name__ == "__main__":
    main()
