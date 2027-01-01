#!/usr/bin/env python
"""Recompute the audit table from the saved pools and check it against results/audit/*/summary.json, tolerance 0.

Two independent checks per pair:
  (a) CORE: the vendored audit code (src/modecov/_core/backbones/audit.py, byte-identical to the research code up to
      documented docstring/path substitutions) re-runs analyze_pair(pair, B, H) on the saved per-image scores,
      DINOv2 embeddings and VLM attributes; the full JSON (minus provenance fields) must equal summary.json exactly.
  (b) API: the public modecov.evaluate_verdicts() is fed the same per-image verdicts / mode keys / embeddings
      and must reproduce every pass@k and coverage@k table, collapse k and pass-loss k exactly.
B and H are read from the command recorded in each summary.json. "Saved pools" = the per-image score files and
embeddings of the image pools (the images themselves are not re-scored here; the GPU verifier wrapper is tested
separately on 20 fixed images, tests/test_verifier_fixed20.py).

MOSAIC_ROOT=<project> python tools/reproduce_audit.py [--pair NAME ...] [--out repro/]
"""
from __future__ import annotations

import argparse
import glob
import hashlib
import json
import os
import re
import sys
import time

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PROJECT = os.environ.setdefault("MOSAIC_ROOT", os.path.dirname(HERE))   # must be set before importing _core
sys.path.insert(0, os.path.join(HERE, "src"))

import numpy as np  # noqa: E402

from modecov import evaluate_verdicts, provenance  # noqa: E402
from modecov._core import modes as md  # noqa: E402
from modecov._core.backbones import audit as A  # noqa: E402
from modecov._core.backbones import vlm_attrs as va  # noqa: E402

PROV_KEYS = {"command", "created", "code_sha", "git_head", "files"}


def jl(o):
    return json.loads(json.dumps(A._jsonable(o)))


def diff(a, b, path="", out=None, cnt=None):
    """Exact recursive comparison; returns list of (path, saved, recomputed) and counts compared leaves."""
    out = [] if out is None else out
    cnt = cnt if cnt is not None else [0]
    if isinstance(a, dict) and isinstance(b, dict):
        for k in sorted(set(a) | set(b)):
            if k not in a or k not in b:
                out.append((path + "/" + k, a.get(k, "<missing>") if k in a else "<missing>", b.get(k, "<missing>") if k in b else "<missing>"))
                continue
            diff(a[k], b[k], path + "/" + k, out, cnt)
    elif isinstance(a, list) and isinstance(b, list) and len(a) == len(b):
        for i, (x, y) in enumerate(zip(a, b)):
            diff(x, y, f"{path}[{i}]", out, cnt)
    else:
        cnt[0] += 1
        if a != b or type(a) is not type(b) and not (isinstance(a, (int, float)) and isinstance(b, (int, float))):
            out.append((path, a, b))
    return out, cnt[0]


def parse_bh(cmd):
    B = re.search(r"--B (\d+)", cmd); H = re.search(r"--H (\d+)", cmd)
    return int(B.group(1)) if B else 1000, int(H.group(1)) if H else 10


def code_state(saved):
    """Recorded per-file sha256 vs the live research code and the vendored copy (MANIFEST)."""
    man = provenance.manifest()["core"]
    live_changed, vendored_mismatch = [], []
    for f, h in saved.get("files", {}).items():
        p = os.path.join(PROJECT, "code", f)
        if not os.path.exists(p) or hashlib.sha256(open(p, "rb").read()).hexdigest() != h:
            live_changed.append(f)
        rel = f.split("mosaic/", 1)[1]
        if rel in man and man[rel]["source_sha256"] != h:
            vendored_mismatch.append(f)
    return live_changed, vendored_mismatch


def api_check(name, saved):
    """(b): rebuild the inputs with the audit's own loaders, run evaluate_verdicts, compare tables."""
    B, H = parse_bh(saved["command"])
    spec = A.PAIRS[name]
    fam, ver = spec["family"], spec["ver"]
    mem = {r: A.load_member(fam, *spec[r], ver) for r in ("S", "C")}
    meta = {p["id"]: p for p in A.load_prompts(spec["meta"])}
    keep = {p["id"] for p in A.load_prompts(spec["ids"])} if spec["ids"] else set(meta)
    js = list(range(A.N))
    ids = sorted(i for i in keep if all((i, j) in mem[r]["sc"] for r in ("S", "C") for j in js))
    rows = {r: [[mem[r]["sc"][(i, j)] for j in js] for i in ids] for r in ("S", "C")}
    cor = {r: np.array([[bool(x["correct"]) for x in rr] for rr in rows[r]]) for r in ("S", "C")}
    E = None
    if mem["S"]["emb"] is not None and mem["C"]["emb"] is not None:
        E = {r: np.stack([[mem[r]["emb"][(i, j)] for j in js] for i in ids]) for r in ("S", "C")}
    defs = {}
    if ver == "geneval":
        defs["modes_v1_nobg"] = ({r: [[md.geneval_mode_key(meta[i], x) for x in rr] for i, rr in zip(ids, rows[r])] for r in ("S", "C")}, None, None)
    if ver == "ocr" and E is not None:
        defs["modes_v1"] = ({r: [[md.ocr_mode_key(x) for x in rr] for rr in rows[r]] for r in ("S", "C")}, E, A.TAU_OCR)
    if ver == "softtifa":
        for nm, attrs in (("vlm_attr", va.ATTRS_MAIN), ("vlm_attr_coarse", va.ATTRS_COARSE)):
            if all((i, j) in mem[r]["attrs"] for r in ("S", "C") for i in ids for j in js):
                defs[nm] = ({r: [[va.mode_key(mem[r]["attrs"][(i, j)], attrs) for j in js] for i in ids] for r in ("S", "C")}, None, None)
    if E is not None:
        defs["dino_only"] = (None, E, A.TAU_DINO)
    mism, n_cmp = [], 0
    res_pass = None
    for nm, (keys, emb, tau) in defs.items():
        ref = dict(correct=cor["C"], keys=None if keys is None else keys["C"], emb=None if emb is None else emb["C"])
        r = jl(evaluate_verdicts(cor["S"], None if keys is None else keys["S"], None if emb is None else emb["S"], tau,
                                 reference=ref, ids=ids, B=B, H=H, seed=0))
        res_pass = r
        for key_new, key_saved in (("coverage", ("coverage", nm)), ("collapse_k", ("collapse_k", nm))):
            sv = saved[key_saved[0]].get(key_saved[1], "<missing>")
            m, c = diff(sv, r[key_new], f"/{key_saved[0]}/{nm}"); mism += m; n_cmp += c
    if res_pass is not None:
        for key in ("pass", "pass_loss_k", "pass_gain_k", "accuracy"):
            m, c = diff(saved[key], res_pass[key], "/" + key); mism += m; n_cmp += c
    if "heldout_verifier" in saved and E is not None:
        hv = {r: A.heldout_verifier(fam, *spec[r]) for r in ("S", "C")}
        hcor = {r: np.array([[bool(hv[r][(i, j)]["correct"]) for j in js] for i in ids]) for r in ("S", "C")}
        h = saved["heldout_verifier"]
        r1 = jl(evaluate_verdicts(hcor["S"], reference=dict(correct=hcor["C"]), ids=ids, B=B, H=H, seed=0, grid_acc=False))
        r2 = jl(evaluate_verdicts(hcor["S"], None, E["S"], A.TAU_DINO, reference=dict(correct=hcor["C"], emb=E["C"]),
                                  ids=ids, B=B, H=H, seed=0, grid_acc=False))
        for a, b, p in ((h["pass"], r1["pass"], "/heldout_verifier/pass"), (h["pass_loss_k"], r1["pass_loss_k"], "/heldout_verifier/pass_loss_k"),
                        (h["accuracy"], r1["accuracy"], "/heldout_verifier/accuracy"),
                        (h["coverage_dino_only"], r2["coverage"], "/heldout_verifier/coverage_dino_only"),
                        (h["collapse_k_dino_only"], r2["collapse_k"], "/heldout_verifier/collapse_k_dino_only")):
            m, c = diff(a, b, p); mism += m; n_cmp += c
    return mism, n_cmp


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--pair", action="append", default=[])
    ap.add_argument("--out", default=os.path.join(HERE, "repro"))
    ap.add_argument("--skip_api", action="store_true")
    a = ap.parse_args(argv)
    paths = sorted(glob.glob(os.path.join(PROJECT, "results", "audit", "*", "summary.json")))
    if a.pair:
        paths = [p for p in paths if os.path.basename(os.path.dirname(p)) in a.pair]
    report = dict(created=time.strftime("%Y-%m-%d %H:%M"), tolerance=0, project=os.path.basename(PROJECT.rstrip("/")),
                  **provenance.package_provenance(), pairs={})
    for p in paths:
        name = os.path.basename(os.path.dirname(p))
        saved_raw = open(p, "rb").read()
        saved = json.loads(saved_raw)
        B, H = parse_bh(saved["command"])
        live_changed, vend_mis = code_state(saved)
        t0 = time.time()
        new = jl(A.analyze_pair(name, B=B, H=H))
        s_cmp = {k: v for k, v in saved.items() if k not in PROV_KEYS}
        n_cmp_dict = {k: v for k, v in new.items() if k not in PROV_KEYS}
        mism, n = diff(s_cmp, n_cmp_dict)
        entry = dict(summary_sha256=hashlib.sha256(saved_raw).hexdigest(), summary_created=saved.get("created"),
                     recorded_code_sha=saved.get("code_sha"), recomputed_code_sha=new.get("code_sha"), B=B, H=H,
                     code_files_changed_since_summary=live_changed, vendored_differs_from_recorded=vend_mis,
                     core_leaves_compared=n, core_mismatches=len(mism), core_first_mismatches=[list(map(str, m)) for m in mism[:10]],
                     core_exact=not mism, seconds_core=round(time.time() - t0, 1))
        if not a.skip_api:
            t1 = time.time()
            am, an = api_check(name, saved)
            entry.update(api_leaves_compared=an, api_mismatches=len(am), api_first_mismatches=[list(map(str, m)) for m in am[:10]],
                         api_exact=not am, seconds_api=round(time.time() - t1, 1))
        report["pairs"][name] = entry
        print(f"{name}: B={B} H={H} core {'EXACT' if entry['core_exact'] else 'MISMATCH'} ({n} leaves, {len(mism)} diff)"
              + ("" if a.skip_api else f"; api {'EXACT' if entry['api_exact'] else 'MISMATCH'} ({entry['api_leaves_compared']} leaves, {entry['api_mismatches']} diff)")
              + (f"; NOTE code changed since summary: {live_changed}" if live_changed else ""), flush=True)
    os.makedirs(a.out, exist_ok=True)
    json.dump(report, open(os.path.join(a.out, "repro.json"), "w"), indent=1)
    L = [f"# Audit reproducibility check (tolerance 0) — {report['created']}", "",
         f"Package code_sha {report['package_code_sha'][:12]}, vendored core code_sha {report['core_code_sha'][:12]}, "
         f"modes.yaml {report['modes_yaml_sha256'][:12]}, audit PROTOCOL.md {report['audit_protocol_sha256'][:12]}.",
         "Command: `MOSAIC_ROOT=<project> python tools/reproduce_audit.py` (B, H from each summary's recorded command).", "",
         "| pair | B / H | summary created | (a) vendored audit code: leaves / mismatches | (b) public API: leaves / mismatches | code changed since summary |",
         "|---|---|---|---|---|---|"]
    for name, e in report["pairs"].items():
        L.append(f"| {name} | {e['B']} / {e['H']} | {e['summary_created']} | {e['core_leaves_compared']} / {e['core_mismatches']} "
                 f"({'EXACT' if e['core_exact'] else 'MISMATCH'}) | "
                 + (f"{e['api_leaves_compared']} / {e['api_mismatches']} ({'EXACT' if e['api_exact'] else 'MISMATCH'})" if 'api_exact' in e else "skipped")
                 + f" | {', '.join(e['code_files_changed_since_summary']) or 'no'} |")
    for name, e in report["pairs"].items():
        for kind in ("core", "api"):
            if e.get(f"{kind}_first_mismatches"):
                L += ["", f"First {kind} mismatches for {name}:"] + [f"- `{m[0]}`: saved {m[1][:80]} vs recomputed {m[2][:80]}" for m in e[f"{kind}_first_mismatches"]]
    open(os.path.join(a.out, "REPRO_REPORT.md"), "w").write("\n".join(L) + "\n")
    ok = all(e["core_exact"] and e.get("api_exact", True) for e in report["pairs"].values())
    print("ALL EXACT" if ok else "MISMATCHES FOUND", flush=True)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
