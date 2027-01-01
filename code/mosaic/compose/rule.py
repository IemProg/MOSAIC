"""Shared selection rule (DECISIONS.md / WS-A analysis_pareto.py) applied to workstream C's candidate set (CPU).

For each family and accuracy threshold t: choose the operating point (member / shares / CMG config) that maximises dev
coverage@k subject to dev grid accuracy >= t; report its test coverage and grid accuracy (paired bootstrap over test
prompts, B = 1000), and contrasts against the best non-CMG family at the same t.

python -m mosaic.compose.rule --L geneval_nokl [--ts 0.80,0.85,0.90,0.92,0.94] [--ks 4,8,16]
-> results/compose/rule_<L>/summary.json, RULE.md, cmg_per_prompt.json (per-prompt CMG prefix values for WS-A's menu)

Families: knob (single non-endpoint member), L, MOSAIC {L,B}, {X,L}, {X,B}, {X,B,L}, time grid {B,Tf..,Tr..,L} (best fwd +
best rev tau), CMG-LoRA-only (no anchors), CMG-anchored (anchors base or alpha-scaled LoRA). U-statistic estimator except
CMG (prefix of its block-causal run; exact at k = 4, 8, 16). Grid accuracy = expected fraction of correct tiles.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import subprocess
import sys
import time

import numpy as np

from ..paths import RESULTS, ROOT
from .frontier import code_sha, family_of
from .grid_eval import Pools, boot_ci
from .methods import Method
from .splits import split_ids


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--L", required=True)
    ap.add_argument("--ks", default="4,8,16")
    ap.add_argument("--ts", default="0.80,0.85,0.90,0.92,0.94")
    ap.add_argument("--B", type=int, default=1000)
    ap.add_argument("--out", default=None)
    ap.add_argument("--min_frac", type=float, default=1.0)
    a = ap.parse_args(argv)
    t0 = time.time()
    L = a.L
    here = os.path.join(ROOT, "code", "scripts", "corridor_members.py")
    cand = []
    for g in ("p0", "p1"):
        cand += subprocess.run([sys.executable, here, "--sharp", L, "--w_rlg", "1.4", "--group", g], capture_output=True, text=True).stdout.strip().split(";")
    ours = sorted(os.path.basename(p) for k in ("cmg", "apg", "oscar", "temp") for p in glob.glob(os.path.join(RESULTS, "sd35m", f"{k}-{L}__*")))
    members = [L, "base"] + [m for m in dict.fromkeys(cand + ours) if m and m not in (L, "base")]
    S = split_ids()
    P = {sp: Pools(members, S[sp], min_frac=a.min_frac) for sp in ("dev", "test")}
    ok = [m for m in members if m in P["dev"].members and m in P["test"].members]
    test_only = [m for m in members if m in P["test"].members and m not in P["dev"].members and m not in P["test"].roles]
    iid = [m for m in ok if m not in P["test"].roles]
    joint = [m for m in ok if m in P["test"].roles]
    knobs = [m for m in iid if m not in (L, "base")]
    ts = [float(x) for x in a.ts.split(",")]
    res = dict(L=L, code_sha=code_sha(), command="python -m mosaic.compose.rule " + " ".join(argv or sys.argv[1:]),
               members=ok, thresholds=ts, split={sp: len(P[sp].ids) for sp in P}, K={}, note="choice on dev (52), report on test (98)")
    per_prompt = {}
    for k in [int(x) for x in a.ks.split(",")]:
        # candidates: name -> family, {sp: (cov vec, acc vec)}
        C = {}

        def add_grid(fam, ms, tag):
            for sp in ("dev", "test"):
                Pp = P[sp]
                T, buds = Pp.grid_table(ms, k)
                acc = np.stack([sum(b * Pp.cor[m].mean(1) for m, b in zip(ms, bud)) / k for bud in buds], 1)
                for bi, bud in enumerate(buds):
                    C.setdefault(f"{tag}{tuple(bud)}", dict(fam=fam))[sp] = (T[:, bi], acc[:, bi])

        for m in iid:
            add_grid("L" if m == L else ("B" if m == "base" else "knob"), [m], m)
        add_grid("naive mixing", [L, "base"], "LB")
        for x in knobs:
            add_grid("{X,L}", [x, L], f"{x}+L")
            add_grid("{X,B}", [x, "base"], f"{x}+B")
            add_grid("{X,B,L}", [x, "base", L], f"{x}+B+L")
        fwd = [m for m in knobs if family_of(m, L) == "tsw-fwd"]
        rev = [m for m in knobs if family_of(m, L) == "tsw-rev"]
        for tf in fwd:
            for tr in rev:
                add_grid("time grid", ["base", tf, tr, L], f"TG[{tf};{tr}]")
        if k % 4 == 0:
            for m in joint:
                anc = Method.parse(m).roles(16)[:k].count("B")
                fam = "CMG-anchored" if anc else "CMG-LoRA-only"
                for sp in ("dev", "test"):
                    Pp = P[sp]
                    cov = Pp.prefix(m, k, "cov")
                    acc = Pp.cor[m][:, :k].mean(1)
                    C.setdefault(m, dict(fam=fam))[sp] = (cov, acc)
                per_prompt.setdefault(str(k), {})[m] = dict(ids=P["test"].ids, cov=C[m]["test"][0].tolist(), acc=C[m]["test"][1].tolist(),
                                                            dev_ids=P["dev"].ids, dev_cov=C[m]["dev"][0].tolist(), dev_acc=C[m]["dev"][1].tolist())
        for m in test_only:     # fixed paper-default configs (no dev run): qualify on their test accuracy, flagged
            T, _ = P["test"].grid_table([m], k)
            acc = P["test"].cor[m].mean(1)
            C[m] = dict(fam=Method.parse(m).kind + " (fixed, test only)", test=(T[:, 0], acc), dev=(T[:, 0], acc))
        fams = sorted({v["fam"] for v in C.values()})
        out = {}
        for t in ts:
            row = {}
            for f in fams:
                names = [n for n, v in C.items() if v["fam"] == f and v["dev"][1].mean() >= t]
                if not names:
                    continue
                best = max(names, key=lambda n: C[n]["dev"][0].mean())
                cov, acc = C[best]["test"]
                row[f] = dict(choice=best, cov=boot_ci(cov, a.B), acc=float(acc.mean()), dev_cov=float(C[best]["dev"][0].mean()))
            # contrasts: best CMG family vs best non-CMG family (both chosen on dev at this t)
            noncmg = [f for f in row if not f.startswith("CMG")]
            if noncmg:
                bn = max(noncmg, key=lambda f: row[f]["dev_cov"])
                row["_best_non_cmg"] = bn
                for f in [f for f in row if f.startswith("CMG")]:
                    d = C[row[f]["choice"]]["test"][0] - C[row[bn]["choice"]]["test"][0]
                    da = C[row[f]["choice"]]["test"][1] - C[row[bn]["choice"]]["test"][1]
                    row[f"_{f} - {bn}"] = dict(cov=boot_ci(d, a.B), acc_pts=boot_ci(100 * da, a.B))
            out[str(t)] = row
        res["K"][str(k)] = out
        print(f"[rule] k={k} candidates={len(C)}", flush=True)
    od = a.out or os.path.join(RESULTS, "compose", f"rule_{L}")
    os.makedirs(od, exist_ok=True)
    res["seconds"] = time.time() - t0
    json.dump(res, open(os.path.join(od, "summary.json"), "w"), indent=1)
    json.dump(per_prompt, open(os.path.join(od, "cmg_per_prompt.json"), "w"))
    lines = [f"# Shared rule, {L} (choice on dev, test reported; code {res['code_sha']})", ""]
    for k, out in res["K"].items():
        lines += [f"## k = {k}", "", "| t | family | choice | test cov [95% CI] | test grid acc |", "|---|---|---|---|---|"]
        for t, row in out.items():
            for f, v in sorted(((f, v) for f, v in row.items() if not f.startswith("_")), key=lambda x: -x[1]["cov"]["mean"]):
                lines.append(f"| {t} | {f} | `{v['choice'].replace('|', '/')}` | {v['cov']['mean']:.2f} [{v['cov']['lo']:.2f}, {v['cov']['hi']:.2f}] | {100 * v['acc']:.1f}% |")
            for f, v in row.items():
                if f.startswith("_") and isinstance(v, dict):
                    lines.append(f"| {t} | {f[1:]} | contrast | {v['cov']['mean']:+.2f} [{v['cov']['lo']:+.2f}, {v['cov']['hi']:+.2f}] | {v['acc_pts']['mean']:+.1f} pts |")
        lines.append("")
    open(os.path.join(od, "RULE.md"), "w").write("\n".join(lines) + "\n")
    print(f"[rule] wrote {od} ({res['seconds']:.0f}s)")


if __name__ == "__main__":
    main()
