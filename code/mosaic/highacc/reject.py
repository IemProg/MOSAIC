"""'Why not filter the base?' baseline (CPU): rejection sampling from the BASE model with the deployable OWLv2/SigLIP filter.

For each prompt and grid size k: base images are drawn in random order (paired-seed pool, n = 32); an image is accepted if the
independent filter (mosaic.highacc.verifier_owl) says correct; drawing stops when k are accepted or after `cap` draws. If fewer
than k are accepted, the grid is filled with the highest-filter-score rejected draws (the grid always has k tiles). Optional
novelty: among accepted images keep drawing until cap and choose k by farthest-point on the OWLv2 layout feature (variant
'reject+nov'). Cost = number of base images generated x 80 NFE (stated per k, mean over prompts), plus filter calls.

Compared paired on WS-C's test split against MOSAIC (corridor portfolio; results/highacc/mosaic_<L>) chosen on dev at each
accuracy threshold, at stated cost (MOSAIC 80 NFE/tile) and at matched cost (MOSAIC + H, the H selection member in the menu).

python -m mosaic.highacc.reject --L geneval_nokl [--R 300]
-> results/highacc/reject_<L>/{summary.json, REPORT.md}
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

from ..compose.grid_eval import boot_ci
from ..compose.splits import split_ids
from ..paths import RESULTS
from .sim import KS, VERIFIERS, Data, code_sha, greedy


def realise(x, k, cap, rng, novelty=False):
    order = rng.permutation(len(x.js))[:cap]
    acc, drawn = [], 0
    for i in order:
        drawn += 1
        if x.owl_cor[i]:
            acc.append(int(i))
            if len(acc) == k and not novelty:
                break
    if novelty and len(acc) > k:
        loc = greedy(x.owlF[acc], k, None, "euc")
        acc = [acc[j] for j in loc]
    if len(acc) < k:
        rej = [int(i) for i in order[:drawn] if int(i) not in acc]
        rej = sorted(rej, key=lambda i: -x.owl_soft[i])[:k - len(acc)]
        acc = acc + rej
    return acc[:k], drawn


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--L", required=True)
    ap.add_argument("--R", type=int, default=300)
    ap.add_argument("--B", type=int, default=1000)
    ap.add_argument("--mosaic_exp", default=None)
    a = ap.parse_args(argv)
    sp = split_ids()
    ids = sp["dev"] + sp["test"]
    dev, test = np.arange(len(sp["dev"])), np.arange(len(sp["dev"]), len(ids))
    D = Data(a.L, ids, {"base": [("", 0, 32)]})
    n = D.n("base")
    variants = []
    for k in KS:
        for cap in sorted({2 * k, 4 * k, n}):
            if cap > n or cap < k:
                continue
            variants.append(("reject", k, cap, False))
            if cap > k:
                variants.append(("reject+nov", k, cap, True))
    T = {}
    for name, k, cap, nov in variants:
        res = {v: np.zeros((len(ids), 3)) for v in VERIFIERS}
        draws = np.zeros(len(ids))
        short = np.zeros(len(ids))
        for pi in range(len(ids)):
            x = D.mp[("base", pi)]
            rng = np.random.default_rng([7, k, cap, int(nov), pi])
            acc = {v: [] for v in VERIFIERS}
            dr, sh = [], []
            for _ in range(a.R):
                tiles, d = realise(x, k, cap, rng, nov)
                dr.append(d)
                sh.append(int(sum(x.owl_cor[t] for t in tiles) < k))
                for v in VERIFIERS:
                    if v in x.cor:
                        c = x.cor[v][tiles]
                        l = x.lab[v][tiles]
                        acc[v].append((len(set(l[c & (l >= 0)])), c.mean(), float(c.any())))
            for v in VERIFIERS:
                res[v][pi] = np.mean(acc[v], 0) if acc[v] else np.nan
            draws[pi], short[pi] = np.mean(dr), np.mean(sh)
        T[(name, k, cap)] = dict(res=res, draws=draws, short=short)
    # MOSAIC references (per-prompt test vectors of the dev-chosen configs)
    mexp = a.mosaic_exp or f"mosaic_{a.L.split('_')[-1]}"
    mdir = os.path.join(RESULTS, "highacc", mexp)
    out = dict(L=a.L, code_sha=code_sha()[0], command="python -m mosaic.highacc.reject " + " ".join(argv or sys.argv[1:]),
               R=a.R, n_base=n, mosaic_exp=mexp, rows={})
    have_m = os.path.exists(os.path.join(mdir, "summary.json"))
    if have_m:
        MS = json.load(open(os.path.join(mdir, "summary.json")))
        MZ = np.load(os.path.join(mdir, "perprompt.npz"))
    md = [f"# Base + independent filter (rejection sampling) vs MOSAIC, L = {a.L} (test {len(test)} prompts; R = {a.R}; base n = {n})\n",
          "Cost = base images generated per grid x 80 NFE (mean over test prompts); 'short' = share of grids that still hold a "
          "filter-rejected tile after `cap` draws. MOSAIC rows: dev-chosen at the threshold (mosaic exp), 80 NFE/tile; "
          "MOSAIC + H: matched-cost reference (1.6-2.2x NFE).\n",
          "| verifier | k | method (cap) | cov [CI] | grid acc | NFE/grid | short | Δcov vs MOSAIC@t=0.90 [CI] | Δcov vs MOSAIC@u [CI] |",
          "|---|---|---|---|---|---|---|---|---|"]
    for v in VERIFIERS:
        for (name, k, cap), d in T.items():
            X = d["res"][v]
            if np.isnan(X).any():
                continue
            row = dict(cov=boot_ci(X[test, 0], a.B), acc=boot_ci(X[test, 1], a.B), pass_k=boot_ci(X[test, 2], a.B),
                       nfe_grid=float(80 * d["draws"][test].mean()), short=float(d["short"][test].mean()))
            cells = []
            for t in ("0.90", "u"):
                if have_m:
                    ch = MS["results"][v].get(str(k), {}).get("by_threshold", {}).get(t, {}).get("MOSAIC (corridor portfolio)")
                    key = f"{v}|{k}|{ch['choice']}" if ch else None
                    if key and key in MZ.files:
                        M = MZ[key]
                        row[f"d_cov_vs_MOSAIC@{t}"] = boot_ci(X[test, 0] - M[test, 0], a.B)
                        row[f"d_acc_vs_MOSAIC@{t}"] = boot_ci(X[test, 1] - M[test, 1], a.B)
                        row[f"MOSAIC@{t}"] = dict(choice=ch["choice"], cov=float(M[test, 0].mean()), acc=float(M[test, 1].mean()))
                        dd = row[f"d_cov_vs_MOSAIC@{t}"]
                        cells.append(f"{dd['mean']:+.2f} [{dd['lo']:+.2f}, {dd['hi']:+.2f}]")
                        continue
                cells.append("")
            out["rows"].setdefault(v, {}).setdefault(str(k), {})[f"{name} cap={cap}"] = row
            md.append(f"| {v} | {k} | {name} ({cap}) | {row['cov']['mean']:.2f} [{row['cov']['lo']:.2f}, {row['cov']['hi']:.2f}] | "
                      f"{row['acc']['mean']:.3f} | {row['nfe_grid']:.0f} | {row['short']:.2f} | {cells[0]} | {cells[1]} |")
    if have_m:
        md.append("\nMOSAIC / MOSAIC + H references (test): " + "; ".join(
            f"{v} k={k} t={t}: MOSAIC {r['MOSAIC (corridor portfolio)']['cov']['mean']:.2f}/{r['MOSAIC (corridor portfolio)']['acc']['mean']:.3f}"
            + (f", MOSAIC+H {r['MOSAIC + H (H member in the menu)']['cov']['mean']:.2f}/{r['MOSAIC + H (H member in the menu)']['acc']['mean']:.3f}"
               f" ({r['MOSAIC + H (H member in the menu)']['nfe']} NFE/grid)" if 'MOSAIC + H (H member in the menu)' in r else "")
            for v in VERIFIERS for k in KS for t in ("0.90", "0.94")
            for r in [MS["results"][v].get(str(k), {}).get("by_threshold", {}).get(t, {})] if "MOSAIC (corridor portfolio)" in r))
    od = os.path.join(RESULTS, "highacc", f"reject_{a.L}")
    os.makedirs(od, exist_ok=True)
    json.dump(out, open(os.path.join(od, "summary.json"), "w"), indent=1)
    open(os.path.join(od, "REPORT.md"), "w").write("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
