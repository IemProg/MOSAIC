"""results/highacc/REPORT.md tables from results/highacc/<exp>/summary.json (mosaic.highacc.sim).

python -m mosaic.highacc.report --exps sim_nokl[,sim_kl,...] [--out ../results/highacc/REPORT_tables.md]
Also writes, per exp, the WS-A interface block summary.json["K"][k] = {cov, acc, nfe, choice} for the deployable
H method chosen on dev at view (a) (accuracy >= LoRA - 2 pts) and the frontier points at 0.90 / 0.92 / 0.94.
"""
from __future__ import annotations

import argparse
import json
import os

from ..paths import RESULTS

SHOW = ["L", "best knob", "{X,L}", "best H (deployable)", "best H at <= 1.5x NFE", "best overall (H + knobs + {X,L})"]
THRS = ["u", "0.90", "0.92", "0.94", "L-2"]


def fmt_ci(d, f="{:.2f}"):
    return f"{f.format(d['mean'])} [{f.format(d['lo'])}, {f.format(d['hi'])}]"


def table(res, v, k, families, thr):
    row = res["results"][v].get(str(k), {}).get("by_threshold", {}).get(thr, {})
    out = ["| family | choice (on dev) | cov@k [95% CI] | grid acc | NFE/tile | Δcov vs best knob | Δcov vs {X,L} |", "|---|---|---|---|---|---|---|"]
    for f in families:
        if f not in row:
            out.append(f"| {f} | infeasible | | | | | |")
            continue
        r = row[f]
        dk = fmt_ci(r["d_cov_vs_best knob"]) if "d_cov_vs_best knob" in r else ""
        dx = fmt_ci(r["d_cov_vs_{X,L}"]) if "d_cov_vs_{X,L}" in r else ""
        out.append(f"| {f} | `{r['choice'][:90]}` | {fmt_ci(r['cov'])} | {r['acc']['mean']:.3f} | {r['nfe_per_tile']:.0f} | {dk} | {dx} |")
    return "\n".join(out)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--exps", required=True)
    ap.add_argument("--out", default=os.path.join(RESULTS, "highacc", "REPORT_tables.md"))
    ap.add_argument("--all_families", action="store_true")
    a = ap.parse_args(argv)
    md = []
    for exp in a.exps.split(","):
        p = os.path.join(RESULTS, "highacc", exp, "summary.json")
        res = json.load(open(p))
        fams = list(res["families"]) if a.all_families else [f for f in SHOW if f in res["families"]] + \
            sorted(f for f in res["families"] if f.startswith("H") and f not in SHOW)
        md.append(f"## {exp}: L = {res['L']} (code {res['code_sha']}, modes {res['modes_sha256'][:12]}, R = {res['R']}, "
                  f"B = {res['B']}; {res['split']})\n")
        for v in ("geneval", "softtifa"):
            for k in (4, 8, 16):
                if str(k) not in res["results"].get(v, {}):
                    continue
                accL = res["results"][v][str(k)]["acc_L_dev"]
                for thr in THRS:
                    md.append(f"### {v}, k = {k}, accuracy >= {thr} (L dev acc {accL:.3f})\n")
                    md.append(table(res, v, k, fams, thr) + "\n")
        # WS-A interface
        K = {}
        for k in (4, 8, 16):
            byt = res["results"]["geneval"].get(str(k), {}).get("by_threshold", {})
            K[str(k)] = {}
            for thr in ("L-2", "0.90", "0.92", "0.94", "u"):
                r = byt.get(thr, {}).get("best H (deployable)")
                if r:
                    K[str(k)][thr] = dict(cov=r["cov"]["mean"], acc=r["acc"]["mean"], nfe=r["nfe"], choice=r["choice"])
            if "L-2" in K[str(k)]:
                K[str(k)].update({x: K[str(k)]["L-2"][x] for x in ("cov", "acc", "nfe", "choice")})
        res["K"] = K
        res["K_note"] = ("WS-A interface: held-out (dev-chosen, test-evaluated) operating point of the best deployable H method; "
                         "top-level cov/acc/nfe = view (a) accuracy >= LoRA - 2 pts (dev); per-threshold entries alongside; "
                         "all families in 'menu'; per-prompt test vectors in perprompt.npz")
        json.dump(res, open(p, "w"), indent=1)
    open(a.out, "w").write("\n".join(md))
    print(f"[report] wrote {a.out}")


if __name__ == "__main__":
    main()
