"""results/compose/REPORT.md from results/compose/frontier_<L>/summary.json (CPU, no numbers by hand).

python -m mosaic.compose.report [--Ls geneval_nokl,geneval_kl]
"""
from __future__ import annotations

import argparse
import json
import os
import time

from ..paths import RESULTS


def f(c, d=2):
    if c is None:
        return "-"
    if isinstance(c, dict):
        return f"{c['mean']:.{d}f} [{c['lo']:.{d}f}, {c['hi']:.{d}f}]"
    return f"{c:.{d}f}"


def sig(c):
    return "" if c is None else (" *" if c["lo"] > 0 else (" (-)" if c["hi"] < 0 else ""))


def section(s):
    L = s["L"]
    out = [f"## {L}  (test {s['split']['test']} prompts, choices on dev {s['split']['dev']}; n={s['n']}; "
           f"modes sha {s['modes_sha256'][:12]}; code {s['code_sha']})", ""]
    for kk in ("4", "8", "16"):
        if kk not in s["families"]:
            continue
        out += [f"### k = {kk}", "", "| method (choice on dev) | cov@k [95% CI] | d vs L | grid acc (pass@1) | NFE/img |", "|---|---|---|---|---|"]
        for fam, v in sorted(s["families"][kk].items(), key=lambda x: -x[1]["cov"]["mean"]):
            out.append(f"| {fam}: `{v['choice'].replace('|', '/')}` | {f(v['cov'])} | {f(v['d_vs_L'])}{sig(v['d_vs_L'])} | {v['pass1']:.3f} | {v['nfe_img']:.0f} |")
        mo = s["mosaic"][kk]
        out.append(f"| naive mixing {{L,B}} shares {mo['shares']} | {f(mo['cov'])} | {f(mo['d_vs_L'])}{sig(mo['d_vs_L'])} | {mo['pass1']:.3f} | 80 |")
        for name, v in s["time_grid"].get(kk, {}).items():
            out.append(f"| time grid ({name}) shares {v['shares']} | {f(v['cov'])} | d vs naive mixing {f(v['d_vs_mosaic'])}{sig(v['d_vs_mosaic'])} | {v.get('grid_acc', float('nan')):.3f} | 80 |")
        q = s.get("q1", {}).get(kk)
        if q:
            out += ["", f"**Q1 (k={kk})**: best knob X on dev = `{q['best_X']}`, cov {f(q['X_cov'])}; "
                    f"{{X,B}} shares {q['XB']['shares']} cov {q['XB']['cov']:.2f}, {{X,B}} - X = {f(q['XB']['d_vs_X'])}{sig(q['XB']['d_vs_X'])}"
                    + (f"; {{X,B,L}} shares {q['XBL']['shares']} cov {q['XBL']['cov']:.2f}, - X = {f(q['XBL']['d_vs_X'])}{sig(q['XBL']['d_vs_X'])}, "
                       f"- naive mixing = {f(q['XBL']['d_vs_mosaic'])}{sig(q['XBL']['d_vs_mosaic'])}" if q.get("XBL") else "")]
        xb = s["xb"].get(kk, {})
        if xb:
            out += ["", "| X | {X,B} shares | {X,B} - X | {X,B} grid acc | {X,B,L} shares | {X,B,L} - X | {X,B,L} - MOSAIC | {X,B,L} grid acc |", "|---|---|---|---|---|---|---|---|"]
            for m, v in xb.items():
                w = s["xbl"].get(kk, {}).get(m, {})
                out.append(f"| `{m.replace('|', '/')}` | {v['shares']} | {f(v['d_vs_X'])}{sig(v['d_vs_X'])} | {v.get('grid_acc', float('nan')):.3f} | {w.get('shares', '-')} | "
                           f"{f(w.get('d_vs_X'))}{sig(w.get('d_vs_X'))} | {f(w.get('d_vs_mosaic'))}{sig(w.get('d_vs_mosaic'))} | {w.get('grid_acc', float('nan')):.3f} |")
        p2 = s["prop2"].get(kk, {})
        if p2:
            nv = sum(v["violation"] for v in p2.values())
            out += ["", f"Prop. 2 (in-sample, test): {nv} violations out of {len(p2)} knobs; held-out 3-grid >= naive mixing for "
                    f"{sum(v['heldout3_ge_mosaic'] for v in p2.values())}/{len(p2)}, >= X for {sum(v['heldout3_ge_X'] for v in p2.values())}/{len(p2)}."]
        cm = s["cmg"].get(kk)
        if cm:
            out += ["", "| CMG pool (prefix estimator) | #L | cov@k | d vs naive-mixing prefix (same seeds/shares) | d vs L-prefix | pass@1 |", "|---|---|---|---|---|---|"]
            for m, v in cm.items():
                if m.startswith("_"):
                    continue
                out.append(f"| `{m.replace('|', '/')}` | {v['nL']} | {f(v['cov'])} | {f(v['d_vs_mosaic_prefix'])}{sig(v['d_vs_mosaic_prefix'])} | "
                           f"{f(v['d_vs_L_prefix'])}{sig(v['d_vs_L_prefix'])} | {v['pass1']:.3f} |")
            if "_chosen_on_dev" in cm:
                out.append(f"\nCMG config chosen on dev: `{cm['_chosen_on_dev']}`.")
        w = s["winners"][kk]
        out += ["", f"Winner (test cov@k, all candidates chosen on dev): **{w['winner']}**; with pass@1 >= L - 2 pts: **{w['winner_acc_constrained']}**.", ""]
    out += ["### NFE-matched (grid budget = k x NFE/img)", ""]
    for b, row in s["nfe_frontier"].items():
        out.append(f"- {b} NFE: " + "; ".join(f"{n} (k={v['k']}) {v['cov']:.2f}" for n, v in sorted(row.items(), key=lambda x: -x[1]["cov"])))
    return out + [""]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--Ls", default="geneval_nokl,geneval_kl")
    a = ap.parse_args(argv)
    out = ["# Workstream C: compositions, compute-matched baselines, cross-member guidance", "",
           f"Generated {time.strftime('%Y-%m-%d %H:%M')} by mosaic.compose.report from results/compose/frontier_*/summary.json. "
           "CIs: paired bootstrap over test prompts, B=1000, 95%; * = CI above 0, (-) = below 0. Coverage = expected number of "
           "distinct correct modes (frozen protocol v1). U-statistic estimator except CMG (prefix; compare with its MOSAIC-prefix "
           "control on the same seeds).", ""]
    for L in a.Ls.split(","):
        p = os.path.join(RESULTS, "compose", f"frontier_{L}", "summary.json")
        if os.path.exists(p):
            out += section(json.load(open(p)))
        else:
            out += [f"## {L}: frontier not computed yet", ""]
    open(os.path.join(RESULTS, "compose", "REPORT.md"), "w").write("\n".join(out) + "\n")
    print("\n".join(out[:60]))


if __name__ == "__main__":
    main()
