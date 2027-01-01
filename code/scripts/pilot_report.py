"""Compile results/pilot/*/summary.json into results/pilot/REPORT.md (G1 gate of PLAN.md §2).

python scripts/pilot_report.py
"""
import glob
import json
import os
import time

_ROOT = os.environ.get("MOSAIC_ROOT", os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
O = os.path.join(_ROOT, "results", "pilot")
rows = []
for f in sorted(glob.glob(os.path.join(O, "*", "summary.json"))):
    rows.append((os.path.basename(os.path.dirname(f)), json.load(open(f))))

L = [f"# Pilot report (memo §7; generated {time.strftime('%Y-%m-%d %H:%M')} by code/scripts/pilot_report.py)", ""]
L += ["SD3.5-M, 512 px, 40 steps, CFG 4.5, n = 32 paired seeds per prompt and member. GenEval200 (stratified, "
      "official GenEval verifier) and OCR150 (longest Flow-GRPO text-test strings, Flow-GRPO OCR criterion). "
      "pass@k unbiased; held-out = split chosen on half of the prompts, evaluated on the other half (50 halvings); "
      "cross-fitted oracle = per-prompt endpoint chosen on 16 images, evaluated on the other 16. Coverage uses the "
      "frozen mode protocol (configs/modes.yaml).", ""]

gate = {}
for name, r in rows:
    K = [str(k) for k in r["K"]]
    t = r["passk"]
    L += [f"## {name}: S = {r['S']}, C = {r['C']}" + (f", third = {r['third']}" if r.get("third") else ""), "",
          f"P = {r['P']} prompts, n = {r['n']}; modes sha256 {r.get('modes_sha256', '?')[:12]}, DINOv2 tau {r.get('tau')}", ""]
    L.append("| k | pass S | pass C | best split (a) | held-out gain (pts) | cross-fit oracle gain (pts) |")
    L.append("|---|---|---|---|---|---|")
    best_ho, best_orc = -1e9, -1e9
    for k in K:
        x = t[k]
        end = max(x["pass_S"], x["pass_C"])
        orc = x.get("oracle_crossfit")
        og = 100 * (orc - end) if orc is not None else None
        best_ho = max(best_ho, 100 * x["heldout_gain"])
        if og is not None:
            best_orc = max(best_orc, og)
        L.append(f"| {k} | {x['pass_S']:.3f} | {x['pass_C']:.3f} | {x['best']:.3f} ({x['a_best']}) | "
                 f"{100 * x['heldout_gain']:+.2f} ± {100 * x['heldout_gain_sd']:.2f} | "
                 + (f"{og:+.2f}" if og is not None else "-") + " |")
    cov8 = None
    for mname in ("modes_v1", "modes_v1_nobg"):
        c = r.get("coverage", {}).get(mname)
        if c and "8" in c:
            cov8 = c["8"]
            L += ["", f"Correct-mode coverage ({mname}) at k=8: S {cov8['cov_S']:.2f}, C {cov8['cov_C']:.2f}, best split "
                      f"{cov8['best']:.2f} (a={cov8['a_best']}), held-out gain {cov8['heldout_gain']:+.3f} "
                      f"({100 * cov8['rel_gain_heldout']:+.1f}% rel.); % of pooled modes S/C/best "
                      f"{100 * cov8['frac_S']:.0f}/{100 * cov8['frac_C']:.0f}/{100 * cov8['frac_best']:.0f}"]
            break
    if "mean_pairwise_cos_dist" in r:
        L += ["", "DINOv2 mean pairwise cosine distance: " + ", ".join(f"{m} {v:.3f}" for m, v in r["mean_pairwise_cos_dist"].items())]
    if r.get("third"):
        L += ["", "Three-member grid: " + ", ".join(f"k={k}: {t[k]['best3']:.3f} {tuple(t[k]['bud3'])}" for k in K)]
    for mname, c in r.get("coverage", {}).items():
        L += ["", f"Correct-mode coverage@k ({mname}; mean modes per prompt in the pooled set {c[K[0]]['n_modes']:.1f}):", "",
              "| k | " + " | ".join(K) + " |", "|---|" + "---|" * len(K)]
        L.append("| cov S / C | " + " | ".join(f"{c[k]['cov_S']:.2f} / {c[k]['cov_C']:.2f}" for k in K) + " |")
        L.append("| best split (a) | " + " | ".join(f"{c[k]['best']:.2f} ({c[k]['a_best']})" for k in K) + " |")
        L.append("| held-out gain (rel.) | " + " | ".join(f"{c[k]['heldout_gain']:+.2f} ({100 * c[k]['rel_gain_heldout']:+.1f}%)" for k in K) + " |")
    L += ["", f"Full tables: `{name}/table.md`, figure `{name}/passk.png`.", ""]
    gate[name] = dict(heldout_pts=best_ho, oracle_pts=best_orc,
                      cov8_rel=(100 * cov8["rel_gain_heldout"]) if cov8 else None)

L += ["## G1 gate (PLAN.md §2: kill if held-out pass@k gain < 1 pt at all k AND cov@8 held-out gain < 5% rel. "
      "AND cross-fitted oracle gain < 2 pts, on both sets)", ""]
L.append("| pair | max held-out pass@k gain (pts) | cov@8 held-out gain (% rel.) | max cross-fit oracle gain (pts) | passes |")
L.append("|---|---|---|---|---|")
for name, g in gate.items():
    ok = g["heldout_pts"] >= 1 or (g["cov8_rel"] is not None and g["cov8_rel"] >= 5) or g["oracle_pts"] >= 2
    L.append(f"| {name} | {g['heldout_pts']:+.2f} | " + (f"{g['cov8_rel']:+.1f}" if g["cov8_rel"] is not None else "-")
             + f" | {g['oracle_pts']:+.2f} | {'yes' if ok else 'no'} |")
open(os.path.join(O, "REPORT.md"), "w").write("\n".join(L) + "\n")
print("\n".join(L))

# Teaser selection (figures agent, 2026-10-24): pick the Fig. 1 example from the scored pilot and render
# MOSAIC/figures/previews/teaser_top{1..5}.png + teaser.pdf. Never fails the report.
try:
    import subprocess as _sp
    import sys as _sys
    _sp.run([_sys.executable, os.path.join(os.path.dirname(os.path.abspath(__file__)), "select_teaser.py")],
            check=False, env=dict(os.environ, PYTHONPATH=os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
except Exception as _e:  # noqa: BLE001
    print("select_teaser failed:", _e)
