"""Tab. 2 (tab:pairs) recomputed with the UNIFORM menu (2026-11-16, D1). CPU. python3 code/scripts/u1116_tables.py [--suffix _uniform]
-> results/gpu_plan_1116/tab2_uniform.{json,md}

Rows: the 5 models of tab:pairs plus SD3.5-M GenEval no-KL. Source per model: final<suffix>.json (the no-KL model's final.json already has
the uniform menu: pv1, pv1@0.75, pv1@0.5, pv3); next to it the paper's final.json (menu with plain rewrites only) for comparison.
Same quantities as paper/figures/make_pairs.py: MOSAIC = 'MOSAIC (1x NFE)', reference = 'strongest reference (1x)', k = 8, views u / a,
gain = held-out contrast (mean over 50 halvings; bootstrap SE and 95% CI from B x H halvings, choices re-made).
Also: modal choices at k = 4/8/16, MOSAIC minus plain rewrites, minus each new member alone, and the debt repaid on the restricted
prompts (final_r8<suffix>.json, view a).
"""
import argparse
import json
import os

_ROOT = os.environ.get("MOSAIC_ROOT", os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
ap = argparse.ArgumentParser()
ap.add_argument("--suffix", default="_uniform")
ap.add_argument("--out", default=os.path.join(_ROOT, "results", "gpu_plan_1116"))
a_ = ap.parse_args()
RES = os.path.join(_ROOT, "results")
MODELS = [("SD3.5-M GenEval (no KL)", f"{RES}/e2/geneval200__geneval_nokl", ""),
          ("SD3.5-M GenEval (KL)", f"{RES}/e2/geneval200__geneval_kl", a_.suffix),
          ("FLUX.1-dev GenEval", f"{RES}/e2b/flux-geneval", a_.suffix),
          ("FLUX.1-dev PickScore", f"{RES}/e2b/flux-pick", a_.suffix),
          ("SD3.5-M PickScore (KL)", f"{RES}/e2b/sd35-pick-kl", a_.suffix),
          ("SDXL Diffusion-DPO", f"{RES}/e2b/sdxl-dpo", a_.suffix)]
MK, SR = "MOSAIC (1x NFE)", "strongest reference (1x)"


def g(c):
    if not c:
        return "--"
    s = f"{c['cov']:+.2f} ± {c.get('se', float('nan')):.2f} [{c['ci'][0]:+.2f}, {c['ci'][1]:+.2f}]"
    return s + (" **" if c["ci"][0] >= 0.005 or c["ci"][1] <= -0.005 else "")


def pt(p):
    return f"{p['cov']:.2f} ± {p['cov_se']:.2f} / {100 * p['acc']:.1f}%" if p else "--"


out, L = {}, ["# Tab. 2 recomputed with the uniform menu (k = 8; held-out; mean ± bootstrap SE [95% CI]; ** CI excludes 0)", ""]
L += ["| model | judge | view | strongest ref. (uniform) | MOSAIC (uniform) | gain vs strongest ref. | MOSAIC − plain rewrites | MOSAIC choice | paper final.json: MOSAIC, gain |",
      "|---|---|---|---|---|---|---|---|---|"]
extra_lines = ["", "## MOSAIC minus each new member alone (k = 8)", ""]
choice_lines = ["", "## MOSAIC modal choices (uniform menu)", "", "| model | view | k=4 | k=8 | k=16 |", "|---|---|---|---|---|"]
debt_lines = ["", "## Restricted prompts (base >= 8 correct): debt repaid at the tuned accuracy (view a, k = 8)", ""]
for name, d, suf in MODELS:
    pu = os.path.join(d, f"final{suf}.json")
    if not os.path.exists(pu):
        L.append(f"| {name} | -- | -- | missing {os.path.basename(pu)} | | | | | |")
        continue
    U = json.load(open(pu))
    P0 = json.load(open(os.path.join(d, "final.json")))
    judge = "GenEval detector" if "geneval" in U["bench"] else "Soft-TIFA + VLM attributes"
    rec = dict(source=pu, paper_source=os.path.join(d, "final.json"), judge=judge, pv=U["pv"], per_view={})
    for v in ("u", "a"):
        R = U["per_k"]["8"][v]
        R0 = P0["per_k"]["8"][v]
        c = R["contrasts"].get(f"{MK} - {SR}")
        cpv = R["contrasts"].get(f"{MK} - prompt variants alone")
        c0 = R0["contrasts"].get(f"{MK} - {SR}")
        p = R["points"]
        rec["per_view"][v] = dict(strongest=p.get(SR), mosaic=p.get(MK), gain=c, minus_plain_rewrites=cpv, paper_mosaic=R0["points"].get(MK), paper_gain=c0,
                                  extras={kk: vv for kk, vv in R["contrasts"].items() if kk.startswith(f"{MK} - ") and kk.endswith(" alone")})
        L.append(f"| {name} | {judge} | {v} | {pt(p.get(SR))} ({(p.get(SR) or {}).get('choice', '')}) | {pt(p.get(MK))} | {g(c)} | {g(cpv)} | "
                 f"{(p.get(MK) or {}).get('choice', '--')} | {pt(R0['points'].get(MK))}, {g(c0)} |")
        for kk, vv in rec["per_view"][v]["extras"].items():
            if kk != f"{MK} - prompt variants alone":
                extra_lines.append(f"- {name}, view {v}: {kk}: {g(vv)}")
    for v in ("u", "a"):
        choice_lines.append(f"| {name} | {v} | " + " | ".join((U["per_k"].get(k, {}).get(v, {}).get("points", {}).get(MK) or {}).get("choice", "--") for k in ("4", "8", "16")) + " |")
    pr = os.path.join(d, f"final_r8{suf}.json")
    if os.path.exists(pr):
        Rr = json.load(open(pr))["per_k"]["8"]
        db = Rr.get("debt_restricted")
        if db:
            rec["debt_restricted"] = db
            debt_lines.append(f"- {name}: {db['prompts']} prompts, debt {db['debt']:.2f} [{db['debt_ci'][0]:.2f}, {db['debt_ci'][1]:.2f}]; repaid (view a): "
                              + ", ".join(f"{k_} {v_:.0f}%" for k_, v_ in db["repaid_pct_view_a"].items() if k_ in (MK, SR, "best single setting (1x)", "prompt variants alone", "tuned"))
                              + f"; MOSAIC choice {Rr['a']['points'].get(MK, {}).get('choice')}")
    out[name] = rec
os.makedirs(a_.out, exist_ok=True)
json.dump(out, open(os.path.join(a_.out, f"tab2{a_.suffix}.json"), "w"), indent=1)
open(os.path.join(a_.out, f"tab2{a_.suffix}.md"), "w").write("\n".join(L + extra_lines + choice_lines + debt_lines) + "\n")
print("\n".join(L + extra_lines + choice_lines + debt_lines))
