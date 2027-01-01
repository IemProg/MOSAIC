"""E7 primary evaluation (amendment D1, results/e7/DECISION.md): full-menu MOSAIC vs the same menu + complement C (CPU).

python3 code/scripts/e7_menu_eval.py --cs e7bases0ep100,e7bases1ep100,e7bases2ep100 [--score geneval|vqa_soft_tifa] [--pv pv1-geneval_nokl]
Uses WS-A's MOSAIC machinery (code/scripts/analysis_portfolio.py head, as analysis_menu_ext.py does): greedy Lagrangian share
vectors fitted on the selection half + the shared rule (argmax selection-half coverage s.t. selection-half grid accuracy >= t),
evaluated on the other half, 50 halvings; 95% CIs = paired prompt bootstrap B x H halvings with every choice re-made.
  MOSAIC      = menu M (WS-A DEFAULT_MENU, 19 settings, + prompt variants when --pv is given and complete)
  MOSAIC+C_s  = menu M + C_s; candidate set = its own greedy points UNION M's points (union rule, THEORY E4(ii)), so it is
                never below MOSAIC on the selection half
  C_s alone, tuned L, best single setting (reference rows)
Views: tL = acc >= L's selection-half accuracy (pre-registered primary), a = L - 2 pts, u = unconstrained.
Primary contrast: mean over seeds of [MOSAIC+C_s - MOSAIC] coverage@8 at view tL.
Writes results/e7/menu_eval_<score>[_<tag>].{json,md}.
"""
import argparse
import datetime
import hashlib
import json
import os
import sys

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--cs", required=True, help="comma-separated complement members (one per seed)")
ap.add_argument("--L", default="geneval_nokl")
ap.add_argument("--pv", default="pv1-geneval_nokl")
ap.add_argument("--score", default="geneval")
ap.add_argument("--ks", default="4,8,16")
ap.add_argument("--B", type=int, default=300)
ap.add_argument("--H", type=int, default=2)
ap.add_argument("--tag", default="")
a_ = ap.parse_args()
if not a_.tag.startswith("DRYRUN") and (a_.B < 300 or a_.H < 2):
    sys.exit("decision/interim runs must use B >= 300 and H >= 2 (pre-registered); use --tag DRYRUN_* for smoke tests")
CS = [c for c in a_.cs.split(",") if c]
HERE = os.path.dirname(os.path.abspath(__file__))
head = open(os.path.join(HERE, "analysis_portfolio.py")).read().split("res = dict(family=FAMILY, bench=args.bench")[0]
argv0 = list(sys.argv)
extra = ";".join(([a_.pv] if a_.pv else []) + CS)
if a_.score == "softtifa":
    # held-out judge (WS-M Qwen3-VL Soft-TIFA, results/metrics/verifier/scores/<family>/<member>/<bench>/scores_softtifa_qwen3vl.jsonl):
    # correctness from Soft-TIFA, mode keys (protocol v1) from the detector boxes/colours of the GenEval rows -- the convention of
    # WS-H (mosaic.highacc.sim) and of WS-A's Soft-TIFA rows. Images without a Soft-TIFA verdict are dropped (incomplete members
    # then leave the menu, reported in the output).
    sys.path.insert(0, os.path.join(HERE, ".."))
    import mosaic.analyze as _an
    from mosaic.io import read_jsonl as _rj
    from mosaic.tags import member_tag as _mt
    _orig = _an.load_scores

    def _ls(family, member, bench, score, tag=""):
        g = _orig(family, member, bench, "geneval", tag)
        pth = os.path.join(os.path.dirname(HERE), "..", "results", "metrics", "verifier", "scores", family, _mt(member),
                           bench + (f"__{tag}" if tag else ""), "scores_softtifa_qwen3vl.jsonl")
        st = {(r["id"], r["j"]): bool(r["correct"]) for r in _rj(pth)} if os.path.exists(pth) else {}
        return {k: dict(v, correct=st[k]) for k, v in g.items() if k in st}

    _an.load_scores = _ls
    PF_SCORE = "geneval"     # analysis_portfolio then uses modes v1 (detector keys) with the Soft-TIFA correctness
else:
    PF_SCORE = a_.score
sys.argv = [sys.argv[0], "--ks", a_.ks, "--skip_ablation", "--L", a_.L, "--score", PF_SCORE, "--extra", extra]
g = {"__file__": os.path.join(HERE, "analysis_portfolio.py"), "__name__": "portfolio_lib"}
exec(compile(head, "analysis_portfolio.py(head)", "exec"), g)
sys.argv = argv0
P, L, acc1, allm = g["P"], g["L"], g["acc1"], g["allm"]
cov_pp, acc_pp, portfolio_points, rule_choose = (g[x] for x in ("cov_pp", "acc_pp", "portfolio_points", "rule_choose"))
PV = a_.pv if a_.pv and a_.pv in allm else None
MENU = [m for m in g["DEFAULT_MENU"] if m not in CS]
if PV and PV not in MENU:      # analysis_portfolio adds --extra members to DEFAULT_MENU; make the prompt-variants member explicit
    MENU.append(PV)
assert (PV is None) or (PV in MENU), "prompt-variants member must be in the MOSAIC baseline menu (Amendment 1)"
assert not any(c in MENU for c in CS), "complements must not be in the baseline menu"
CS_ok = [c for c in CS if c in allm]
print(f"[e7-menu] P={P}, menu {len(MENU)} (prompt variants: {PV}), complements available {CS_ok} of {CS}", flush=True)
if not CS_ok:
    sys.exit("no complement member with a complete pool")


def families(k, sel):
    fam = {}
    old = portfolio_points(MENU, k, sel)
    fam["MOSAIC"] = [(cov_pp(MENU, b, k), acc_pp(MENU, b, k)) for b in old]
    for c in CS_ok:
        M2 = MENU + [c]
        pts = set(portfolio_points(M2, k, sel)) | {tuple(b) + (0,) for b in old}     # union rule
        fam[f"MOSAIC+C[{c}]"] = [(cov_pp(M2, b, k), acc_pp(M2, b, k)) for b in pts]
        fam[f"C[{c}]"] = [(cov_pp([c], (k,), k), acc1[c])]
    fam["best single setting"] = [(cov_pp([m], (k,), k), acc1[m]) for m in MENU]
    fam["tuned"] = [(cov_pp([L], (k,), k), acc1[L])]
    return fam


FIXED = ("tuned",) + tuple(f"C[{c}]" for c in CS_ok)


def run(k, sel, ev):
    fam = families(k, sel)
    ts = {"tL": acc1[L][sel].mean(), "a": acc1[L][sel].mean() - 0.02, "u": 0.0}
    out = {}
    for v, t in ts.items():
        for nm, F in fam.items():
            if nm in FIXED:
                c, a = F[0]
                out[(v, nm)] = (float(c[ev].mean()), float(a[ev].mean()), bool(a[sel].mean() >= t - 1e-12))
                continue
            j = rule_choose([(c, a, i) for i, (c, a) in enumerate(F)], sel, t)
            out[(v, nm)] = None if j is None else (float(F[j][0][ev].mean()), float(F[j][1][ev].mean()))
    return out


def seed_mean_diff(r, v):
    d = [r[(v, f"MOSAIC+C[{c}]")][0] - r[(v, "MOSAIC")][0] for c in CS_ok if r.get((v, f"MOSAIC+C[{c}]")) and r.get((v, "MOSAIC"))]
    return float(np.mean(d)) if d else None


VIEWS = ["tL", "a", "u"]
res = dict(exp="e7", score=a_.score, L=L, P=P, menu=MENU, prompt_variants=PV, complements=CS_ok, missing_complements=[c for c in CS if c not in CS_ok],
           created=datetime.datetime.now().isoformat(timespec="seconds"), command=" ".join(["python3"] + sys.argv), per_k={})
res["code_sha"] = {f: hashlib.sha256(open(os.path.join(HERE, f), "rb").read()).hexdigest()[:16] for f in ("e7_menu_eval.py", "analysis_portfolio.py")}
md = [f"# E7: full-menu MOSAIC vs MOSAIC + complement ({a_.score}; P = {P}; menu {len(MENU)} settings; prompt variants: {PV})", "",
      f"`{res['command']}` ({res['created']}). Selection/evaluation halvings (50), shared rule, union rule; CIs: paired prompt bootstrap "
      f"B = {a_.B} x {a_.H} halvings, choices re-made. Views: tL acc >= tuned's (primary), a tuned - 2 pts, u unconstrained.", ""]
for k in [int(x) for x in a_.ks.split(",")]:
    r0 = np.random.default_rng(1)
    runs = []
    for _ in range(50):
        perm = r0.permutation(P)
        runs.append(run(k, perm[: P // 2], perm[P // 2:]))
    rng = np.random.default_rng(0)
    boot = {v: [] for v in VIEWS}
    boot_s = {(v, c): [] for v in VIEWS for c in CS_ok}
    for _ in range(a_.B):
        idx = rng.integers(0, P, P)
        rr = []
        for _ in range(a_.H):
            perm = idx[rng.permutation(P)]
            rr.append(run(k, perm[: P // 2], perm[P // 2:]))
        for v in VIEWS:
            d = [seed_mean_diff(r, v) for r in rr]
            d = [x for x in d if x is not None]
            if d:
                boot[v].append(np.mean(d))
            for c in CS_ok:
                ds = [r[(v, f"MOSAIC+C[{c}]")][0] - r[(v, "MOSAIC")][0] for r in rr if r.get((v, f"MOSAIC+C[{c}]")) and r.get((v, "MOSAIC"))]
                if ds:
                    boot_s[(v, c)].append(np.mean(ds))
    fams = list(dict.fromkeys(n_ for _, n_ in runs[0].keys()))
    rec = {}
    md += [f"## k = {k}", "", "| view | " + " | ".join(fams) + " |", "|---" * (len(fams) + 1) + "|"]
    for v in VIEWS:
        row, cells = {}, []
        for nm in fams:
            vals = [r[(v, nm)] for r in runs if r.get((v, nm))]
            if not vals:
                cells.append("infeasible"); continue
            c_, a__ = float(np.mean([x[0] for x in vals])), float(np.mean([x[1] for x in vals]))
            feas = float(np.mean([x[2] for x in vals])) if len(vals[0]) > 2 else len(vals) / len(runs)
            row[nm] = dict(cov=c_, acc=a__, feasible=feas)
            cells.append(f"{c_:.2f} / {100 * a__:.1f}%" + ("*" if feas < 0.5 else ""))
        dm = [seed_mean_diff(r, v) for r in runs]
        dm = [x for x in dm if x is not None]
        con = dict(seed_mean=dict(cov=float(np.mean(dm)) if dm else None,
                                  ci=[float(np.quantile(boot[v], q)) for q in (0.025, 0.975)] if boot[v] else None,
                                  ci975=[float(np.quantile(boot[v], q)) for q in (0.0125, 0.9875)] if boot[v] else None,
                                  boot_mean=float(np.mean(boot[v])) if boot[v] else None, B=a_.B, H=a_.H),
                   per_seed={c: dict(cov=float(np.mean([r[(v, f"MOSAIC+C[{c}]")][0] - r[(v, "MOSAIC")][0] for r in runs
                                                         if r.get((v, f"MOSAIC+C[{c}]")) and r.get((v, "MOSAIC"))] or [np.nan])),
                                     ci=[float(np.quantile(boot_s[(v, c)], q)) for q in (0.025, 0.975)] if boot_s[(v, c)] else None)
                             for c in CS_ok})
        rec[v] = dict(points=row, contrast_MOSAIC_plus_C_minus_MOSAIC=con)
        md.append(f"| {v} | " + " | ".join(cells) + " |")
    md += ["", "| view | MOSAIC+C − MOSAIC (seed mean) [95% CI] | per seed |", "|---|---|---|"]
    for v in VIEWS:
        c = rec[v]["contrast_MOSAIC_plus_C_minus_MOSAIC"]
        sm = c["seed_mean"]
        md.append(f"| {v} | " + (f"{sm['cov']:+.3f} [{sm['ci'][0]:+.3f}, {sm['ci'][1]:+.3f}] (bootstrap mean {sm['boot_mean']:+.3f})" if sm["cov"] is not None and sm["ci"] else "--")
                  + " | " + ", ".join(f"{x['cov']:+.3f}" for x in c["per_seed"].values()) + " |")
    md.append("")
    res["per_k"][str(k)] = rec
    print(f"[e7-menu] k={k} done", flush=True)
if "8" in res["per_k"]:
    c = res["per_k"]["8"]["tL"]["contrast_MOSAIC_plus_C_minus_MOSAIC"]["seed_mean"]
    res["primary"] = dict(view="tL", k=8, diff=c, success=bool(c["ci975"] and c["ci975"][0] > 0),
                          rule="97.5% CI lower bound > 0 (Bonferroni over the two variants; run once per variant)")
    md.append(f"**Primary (k = 8, view tL, {a_.score}; B = {a_.B} x H = {a_.H}): MOSAIC+C − MOSAIC = {c['cov']:+.3f} [{c['ci'][0]:+.3f}, {c['ci'][1]:+.3f}] (bootstrap mean {c['boot_mean']:+.3f}) -> "
              f"{'SUCCESS' if res['primary']['success'] else 'not met'} (97.5% CI {c['ci975'][0]:+.3f}, {c['ci975'][1]:+.3f})**")
_root = os.environ.get("MOSAIC_ROOT", os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
out = os.environ.get("E7_OUT_DIR", os.path.join(_root, "results", "e7")) + f"/menu_eval_{a_.score}" + (f"_{a_.tag}" if a_.tag else "")
json.dump(res, open(out + ".json", "w"), indent=1, default=float)
open(out + ".md", "w").write("\n".join(md) + "\n")
print("\n".join(md))
