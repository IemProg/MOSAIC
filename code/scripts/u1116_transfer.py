"""D2 (2026-11-16): does a MOSAIC allocation fitted on GenEval150 transfer to other GenEval prompts? CPU, mosaic env.

python code/scripts/u1116_transfer.py [--B 500] [--H 2] [--ks 4,8,16]   -> results/transfer/sd35-geneval-nokl/transfer.{json,md}

Model: SD3.5-M + Flow-GRPO GenEval LoRA without KL (L = geneval_nokl). Verifier and modes exactly as final.json (GenEval detector, modes
protocol v1 without background, 16 paired seeds image_seed(id, j)). Menu = the members MOSAIC / the best single setting / the 19-setting
MOSAIC select in final.json, final_r8.json or final_softtifa.json at any k and view, plus tuned, base and plain rewrites:
  L, base, L|a=0.25, L|a=0.5, L|a=0.75, L|cads=0.1, L|eta=0.8, tsw:L|tau=0.2,rev=1, L|ig=0.2-0.8, pv1-L, pv1-L|a=0.75, pv1-L|a=0.5.
FIT set: GenEval150 (geneval200 pools, ids of geneval150_e2). TRANSFER set: data/prompts/geneval_xfer150.jsonl (150 GenEval prompts
disjoint from GenEval150 and from the teaser-mining prompts), same members sampled with the same seeds; rewrites of the transfer prompts
by the unchanged v1 generator (results/highacc/variants/v1x.jsonl, members pv1x-*).
Families (shared selection rule of analysis_portfolio / analysis_final; views u = no target, a = tuned accuracy - 2 pts on the fitting
prompts): MOSAIC (1x menu above), MOSAIC without rewrites (settings only), best single setting, prompt rewrites alone, naive mixing {L, B},
tuned, strongest reference (best of best single setting / naive mixing / rewrites alone that meets the target, by fitting-set coverage;
uniform shares are not available on this reduced menu).
Protocols:
  in-dist   final.json's protocol on GenEval150: choose on a random half, evaluate on the other half, 50 halvings; CIs from a paired prompt
            bootstrap B x H halvings with every choice re-made.
  transfer  choose on ALL of GenEval150, evaluate on all transfer prompts; bootstrap: fitting prompts and transfer prompts resampled
            independently (B draws), every choice re-made.
  transfer-half  choose on a random half of GenEval150 (the in-dist selection size), evaluate on all transfer prompts, 50 halvings;
            bootstrap B x H as in-dist. Same selection-set size as in-dist, so in-dist vs transfer-half isolates the prompt shift.
  oracle    in-dist protocol run on the transfer set itself (what a selection on the new prompts would reach).
"""
import argparse
import json
import os
import sys

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--ks", default="4,8,16")
ap.add_argument("--B", type=int, default=500)
ap.add_argument("--H", type=int, default=2)
ap.add_argument("--fit_bench", default="geneval200")
ap.add_argument("--eval_bench", default="geneval_xfer150")
ap.add_argument("--pv_fit", default="pv1")
ap.add_argument("--pv_eval", default="pv1x")
ap.add_argument("--out", default=None)
ap.add_argument("--allow_overlap", action="store_true", help="code test only (eval bench = fit bench)")
a_ = ap.parse_args()
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
sys.path.insert(0, HERE)
from mosaic.paths import RESULTS  # noqa: E402
from mosaic.io import load_prompts  # noqa: E402

L, BASE = "geneval_nokl", "base"
SETTINGS = [L, BASE, f"{L}|a=0.25", f"{L}|a=0.5", f"{L}|a=0.75", f"{L}|cads=0.1", f"{L}|eta=0.8", f"tsw:{L}|tau=0.2,rev=1", f"{L}|ig=0.2-0.8"]
PVS = [f"{{pv}}-{L}", f"{{pv}}-{L}|a=0.75", f"{{pv}}-{L}|a=0.5"]
FIT_MENU = SETTINGS + [p.format(pv=a_.pv_fit) for p in PVS]
EVAL_MENU = SETTINGS + [p.format(pv=a_.pv_eval) for p in PVS]
TO_EVAL = dict(zip(FIT_MENU, EVAL_MENU))
SRC = open(os.path.join(HERE, "analysis_portfolio.py")).read().split("res = dict(family=FAMILY, bench=args.bench")[0]


def load(bench, menu, ids_keep=None):
    argv0 = list(sys.argv)
    sys.argv = [sys.argv[0], "--L", L, "--bench", bench, "--ks", a_.ks, "--skip_ablation", "--menu", ";".join(m for m in menu if m not in (L, BASE))]
    g = {"__file__": os.path.join(HERE, "analysis_portfolio.py"), "__name__": "portfolio_lib"}
    exec(compile(SRC, "analysis_portfolio.py(head)", "exec"), g)
    sys.argv = argv0
    missing = [m for m in menu if m not in g["allm"]]
    if missing:
        raise SystemExit(f"{bench}: members without scores: {missing}")
    return g


GF = load(a_.fit_bench, FIT_MENU)
GE = load(a_.eval_bench, EVAL_MENU)
keep = {p["id"] for p in load_prompts("geneval150_e2")}
assert set(GF["ids"]) <= keep and len(GF["ids"]) == 150, (len(GF["ids"]), "fit prompts must be the 150 of final.json")
assert a_.allow_overlap or not set(GE["ids"]) & keep
PF, PE = GF["P"], GE["P"]
print(f"[transfer] fit P={PF} ({a_.fit_bench}), transfer P={PE} ({a_.eval_bench}); menu {len(FIT_MENU)}", flush=True)
NOPV = SETTINGS


def choose(G, k, sel, menu_kind):
    """-> {family: (menu, b, feasible_on_sel)} chosen on the prompts `sel` of bench G (shared rule)."""
    cov_pp, acc_pp, pp, rc = G["cov_pp"], G["acc_pp"], G["portfolio_points"], G["rule_choose"]
    names = {"fit": (FIT_MENU, f"{a_.pv_fit}-{L}"), "eval": (EVAL_MENU, f"{a_.pv_eval}-{L}")}[menu_kind]
    menu, pv = names
    nopv = [m for m in menu if m in NOPV]

    def pts(mn):
        return [(cov_pp(mn, b, k), acc_pp(mn, b, k), (tuple(mn), b)) for b in pp(mn, k, sel)]

    def single(mn):
        return [(cov_pp([m], (k,), k), acc_pp([m], (k,), k), ((m,), (k,))) for m in mn]
    fam = {"MOSAIC": pts(menu), "MOSAIC without rewrites": pts(nopv), "best single setting": single(menu),
           "prompt rewrites alone": single([pv]), "tuned": single([L]),
           "naive mixing": [(cov_pp([L, BASE], (x, k - x), k), acc_pp([L, BASE], (x, k - x), k), ((L, BASE), (x, k - x))) for x in range(k + 1)]}
    tA = G["acc1"][L][sel].mean() - 0.02
    out = {}
    for v, t in (("u", 0.0), ("a", tA)):
        for nm, F in fam.items():
            if nm in ("prompt rewrites alone", "tuned"):
                j, feas = 0, bool(F[0][1][sel].mean() >= t - 1e-12)
            else:
                j = rc(F, sel, t)
                feas = j is not None
            if j is None:
                continue
            c, a, mb = F[j]
            out[(v, nm)] = (mb, feas, float(c[sel].mean()))
        cands = [(out[(v, r)], r) for r in ("best single setting", "naive mixing", "prompt rewrites alone") if (v, r) in out and out[(v, r)][1]]
        if cands:
            x, r = max(cands, key=lambda z: z[0][2])
            out[(v, "strongest reference")] = x[:2] + (x[2], r)
    return out


def evaluate(G, ch, k, idx, mapping=None):
    """coverage / accuracy of chosen grids on prompts idx of bench G (names mapped fit -> eval when mapping is given)."""
    res = {}
    for key, val in ch.items():
        (mn, b) = val[0]
        mn2 = [mapping.get(m, m) for m in mn] if mapping else list(mn)
        res[key] = (float(G["cov_pp"](mn2, b, k)[idx].mean()), float(G["acc_pp"](mn2, b, k)[idx].mean()), val[1])
    return res


FAMS = ["MOSAIC", "MOSAIC without rewrites", "best single setting", "prompt rewrites alone", "naive mixing", "tuned", "strongest reference"]
CON = [("MOSAIC", "strongest reference"), ("MOSAIC", "best single setting"), ("MOSAIC", "prompt rewrites alone"), ("MOSAIC", "tuned"),
       ("MOSAIC", "naive mixing"), ("MOSAIC", "MOSAIC without rewrites"), ("MOSAIC without rewrites", "best single setting")]


def label(val, menu_names):
    (mn, b) = val[0]
    return ", ".join(f"{m.replace(L, 'L')} x{bi}" for m, bi in zip(mn, b) if bi)


def summarise(point_runs, boot_runs, choices):
    """point_runs: list of eval dicts; boot_runs: list of (averaged) eval dicts. -> per view: points + contrasts."""
    rec = {}
    for v in ("u", "a"):
        pts, cons = {}, {}
        for nm in FAMS:
            vals = [r[(v, nm)] for r in point_runs if (v, nm) in r]
            if not vals:
                continue
            bs = [r[(v, nm)][0] for r in boot_runs if (v, nm) in r]
            ch = [c for c in choices.get((v, nm), [])]
            pts[nm] = dict(cov=float(np.mean([x[0] for x in vals])), acc=float(np.mean([x[1] for x in vals])),
                           feasible_on_fit=float(np.mean([x[2] for x in vals])) * len(vals) / len(point_runs),
                           cov_se=float(np.std(bs, ddof=1)) if len(bs) > 1 else None,
                           cov_ci=[float(np.quantile(bs, q)) for q in (0.025, 0.975)] if len(bs) > 10 else None,
                           choice=max(sorted(set(ch)), key=ch.count) if ch else None)
        for x, y in CON:
            d = [r[(v, x)][0] - r[(v, y)][0] for r in point_runs if (v, x) in r and (v, y) in r]
            db = [r[(v, x)][0] - r[(v, y)][0] for r in boot_runs if (v, x) in r and (v, y) in r]
            if d and len(db) > 10:
                cons[f"{x} - {y}"] = dict(cov=float(np.mean(d)), se=float(np.std(db, ddof=1)),
                                          ci=[float(np.quantile(db, q)) for q in (0.025, 0.975)], n_boot=len(db))
        rec[v] = dict(points=pts, contrasts=cons)
    return rec


def avg(rr):
    keys = set().union(*[r.keys() for r in rr])
    return {k: tuple(np.mean([r[k][i] for r in rr if k in r]) for i in range(3)) for k in keys}


OUT = dict(L=L, fit_bench=a_.fit_bench, eval_bench=a_.eval_bench, P_fit=PF, P_eval=PE, menu_fit=FIT_MENU, menu_eval=EVAL_MENU,
           B=a_.B, H=a_.H, per_k={})
lines = [f"# D2 transfer: MOSAIC fitted on GenEval150 ({a_.fit_bench}, P={PF}), evaluated on {a_.eval_bench} (P={PE}); SD3.5-M {L}", "",
         "GenEval detector, modes v1 nobg, 16 paired seeds. Cells: distinct correct at k (mean ± bootstrap SE) [95% CI] / grid acc. "
         f"B = {a_.B} (x H = {a_.H} halvings for halving protocols); every choice re-made in every resample.", ""]
for k in [int(x) for x in a_.ks.split(",")]:
    allF, allE = np.arange(PF), np.arange(PE)
    rec_k = {}
    # ---- in-dist (final.json protocol) on the fit set, and the oracle on the transfer set
    for proto, G, Pn, kind in (("in-dist", GF, PF, "fit"), ("oracle", GE, PE, "eval")):
        r0 = np.random.default_rng(1)
        runs, chs = [], {}
        for _ in range(50):
            perm = r0.permutation(Pn)
            ch = choose(G, k, perm[: Pn // 2], kind)
            for kk, vv in ch.items():
                chs.setdefault(kk, []).append(label(vv, None))
            runs.append(evaluate(G, ch, k, perm[Pn // 2:]))
        rng = np.random.default_rng(0)
        boots = []
        for _ in range(a_.B):
            idx = rng.integers(0, Pn, Pn)
            rr = []
            for _ in range(a_.H):
                perm = idx[rng.permutation(Pn)]
                rr.append(evaluate(G, choose(G, k, perm[: Pn // 2], kind), k, perm[Pn // 2:]))
            boots.append(avg(rr))
        rec_k[proto] = summarise(runs, boots, chs)
        print(f"[transfer] k={k} {proto} done", flush=True)
    # ---- transfer: fit on all GenEval150, evaluate on all transfer prompts
    ch = choose(GF, k, allF, "fit")
    run = evaluate(GE, ch, k, allE, TO_EVAL)
    rng = np.random.default_rng(0)
    boots = []
    for _ in range(a_.B):
        fi, ei = rng.integers(0, PF, PF), rng.integers(0, PE, PE)
        boots.append(evaluate(GE, choose(GF, k, fi, "fit"), k, ei, TO_EVAL))
    rec_k["transfer"] = summarise([run], boots, {kk: [label(vv, None)] for kk, vv in ch.items()})
    print(f"[transfer] k={k} transfer done", flush=True)
    # ---- transfer-half: fit on a random half of GenEval150 (in-dist selection size), evaluate on all transfer prompts
    r0 = np.random.default_rng(1)
    runs, chs = [], {}
    for _ in range(50):
        perm = r0.permutation(PF)
        ch = choose(GF, k, perm[: PF // 2], "fit")
        for kk, vv in ch.items():
            chs.setdefault(kk, []).append(label(vv, None))
        runs.append(evaluate(GE, ch, k, allE, TO_EVAL))
    rng = np.random.default_rng(0)
    boots = []
    for _ in range(a_.B):
        fi, ei = rng.integers(0, PF, PF), rng.integers(0, PE, PE)
        rr = []
        for _ in range(a_.H):
            perm = fi[rng.permutation(PF)]
            rr.append(evaluate(GE, choose(GF, k, perm[: PF // 2], "fit"), k, ei, TO_EVAL))
        boots.append(avg(rr))
    rec_k["transfer-half"] = summarise(runs, boots, chs)
    print(f"[transfer] k={k} transfer-half done", flush=True)
    OUT["per_k"][str(k)] = rec_k
    lines += [f"## k = {k}", ""]
    for v in ("u", "a"):
        lines += [f"### view {v}", "", "| protocol | " + " | ".join(FAMS) + " |", "|---" * (len(FAMS) + 1) + "|"]
        for proto in ("in-dist", "transfer", "transfer-half", "oracle"):
            P_ = rec_k[proto][v]["points"]
            cells = []
            for nm in FAMS:
                x = P_.get(nm)
                cells.append("--" if not x else f"{x['cov']:.2f} ± {x['cov_se']:.2f} / {100 * x['acc']:.1f}%" + ("*" if x["feasible_on_fit"] < 0.5 else ""))
            lines.append(f"| {proto} | " + " | ".join(cells) + " |")
        lines += ["", "| protocol | " + " | ".join(f"{x} − {y}" for x, y in CON) + " |", "|---" * (len(CON) + 1) + "|"]
        for proto in ("in-dist", "transfer", "transfer-half", "oracle"):
            C_ = rec_k[proto][v]["contrasts"]
            lines.append(f"| {proto} | " + " | ".join((lambda z: f"{z['cov']:+.2f} ± {z['se']:.2f} [{z['ci'][0]:+.2f}, {z['ci'][1]:+.2f}]" if z else "--")(
                C_.get(f"{x} - {y}")) for x, y in CON) + " |")
        lines += ["", "Modal choices: " + "; ".join(f"{proto}/{nm}: {rec_k[proto][v]['points'][nm]['choice']}" for proto in ("in-dist", "transfer", "oracle")
                                                    for nm in ("MOSAIC", "best single setting") if nm in rec_k[proto][v]["points"]), ""]
import analysis_provenance as prov  # noqa: E402
prov.stamp(OUT, __file__)
od = a_.out or os.path.join(RESULTS, "transfer", "sd35-geneval-nokl")
os.makedirs(od, exist_ok=True)
json.dump(OUT, open(os.path.join(od, "transfer.json"), "w"), indent=1, default=float)
open(os.path.join(od, "transfer.md"), "w").write("\n".join(lines) + "\n")
print("\n".join(lines))
