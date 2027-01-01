"""Workstream C frontier (CPU): compute-matched baselines, {X,B}, {X,B,L}, grid time corridor, CMG, per k.
Every choice (knob value, shares, CMG config) is made on the dev split and reported on the test split
(mosaic.compose.splits), with paired bootstrap CIs over test prompts (B = 1000).

python -m mosaic.compose.frontier --L geneval_nokl [--ks 1,2,4,8,16] [--out ../results/compose/frontier_geneval_nokl]

Members: endpoints, the E2 P0 corridor/knob members (scripts/corridor_members.py --group p0), any p1 member with
complete scores, and every workstream-C pool for this LoRA (results/sd35m/{cmg,apg,oscar,temp}-<L>__*).
Estimators: U-statistic for i.i.d. / batch-coupled members; prefix (images j<k) for block-causal CMG, compared
with the MOSAIC-prefix control on the same seeds and role schedule (= CMG at strength 0), and with the
prefix value of every single member (like-for-like, paired by seed).
"""
from __future__ import annotations

import argparse
import glob
import hashlib
import json
import os
import subprocess
import sys
import time

import numpy as np

from .. import modes as md
from ..members import MemberSpec
from ..paths import RESULTS, ROOT
from .grid_eval import Pools, boot_ci, choose_on_dev
from .methods import Method
from .splits import split_ids

STEPS = 40
CODE_FILES = ["mosaic/compose/frontier.py", "mosaic/compose/grid_eval.py", "mosaic/compose/splits.py",
              "mosaic/passk.py", "mosaic/modes.py", "mosaic/analyze.py"]


def code_sha():
    h = hashlib.sha256()
    for f in CODE_FILES:
        h.update(open(os.path.join(ROOT, "code", f), "rb").read())
    return h.hexdigest()[:16]


def family_of(m: str, L: str) -> str:
    if m == L:
        return "L"
    if m == "base":
        return "B"
    if "__" in m and m.split("-")[0] in ("cmg", "apg", "oscar", "temp", "tiles"):
        return Method.parse(m).kind
    s = MemberSpec.parse(m)
    if s.kind == "base":
        return "base-knob"
    if s.kind == "vmix":
        return "vmix"
    if s.kind == "tsw":
        return "tsw-rev" if s.rev else "tsw-fwd"
    for k in ("pg", "cads", "eta", "ig", "cfg", "temp"):
        if f"{k}=" in m:
            return k
    return "weights"


def nfe_img(m: str) -> float:
    """Transformer evaluations per image (CFG = 2 per step). vmix = 2 models per step. ig as implemented (both
    branches always evaluated; a skip-uncond implementation would cost 2*0.4+0.6 = 1.6 per step)."""
    return 2 * STEPS * (2 if m.startswith("vmix:") else 1)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--L", required=True)
    ap.add_argument("--bench", default="geneval200")
    ap.add_argument("--ks", default="1,2,4,8,16")
    ap.add_argument("--n", type=int, default=16)
    ap.add_argument("--B", type=int, default=1000)
    ap.add_argument("--acc_tol", type=float, default=0.02, help="pass@1 tolerance vs L for the constrained winner")
    ap.add_argument("--out", default=None)
    ap.add_argument("--min_frac", type=float, default=1.0, help="<1: use only prompts complete for all members covering >= this fraction")
    a = ap.parse_args(argv)
    t0 = time.time()
    L, K = a.L, [int(k) for k in a.ks.split(",")]
    here = os.path.join(ROOT, "code", "scripts", "corridor_members.py")
    cand = []
    for g in ("p0", "p1"):
        cand += subprocess.run([sys.executable, here, "--sharp", L, "--w_rlg", "1.4", "--group", g],
                               capture_output=True, text=True).stdout.strip().split(";")
    cand += ["base|cfg=3", "base|cfg=7"]
    ours = sorted(os.path.basename(p) for k in ("cmg", "apg", "oscar", "temp") for p in glob.glob(os.path.join(RESULTS, "sd35m", f"{k}-{L}__*")))
    members = [L, "base"] + [m for m in dict.fromkeys(cand + ours) if m and m not in (L, "base")]
    S = split_ids(a.bench)
    P = {sp: Pools(members, S[sp], a.bench, a.n, min_frac=a.min_frac) for sp in ("dev", "test")}
    dev, test = P["dev"], P["test"]
    have_test = set(test.members)
    have_dev = set(dev.members)
    print(f"[frontier] L={L} members with complete test scores: {len(have_test)}; dev: {len(have_dev)}", flush=True)
    if L not in have_test or "base" not in have_test:
        raise SystemExit("endpoints missing")
    res = dict(L=L, bench=a.bench, n=a.n, K=K, split=dict(dev=len(P["dev"].ids), test=len(P["test"].ids)),
               modes_sha256=md.modes_hash(), code_sha=code_sha(), command=" ".join(["python -m mosaic.compose.frontier"] + (argv or sys.argv[1:])),
               members_test=sorted(have_test), members_dev_missing=sorted(set(members) - have_dev),
               members_test_missing={m: test.missing[m] for m in members if m not in have_test and test.missing.get(m, 0) < len(S["test"]) * a.n},
               nfe_per_image={m: nfe_img(m) for m in have_test}, singles={}, families={}, mosaic={}, xb={}, xbl={},
               prop2={}, time_grid={}, cmg={}, winners={}, nfe_frontier={})
    sec = {}
    for m in have_test:
        from ..io import read_jsonl_glob
        from ..paths import run_dir
        from ..tags import member_tag
        rows = read_jsonl_glob(os.path.join(run_dir("sd35m", member_tag(m), a.bench), "index", "*.jsonl"))
        ss = [r["sec"] for r in rows if r["id"] in set(S["test"]) and "sec" in r]
        sec[m] = float(np.median(ss)) if ss else None
    res["sec_per_image_median"] = sec
    iid = [m for m in have_test if m not in test.roles]          # U-statistic members (incl. batch-coupled PG/OSCAR)
    joint = [m for m in have_test if m in test.roles]            # block-causal CMG pools (prefix estimator)

    def ci(x):
        return boot_ci(x, a.B)

    def gacc(ms, bud):
        """Grid accuracy (expected fraction of correct tiles) on test for budgets bud over members ms."""
        return float(sum(b * test.cor[m].mean() for m, b in zip(ms, bud)) / max(sum(bud), 1))

    for k in K:
        kk = str(k)
        # ---- singles (U-stat) ----
        sing = {}
        vec = {}
        for m in iid:
            for kind in ("cov", "pass"):
                vt = test.grid_table([m], k, kind)[0][:, 0]
                vec[(m, kind)] = vt
                vd = dev.grid_table([m], k, kind)[0][:, 0] if m in have_dev else None
                sing.setdefault(m, {})[kind] = dict(test=float(vt.mean()), dev=None if vd is None else float(vd.mean()))
        res["singles"][kk] = sing
        # ---- families: knob value chosen on dev (cov@k) ----
        fams = {}
        for m in iid:
            if m in have_dev:
                fams.setdefault(family_of(m, L), []).append(m)
        for m in iid:                                   # single fixed-config baselines sampled on test only (APG, OSCAR, temp)
            if m not in have_dev:
                fams.setdefault(family_of(m, L) + " (fixed, test only)", []).append(m)
        famres = {}
        for f, ms in fams.items():
            best = max(ms, key=lambda m: sing[m]["cov"]["dev"] if sing[m]["cov"]["dev"] is not None else 0.0)
            famres[f] = dict(choice=best, options=len(ms), cov=ci(vec[(best, "cov")]), pass_k=ci(vec[(best, "pass")]),
                             pass1=float(test.cor[best].mean()), nfe_img=nfe_img(best),
                             d_vs_L=ci(vec[(best, "cov")] - vec[(L, "cov")]))
        res["families"][kk] = famres
        # ---- MOSAIC {L,B} ----
        Td, buds = dev.grid_table([L, "base"], k)
        Tt, _ = test.grid_table([L, "base"], k)
        bi = choose_on_dev(Td)
        mosaic_vec = Tt[:, bi]
        Tpd, _ = dev.grid_table([L, "base"], k, "pass")
        Tpt, _ = test.grid_table([L, "base"], k, "pass")
        res.setdefault("mosaic_curve", {})[kk] = [dict(shares=list(bd), cov=float(Tt[:, j].mean()), grid_acc=gacc([L, "base"], bd))
                                                   for j, bd in enumerate(buds)]
        res["mosaic"][kk] = dict(shares=list(buds[bi]), cov=ci(mosaic_vec), pass_k=ci(Tpt[:, bi]),
                                 pass1=float((buds[bi][0] * test.cor[L].mean() + buds[bi][1] * test.cor["base"].mean()) / k),
                                 d_vs_L=ci(mosaic_vec - vec[(L, "cov")]))
        # ---- {X,B} and {X,B,L}, Prop. 2 ----
        xb, xbl, p2 = {}, {}, {}
        for m in iid:
            if m in (L, "base") or m not in have_dev:
                continue
            T2d, b2 = dev.grid_table([m, "base"], k)
            T2t, _ = test.grid_table([m, "base"], k)
            i2 = choose_on_dev(T2d)
            xb[m] = dict(shares=list(b2[i2]), cov=float(T2t[:, i2].mean()), grid_acc=gacc([m, "base"], b2[i2]),
                         d_vs_X=ci(T2t[:, i2] - vec[(m, "cov")]))
            if k <= 16:
                T3d, b3 = dev.grid_table([m, "base", L], k)
                T3t, _ = test.grid_table([m, "base", L], k)
                i3 = choose_on_dev(T3d)
                xbl[m] = dict(shares=list(b3[i3]), cov=float(T3t[:, i3].mean()), grid_acc=gacc([m, "base", L], b3[i3]),
                              d_vs_X=ci(T3t[:, i3] - vec[(m, "cov")]), d_vs_mosaic=ci(T3t[:, i3] - mosaic_vec))
                # Prop. 2 (in-sample, test): best 3-grid >= best 2-split {L,B} and >= best single (guaranteed: nested)
                best3 = T3t.mean(0).max()
                p2[m] = dict(best3_insample=float(best3), best2_insample=float(Tt.mean(0).max()),
                             best_single=float(max(vec[(m, "cov")].mean(), vec[(L, "cov")].mean(), vec[("base", "cov")].mean())),
                             heldout3_ge_mosaic=bool(T3t[:, i3].mean() >= mosaic_vec.mean() - 1e-12),
                             heldout3_ge_X=bool(T3t[:, i3].mean() >= vec[(m, "cov")].mean() - 1e-12))
                p2[m]["violation"] = bool(best3 < max(p2[m]["best2_insample"], p2[m]["best_single"]) - 1e-9)
        res["xb"][kk], res["xbl"][kk], res["prop2"][kk] = xb, xbl, p2
        # Q1: best single knob X (chosen on dev among non-endpoint iid members) -> {X,B} - X on test
        knobs = [m for m in xb]
        if knobs:
            bx = max(knobs, key=lambda m: sing[m]["cov"]["dev"])
            res.setdefault("q1", {})[kk] = dict(best_X=bx, X_cov=ci(vec[(bx, "cov")]), XB=xb[bx], XBL=xbl.get(bx))
        # ---- grid time corridor: tiles with different tau (and orders), shares on dev ----
        tg = {}
        fwd = [m for m in iid if family_of(m, L) == "tsw-fwd" and m in have_dev]
        rev = [m for m in iid if family_of(m, L) == "tsw-rev" and m in have_dev]
        for name, ms in (("fwd", fwd), ("rev", rev)):
            if not ms or k > 16 or len(ms) > 3:
                continue
            grp = ["base"] + sorted(ms) + [L]
            Tgd, bg = dev.grid_table(grp, k)
            Tgt, _ = test.grid_table(grp, k)
            ig = choose_on_dev(Tgd)
            tg[name] = dict(members=grp, shares=list(bg[ig]), cov=ci(Tgt[:, ig]), grid_acc=gacc(grp, bg[ig]), d_vs_mosaic=ci(Tgt[:, ig] - mosaic_vec),
                            d_vs_best_single_tau=ci(Tgt[:, ig] - vec[(max(ms, key=lambda m: sing[m]["cov"]["dev"]), "cov")]))
        if fwd and rev and k <= 16:
            bf = max(fwd, key=lambda m: sing[m]["cov"]["dev"]); br = max(rev, key=lambda m: sing[m]["cov"]["dev"])
            grp = ["base", bf, br, L]
            Tgd, bg = dev.grid_table(grp, k)
            Tgt, _ = test.grid_table(grp, k)
            ig = choose_on_dev(Tgd)
            tg["both"] = dict(members=grp, shares=list(bg[ig]), cov=ci(Tgt[:, ig]), grid_acc=gacc(grp, bg[ig]), d_vs_mosaic=ci(Tgt[:, ig] - mosaic_vec))
        res["time_grid"][kk] = tg
        # ---- CMG (prefix; exact at multiples of the block size) ----
        if joint and k % 4 == 0:
            cm = {}
            for m in joint:
                roles = test.roles[m]
                pt = test.prefix(m, k, "cov"); pp = test.prefix(m, k, "pass")
                ctl = test.prefix(L, k, "cov", roles=roles)
                Lp = test.prefix(L, k, "cov")
                e = dict(nL=roles[:k].count("L"), cov=ci(pt), pass_k=float(pp.mean()),
                         pass1=float(np.mean([test.cor[m][:, j].mean() for j in range(k)])),
                         d_vs_mosaic_prefix=ci(pt - ctl), d_vs_L_prefix=ci(pt - Lp), mosaic_prefix=float(ctl.mean()))
                if m in have_dev:
                    e["dev_cov"] = float(dev.prefix(m, k, "cov").mean())
                    e["dev_d_vs_mosaic_prefix"] = float((dev.prefix(m, k, "cov") - dev.prefix(L, k, "cov", roles=dev.roles[m])).mean())
                cm[m] = e
            sel = [m for m in cm if "dev_cov" in cm[m]]
            if sel:
                best = max(sel, key=lambda m: cm[m]["dev_cov"])
                cm["_chosen_on_dev"] = best
            # prefix values of singles / families (like-for-like with CMG)
            cm["_prefix_singles"] = {m: float(test.prefix(m, k, "cov").mean()) for m in iid}
            res["cmg"][kk] = cm
        # ---- winners ----
        cands = {f"{f}:{v['choice']}": (v["cov"]["mean"], v["pass1"], v["nfe_img"]) for f, v in famres.items()}
        cands["MOSAIC"] = (res["mosaic"][kk]["cov"]["mean"], res["mosaic"][kk]["pass1"], 80.0)
        if kk in res.get("q1", {}):
            q = res["q1"][kk]
            cands[f"{{X,B}}:{q['best_X']}"] = (q["XB"]["cov"], q["XB"]["grid_acc"], nfe_img(q["best_X"]))
            if q["XBL"]:
                cands[f"{{X,B,L}}:{q['best_X']}"] = (q["XBL"]["cov"], q["XBL"]["grid_acc"], nfe_img(q["best_X"]))
        for name, v in tg.items():
            cands[f"time-grid-{name}"] = (v["cov"]["mean"], v["grid_acc"], 80.0)
        if kk in res["cmg"] and "_chosen_on_dev" in res["cmg"][kk]:
            b = res["cmg"][kk]["_chosen_on_dev"]
            cands[f"CMG:{b}"] = (res["cmg"][kk][b]["cov"]["mean"], res["cmg"][kk][b]["pass1"], 80.0)
        ranked = sorted(cands.items(), key=lambda x: -x[1][0])
        Lacc = float(test.cor[L].mean())
        res["winners"][kk] = dict(ranked=[(n, v[0], v[1], v[2]) for n, v in ranked],
                                  winner=ranked[0][0],
                                  winner_acc_constrained=next((n for n, v in ranked if v[1] is None or v[1] >= Lacc - a.acc_tol), None))
    # ---- NFE-matched frontier: budget = k x NFE/img ----
    for budget in (320, 640, 1280):
        row = {}
        for f, byk in ((f, {kk: res["families"][kk].get(f) for kk in res["families"]}) for f in {f for kk in res["families"] for f in res["families"][kk]}):
            for kk, v in byk.items():
                if v and int(kk) * v["nfe_img"] == budget:
                    row[f] = dict(k=int(kk), choice=v["choice"], cov=v["cov"]["mean"])
        for kk, v in res["mosaic"].items():
            if int(kk) * 80 == budget:
                row["MOSAIC"] = dict(k=int(kk), cov=v["cov"]["mean"])
        res["nfe_frontier"][str(budget)] = row
    out = a.out or os.path.join(RESULTS, "compose", f"frontier_{L}")
    os.makedirs(out, exist_ok=True)
    res["seconds"] = time.time() - t0
    json.dump(res, open(os.path.join(out, "summary.json"), "w"), indent=1)
    print(f"[frontier] wrote {out}/summary.json ({res['seconds']:.0f}s)")


if __name__ == "__main__":
    main()
