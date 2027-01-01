"""Reviewer checks B1, B2, B3, C3 (2026-11-13): per-halving choices and per-prompt held-out gains under the exact final.json protocol.
CPU only, mosaic env:  PYTHONNOUSERSITE=1 python code/scripts/review_checks/halvings.py
-> results/review_checks/halvings.json
Protocol: analysis_final.py head + run() exec'd unchanged (protocol.py); the same 50 halvings (rng 1) on all prompts or on the restricted
set (base >= 8 correct of 64 seeds, --restrict_base_k 8 as final_r8.json), k = 8, views u (no target) / a (tuned - 2 pts on the selection half).
B1: every base/tuned split x = 0..8 (mean over prompts) next to the 'naive mixing' choice. B2/B3: choice frequencies over the 50 halvings.
C3: per-prompt held-out gain = mean over the halvings in which the prompt is in the evaluation half of cov_p(MOSAIC 1x) - cov_p(ref).
"""
import hashlib
import json
import os
import sys
from collections import Counter

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import protocol  # noqa: E402

K = 8
OUT = os.path.join(protocol.RES, "review_checks", "halvings.json")
FAMS = ["MOSAIC (1x NFE)", "MOSAIC (final)", "best single setting (1x)", "prompt variants alone", "naive mixing", "strongest reference (1x)", "tuned"]


def lab(G, mm, b):
    L, PV = G["L"], G["PV"]
    if mm == ("uniform",):
        return "uniform x8"
    return ", ".join(f"{('pv' if m == PV else m.replace(L, 'L'))} x{bi}" for m, bi in sorted(zip(mm, b), key=lambda z: -z[1]) if bi)


def per_prompt_cov(G, mm, b):
    if mm == ("uniform",):
        return None
    return G["cov_pp"](list(mm), tuple(b), K)


def analyse(pair, restrict):
    G = protocol.load(pair, ks=str(K), extra_args=(["--restrict_base_k", "8"] if restrict else []))
    P, L, Bm, SUB, NS, ids, meta = G["P"], G["L"], G["Bm"], G["SUB"], G["NS"], G["ids"], G["meta"]
    out = dict(pair=pair, restricted=restrict, prompts=int(NS), L=L, base=Bm, pv=G["PV"])
    # B1: base/tuned splits on the evaluated prompt set
    out["splits"] = [dict(n_tuned=x, cov=float(G["cov_pp"]([L, Bm], (x, K - x), K)[SUB].mean()),
                          acc=float(G["acc_pp"]([L, Bm], (x, K - x), K)[SUB].mean())) for x in range(K + 1)]
    out["member_acc"] = {m: float(G["acc1"][m][SUB].mean()) for m in G["MENU1"]}
    out["member_cov"] = {m: float(G["cov_pp"]([m], (K,), K)[SUB].mean()) for m in G["MENU1"]}
    r0 = np.random.default_rng(1)
    choices = {(v, f): Counter() for v in ("u", "a") for f in FAMS}
    feas = {(v, f): [] for v in ("u", "a") for f in FAMS}
    held = {(v, f): [] for v in ("u", "a") for f in FAMS}
    targ = []
    pp_sum = {(v, f): np.zeros(P) for v in ("u", "a") for f in FAMS}
    pp_cnt = np.zeros(P)
    for h in range(50):
        perm = SUB[r0.permutation(NS)]
        sel, ev = perm[: NS // 2], perm[NS // 2:]
        res = G["run"](K, sel, ev)
        targ.append(float(G["acc1"][L][sel].mean() - 0.02))
        pp_cnt[ev] += 1
        for v in ("u", "a"):
            for f in FAMS:
                if (v, f) not in res:
                    continue
                x = res[(v, f)]
                mm, b = x[4]
                name = (x[6] + ": " if len(x) > 6 else "") + lab(G, mm, b)
                choices[(v, f)][name] += 1
                feas[(v, f)].append(bool(x[3]))
                held[(v, f)].append((x[0], x[1]))
                c = per_prompt_cov(G, mm, b)
                if c is not None:
                    pp_sum[(v, f)][ev] += c[ev]
    out["target_sel_mean"] = float(np.mean(targ))
    out["choices"] = {f"{v}|{f}": dict(choices[(v, f)].most_common()) for v in ("u", "a") for f in FAMS if choices[(v, f)]}
    out["feasible_share"] = {f"{v}|{f}": float(np.mean(feas[(v, f)])) for v in ("u", "a") for f in FAMS if feas[(v, f)]}
    out["heldout_mean"] = {f"{v}|{f}": [float(np.mean([z[0] for z in held[(v, f)]])), float(np.mean([z[1] for z in held[(v, f)]]))]
                           for v in ("u", "a") for f in FAMS if held[(v, f)]}
    # C3 per-prompt gains
    m = pp_cnt > 0
    cats = np.array([meta[ids[i]].get("tag", "all") for i in range(P)])
    pg = {}
    for v in ("u", "a"):
        mos = pp_sum[(v, "MOSAIC (1x NFE)")][m] / pp_cnt[m]
        for ref in ("prompt variants alone", "tuned", "best single setting (1x)", "strongest reference (1x)"):
            if not choices[(v, ref)]:
                continue
            g = mos - pp_sum[(v, ref)][m] / pp_cnt[m]

            def summ(x):
                return dict(n=int(len(x)), mean=float(np.mean(x)), median=float(np.median(x)), q25=float(np.quantile(x, 0.25)),
                            q75=float(np.quantile(x, 0.75)), share_pos=float(np.mean(x > 1e-9)), share_zero=float(np.mean(np.abs(x) <= 1e-9)),
                            share_neg=float(np.mean(x < -1e-9)))
            d = dict(all=summ(g))
            for c in sorted(set(cats[m])):
                d[c] = summ(g[cats[m] == c])
            pg[f"{v}|MOSAIC (1x NFE) - {ref}"] = d
    out["per_prompt_gain"] = pg
    out["per_prompt_eval_count"] = dict(min=int(pp_cnt[m].min()), max=int(pp_cnt[m].max()))
    print(f"[halvings] {pair} restricted={restrict} done", flush=True)
    return out


if __name__ == "__main__":
    jobs = [(p, False) for p in ("sd35-geneval-nokl", "sd35-geneval-kl", "flux-geneval", "flux-pick", "sd35-pick-kl", "sdxl-dpo")] + \
           [(p, True) for p in ("sd35-geneval-nokl", "sd35-geneval-kl")]
    if len(sys.argv) > 1:
        jobs = [j for j in jobs if j[0] in sys.argv[1:]]
    res = [analyse(p, r) for p, r in jobs]
    here = os.path.abspath(__file__)
    sha = {os.path.relpath(f, protocol.ROOT): hashlib.sha256(open(f, "rb").read()).hexdigest()
           for f in (here, os.path.join(os.path.dirname(here), "protocol.py"), os.path.join(protocol.SCRIPTS, "analysis_final.py"),
                     os.path.join(protocol.SCRIPTS, "analysis_portfolio.py"))}
    json.dump(dict(results=res, code_sha=sha, command="PYTHONNOUSERSITE=1 python code/scripts/review_checks/halvings.py"),
              open(OUT, "w"), indent=1)
    print("wrote", OUT)
