"""Compute-matched paired contrasts on a mosaic.highacc.sim run (CPU, reads perprompt.npz + summary.json).

For each verifier, k and threshold t: method family A and baseline family B are each chosen on dev (argmax dev coverage s.t.
dev accuracy >= t), B restricted to configs whose NFE per grid is <= A's chosen NFE (compute-matched: B never gets less
compute). Reported on test: Δcov, Δacc with paired bootstrap CIs (B = 1000).

python -m mosaic.highacc.contrast --exp sim_nokl
-> results/highacc/<exp>/contrasts.json, contrasts.md
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np

from ..compose.grid_eval import boot_ci
from ..paths import RESULTS

PAIRS = [  # (method family prefix, baseline family prefix, label)
    ("H1 sel[{L}|a=0.5]", "H2 filt[{L}]", "H1 selection on a=0.5 tiles vs filtered best-of-N LoRA (<= NFE)"),
    ("H1 sel[{L}|a=0.5]", "H2 filt[{L}|a=0.5]", "H1 preview selection vs filtered best-of-N a=0.5 (<= NFE)"),
    ("H1 sel[{L}]", "H2 filt[{L}]", "H1 preview selection on L vs filtered best-of-N LoRA (<= NFE)"),
    ("H1 sel[{L}]", "L", "H1 preview selection on L vs plain L"),
    ("H1 sel[{L}|a=0.5]", "{X,L}", "H1 selection on a=0.5 vs best {X,L} composition"),
    ("H2 filt[{L}|a=0.5]", "{X,L}", "H2 filter on a=0.5 vs best {X,L} composition"),
]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", required=True)
    ap.add_argument("--B", type=int, default=1000)
    a = ap.parse_args(argv)
    d = os.path.join(RESULTS, "highacc", a.exp)
    S = json.load(open(os.path.join(d, "summary.json")))
    Z = np.load(os.path.join(d, "perprompt.npz"))
    dev, test = Z["dev"], Z["test"]
    L = S["L"]
    fam_of = {}
    for v in ("geneval", "softtifa"):
        for key in Z.files:
            if key.startswith(v + "|"):
                pass
    # family membership from config names (same rules as sim.menu)
    names = sorted({k.split("|", 2)[2] for k in Z.files if k.count("|") >= 2 and k.split("|")[0] in ("geneval", "softtifa")})

    def family(nm):
        if " + " in nm:
            if nm.startswith("plain:") and nm.count("plain:") == 2:
                return "{X,L}"
            return "mix"
        meth, rest = nm.split(":", 1)
        mem = rest.split(",")[0]
        if meth == "plain":
            return "L" if mem == L else "knob"
        if meth == "sel" and ("feat=dinoF" in nm or "feat=owlF" in nm):
            return f"H1 final-sel[{mem}]"
        if meth == "sel" and "feat=geF" in nm:
            return f"CEILING[{mem}]"
        return {"sel": "H1 sel", "filt": "H2 filt", "selfilt": "H1+H2 selfilt"}[meth] + f"[{mem}]"

    for nm in names:
        fam_of[nm] = family(nm)

    def nfe(nm, k):
        for f in S["menu"].values():
            pass
        return None

    # NFE per config from dev_means is not stored; recompute from the config name
    from .sim import STEPS

    def cfg_nfe(nm, k):
        tot = 0
        parts = nm.split(" [")[0].split(" + ")
        share = nm.split(" [")[1].rstrip("]") if " [" in nm else None
        if share:
            a_ = int(share.split("/")[0])
            buds = [k * a_ // 4, k - k * a_ // 4]
        else:
            buds = [k]
        for pt, b in zip(parts, buds):
            meth, rest = pt.split(":", 1)
            opts = dict(x.split("=", 1) for x in rest.split(",")[1:] if "=" in x)
            m = int(opts.get("m", 1))
            if meth == "plain":
                tot += 2 * STEPS * b
            elif meth == "sel":
                f = opts["feat"]
                p = int(f.split("@")[1]) if "@" in f else None
                tot += 2 * STEPS * m * b if p is None else 2 * (p * m * b + (STEPS - p) * b)
            elif meth == "filt":
                tot += 2 * STEPS * m * b
            else:
                p = int(opts["feat"].split("@")[1])
                tot += 2 * (p * m * b + (STEPS - p) * int(opts["f"]) * b)
        return tot

    out, md = {}, [f"# Compute-matched contrasts ({a.exp}; choices on dev, test reported, B = {a.B})\n"]
    for v in ("geneval", "softtifa"):
        for k in (4, 8, 16):
            for t in (0.90, 0.92, 0.94):
                def pick(prefix, cap=None):
                    best, bv = None, -1e9
                    for nm in names:
                        key = f"{v}|{k}|{nm}"
                        if key not in Z.files or not fam_of[nm].startswith(prefix):
                            continue
                        if cap is not None and cfg_nfe(nm, k) > cap:
                            continue
                        X = Z[key]
                        if X[dev, 1].mean() >= t and X[dev, 0].mean() > bv:
                            best, bv = nm, X[dev, 0].mean()
                    return best
                for pa, pb, label in PAIRS:
                    A = pick(pa.replace("{L}", L))
                    if A is None:
                        continue
                    Bn = pick(pb.replace("{L}", L), cap=cfg_nfe(A, k))
                    if Bn is None:
                        continue
                    XA, XB = Z[f"{v}|{k}|{A}"], Z[f"{v}|{k}|{Bn}"]
                    r = dict(A=A, B=Bn, nfe_A=cfg_nfe(A, k) / k, nfe_B=cfg_nfe(Bn, k) / k,
                             cov_A=float(XA[test, 0].mean()), cov_B=float(XB[test, 0].mean()),
                             acc_A=float(XA[test, 1].mean()), acc_B=float(XB[test, 1].mean()),
                             d_cov=boot_ci(XA[test, 0] - XB[test, 0], a.B), d_acc=boot_ci(XA[test, 1] - XB[test, 1], a.B))
                    out.setdefault(v, {}).setdefault(str(k), {}).setdefault(f"{t:.2f}", {})[label] = r
                    md.append(f"- {v} k={k} t={t:.2f} | {label}: {r['cov_A']:.2f}/{r['acc_A']:.3f} (NFE/tile {r['nfe_A']:.0f}) vs "
                              f"{r['cov_B']:.2f}/{r['acc_B']:.3f} ({r['nfe_B']:.0f}); Δcov {r['d_cov']['mean']:+.2f} "
                              f"[{r['d_cov']['lo']:+.2f}, {r['d_cov']['hi']:+.2f}], Δacc {100 * r['d_acc']['mean']:+.1f} pts")
    json.dump(dict(exp=a.exp, code_sha=S["code_sha"], contrasts=out), open(os.path.join(d, "contrasts.json"), "w"), indent=1)
    open(os.path.join(d, "contrasts.md"), "w").write("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
