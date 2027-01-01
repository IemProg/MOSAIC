"""Colour-free re-score of MOSAIC (review 2026-11-01: is the gain carried by prompt rewrites filling open colours that the layout x colour
mode key counts?). CPU, mosaic env. Workstream A.

python scripts/analysis_colourfree.py --L geneval_nokl [--ks 4,8,16] [--B 300] [--H 2]   -> results/e2/geneval200__<L>/colourfree.{json,md}

All CHOICES are made exactly as in the paper (analysis_final.py, MOSAIC = 1x menu incl. prompt rewrites, shared rule on the selection half,
main definition: GenEval detector + layout x colour). Nothing is fitted under the alternative definitions. The chosen grids are then SCORED on the
evaluation half under colour-free definitions of distinct (and the held-out judge):
  main            detector correct, v1 key (layout x open colour)                     [sanity: reproduces final.json]
  layout          detector correct, v1 key with the colour parts removed (layout cell / relative position + size bin only)
  dinov2          detector correct, DINOv2 clusters of the pooled correct images, tau 0.34 (calibrated, configs/modes_calibrated.json)
  dreamsim        detector correct, DreamSim clusters, tau 0.37 (M's calibration)     [only if every setting has DreamSim embeddings]
  st_layout       Soft-TIFA correct, layout-only key
  st_dinov2       Soft-TIFA correct, DINOv2 clusters tau 0.34
Families: MOSAIC (1x), prompt rewrites alone, best single 1x setting, strongest reference (1x; chosen under the main definition as in the paper),
naive mixing, tuned. Views: u (no constraint), a (grid accuracy >= tuned - 2 pts, on the selection half under the main definition).
95% CIs: paired prompt bootstrap, B x H halvings, every choice re-made. Also: share of prompt-rewrite modes (v1 keys absent from the tuned model)
that differ from some tuned-model mode only by colour (same layout part).
"""
import argparse
import json
import os
import sys

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--L", default="geneval_nokl")
ap.add_argument("--pair", default="", help="preference pair (e.g. sd35-pick-kl): main = Soft-TIFA + VLM attributes; colour-free = attributes without 'colour'")
ap.add_argument("--pv", default="", help="prompt-rewrite member for --pair (e.g. pv2-pickscore_kl)")
ap.add_argument("--dino_tau", type=float, default=0.34)
ap.add_argument("--fit_modes", default="auto", help="definition the shares are FITTED on (M7: dino_only = DINOv2 clusters at --dino_tau)")
ap.add_argument("--extra", default="", help="extra 1x menu members (M5/M6, e.g. 'pv1-geneval_nokl|a=0.75;pv3-geneval_nokl'); --pv stays the rewrite baseline")
ap.add_argument("--tag", default="")
ap.add_argument("--baselines", default="", help="extra single-member baselines (';'-separated, e.g. pv3, pv1+alpha members), scored like 'prompt variants alone'")
ap.add_argument("--ks", default="4,8,16")
ap.add_argument("--B", type=int, default=300)
ap.add_argument("--H", type=int, default=2)
a_ = ap.parse_args()
HERE = os.path.dirname(os.path.abspath(__file__))
src = open(os.path.join(HERE, "analysis_final.py")).read().split("CONTRASTS = [")[0]
argv0 = list(sys.argv)
sys.argv = [os.path.join(HERE, "analysis_final.py"), "--ks", a_.ks, "--no_sel"] + (["--pair", a_.pair, "--pv", a_.pv] if a_.pair else ["--L", a_.L]) + ["--fit_modes", a_.fit_modes, "--fit_tau", str(a_.dino_tau)] + (["--extra", a_.extra] if a_.extra else [])
g = {"__file__": os.path.join(HERE, "analysis_final.py"), "__name__": "final_lib"}
exec(compile(src, "analysis_final.py(defs)", "exec"), g)
sys.argv = argv0
P, L, Bm, ids, meta, n, acc1, run, prov, md, pk = (g[x] for x in ("P", "L", "Bm", "ids", "meta", "n", "acc1", "run", "prov", "md", "pk"))
MENU1, MENU19, PV, sc = g["MENU1"], g["MENU19"], g["PV"], g["sc"]
assert PV, "no prompt-rewrite member for this L"
from mosaic.analyze import load_scores as _ls  # noqa: E402
from mosaic.embed import load_emb  # noqa: E402
from mosaic.metrics.verifier_analysis import load_v  # noqa: E402
from mosaic.paths import RESULTS  # noqa: E402
from mosaic.tags import member_tag  # noqa: E402

ALL = list(dict.fromkeys(MENU1 + [L, Bm]))
FAMILY, BENCH = g["FAMILY"], g["BENCH"]
VLM = bool(a_.pair) and g["MODES"] == "vlm_attr"   # preference pairs: VLM-attribute modes; GenEval pairs (sd35m or FLUX): detector modes
if not VLM:
    det = {m: _ls(FAMILY, m, BENCH, "geneval") for m in ALL}   # detector rows (boxes + colours) for the keys
    try:
        st = {m: load_v(FAMILY, m, BENCH, "softtifa_qwen3vl") for m in ALL}
    except Exception:
        st = {m: None for m in ALL}


def v1key(pid, m, j, correct):
    if not correct:
        return None
    return md.geneval_mode_key(meta[pid], dict(det[m][(pid, j)], correct=True))


def layout(key):
    return None if key is None else key.split("/")[0]


def ds_load(m):
    p_ = os.path.join(RESULTS, "metrics", "emb", FAMILY, member_tag(m), BENCH, "emb_dreamsim.npz")
    if not os.path.exists(p_):
        return None
    z = np.load(p_)
    return {(str(i), int(j)): e.astype(np.float32) for i, j, e in zip(z["ids"], z["js"], z["emb"])}


if VLM:   # preference prompts: correctness = Soft-TIFA (the pair's judge), modes = VLM attributes
    va, ATTR = g["g"]["va"], g["g"]["ATTR"]
    NOCOL = tuple(x for x in va.ATTRS_MAIN if x != "colour")
    corp = lambda pid, m, j: bool(sc[m][(pid, j)]["correct"])  # noqa: E731
    DINO = {m: load_emb(FAMILY, m, BENCH, "dinov2") for m in ALL}
    DEFS = {"main": (corp, lambda pid, m, j, c: va.mode_key(ATTR[m][(pid, j)], va.ATTRS_MAIN) if c else None, None, None),
            "no_colour": (corp, lambda pid, m, j, c: va.mode_key(ATTR[m][(pid, j)], NOCOL) if c else None, None, None)}
    if all(DINO[m] is not None for m in ALL):
        DEFS["dinov2"] = (corp, lambda pid, m, j, c: "c" if c else None, DINO, a_.dino_tau)
DINO = {m: load_emb(FAMILY, m, BENCH, "dinov2") for m in ALL}
DS = {m: ds_load(m) for m in ALL} if not VLM else {}
if not VLM:
    cor_det = lambda pid, m, j: bool(det[m][(pid, j)]["correct"])  # noqa: E731
    _st_ok = all(st[m] and all((pid, j) in st[m] for pid in ids for j in range(n)) for m in ALL)
    cor_st = (lambda pid, m, j: bool(st[m][(pid, j)]["correct"])) if _st_ok else None  # noqa: E731   (complete Soft-TIFA scores only)
    DEFS = {"main": (cor_det, lambda pid, m, j, c: v1key(pid, m, j, c), None, None),
            "layout": (cor_det, lambda pid, m, j, c: layout(v1key(pid, m, j, c)), None, None)}
    if all(DINO[m] is not None for m in ALL):
        DEFS["dinov2"] = (cor_det, lambda pid, m, j, c: "c" if c else None, DINO, a_.dino_tau)
    if all(DS[m] is not None and all((pid, j) in DS[m] for pid in ids for j in range(n)) for m in ALL):
        DEFS["dreamsim"] = (cor_det, lambda pid, m, j, c: "c" if c else None, DS, 0.37)
    if cor_st is not None:
        DEFS["st_layout"] = (cor_st, lambda pid, m, j, c: layout(v1key(pid, m, j, True)) if c else None, None, None)
        if "dinov2" in DEFS:
            DEFS["st_dinov2"] = (cor_st, lambda pid, m, j, c: "c" if c else None, DINO, 0.34)
print(f"[colourfree] {L}: P={P}, menu {len(MENU1)} (pv {PV}); definitions {list(DEFS)}", flush=True)


class Alt:
    def __init__(self, corf, keyf, emb, tau):
        self.cnt = {m: [] for m in ALL}
        self.acc = {m: np.zeros(P) for m in ALL}
        for pi, pid in enumerate(ids):
            cors = {m: [corf(pid, m, j) for j in range(n)] for m in ALL}
            keys = {m: [keyf(pid, m, j, cors[m][j]) for j in range(n)] for m in ALL}
            E = {m: np.stack([emb[m][(pid, j)] for j in range(n)]) for m in ALL} if emb is not None else None
            lab = md.mode_labels(keys, E, tau)
            Mx = int(max(l.max(initial=-1) for l in lab.values()) + 1)
            for m in ALL:
                l = lab[m]
                self.cnt[m].append(np.bincount(l[l >= 0], minlength=Mx)[:Mx] if Mx else np.zeros(0, int))
                self.acc[m][pi] = np.mean(cors[m])
        self.MM = max(max((len(c) for c in self.cnt[m]), default=1) for m in ALL) or 1
        self.T = {}

    def F(self, m, k):
        if (m, k) not in self.T:
            arr = np.ones((k + 1, P, self.MM))
            for p, c in enumerate(self.cnt[m]):
                if len(c):
                    for b in range(k + 1):
                        arr[b, p, :len(c)] = pk.fail_all(n, c, b)
            self.T[(m, k)] = arr
        return self.T[(m, k)]

    def cov(self, mm, b, k):
        if tuple(mm) == ("uniform",):
            r_ = np.random.default_rng(7)
            M = len(MENU19)
            draws = [tuple(np.bincount(r_.integers(0, M, k), minlength=M)) for _ in range(400)]
            comps, cnt = np.unique(np.array(draws), axis=0, return_counts=True)
            return sum(w * self.cov(MENU19, tuple(int(x) for x in bb), k) for w, bb in zip(cnt / cnt.sum(), comps))
        prod = np.ones((P, self.MM))
        for m, bi in zip(mm, b):
            if bi:
                prod = prod * self.F(m, k)[bi]
        return (1 - prod).sum(1)

    def accpp(self, mm, b, k):
        if tuple(mm) == ("uniform",):
            return np.mean([self.acc[m] for m in MENU19], axis=0)
        return sum(bi * self.acc[m] for m, bi in zip(mm, b)) / k


ALT = {nm: Alt(*spec) for nm, spec in DEFS.items()}
FAMS = ["MOSAIC (1x NFE)", "prompt variants alone", "best single setting (1x)", "strongest reference (1x)", "naive mixing", "tuned"]
CON = [("MOSAIC (1x NFE)", "prompt variants alone"), ("MOSAIC (1x NFE)", "best single setting (1x)"), ("MOSAIC (1x NFE)", "strongest reference (1x)"),
       ("MOSAIC (1x NFE)", "tuned")]


BASES = [m for m in a_.baselines.split(";") if m]
for _m in BASES:
    assert _m in ALL, f"baseline {_m} not loaded (add it with --extra)"
FAMS += [f"{m} alone" for m in BASES]
CON += [("MOSAIC (1x NFE)", f"{m} alone") for m in BASES]


def score(k, sel, ev):
    ch = run(k, sel, ev)   # choices under the main definition (paper rule); tuple[4] = (members, shares)
    tA = acc1[L][sel].mean() - 0.02
    for m in BASES:   # fixed single-member baselines; feasibility under the main definition on the selection half
        for v, t in (("u", 0.0), ("a", tA)):
            ch[(v, f"{m} alone")] = (None, None, None, bool(acc1[m][sel].mean() >= t - 1e-12), ((m,), (k,)))
    out = {}
    for v in ("u", "a"):
        for nm in FAMS:
            x = ch.get((v, nm))
            if x is None:
                continue
            mm, b = x[4]
            for dn, A in ALT.items():
                out[(dn, v, nm)] = (float(A.cov(mm, b, k)[ev].mean()), float(A.accpp(mm, b, k)[ev].mean()), bool(x[3]))
    return out


res = dict(L=L, P=P, menu=MENU1, pv=PV, definitions=list(DEFS), per_k={})
lines = [f"# Colour-free re-score: L = {L} (P = {P}; MOSAIC = 1x menu incl. prompt rewrites {PV}; choices under the MAIN definition, scored under each row)", "",
         f"95% CIs: paired prompt bootstrap B = {a_.B} x {a_.H} halvings, all choices re-made. Cells: distinct correct at k / grid accuracy. "
         "* = fixed setting missing the target on the selection half in most halvings (its contrast is not at the same accuracy).", ""]
for k in [int(x) for x in a_.ks.split(",")]:
    r0 = np.random.default_rng(1)
    runs = []
    for _ in range(50):
        perm = r0.permutation(P)
        runs.append(score(k, perm[: P // 2], perm[P // 2:]))
    rng = np.random.default_rng(0)
    boot = {(dn, v, x, y): [] for dn in ALT for v in ("u", "a") for x, y in CON}
    for _ in range(a_.B):
        idx = rng.integers(0, P, P)
        rr = []
        for _ in range(a_.H):
            perm = idx[rng.permutation(P)]
            rr.append(score(k, perm[: P // 2], perm[P // 2:]))
        for key in boot:
            dn, v, x, y = key
            d_ = [r[(dn, v, x)][0] - r[(dn, v, y)][0] for r in rr if (dn, v, x) in r and (dn, v, y) in r]
            if d_:
                boot[key].append(np.mean(d_))
    rec = {}
    lines += [f"## k = {k}", "", "| definition | view | " + " | ".join(FAMS) + " | " + " | ".join(f"{x.split(' (')[0]} - {y}" for x, y in CON) + " |",
              "|---" * (2 + len(FAMS) + len(CON)) + "|"]
    for dn in ALT:
        for v in ("u", "a"):
            cells, pts = [], {}
            for nm in FAMS:
                vals = [r[(dn, v, nm)] for r in runs if (dn, v, nm) in r]
                if not vals:
                    cells.append("--"); continue
                c, a = float(np.mean([z[0] for z in vals])), float(np.mean([z[1] for z in vals]))
                fz = float(np.mean([z[2] for z in vals]))
                pts[nm] = dict(cov=c, acc=a, feasible=fz)
                cells.append(f"{c:.2f} / {100 * a:.1f}%" + ("*" if fz < 0.5 else ""))
            cons = {}
            for x, y in CON:
                d_ = [r[(dn, v, x)][0] - r[(dn, v, y)][0] for r in runs if (dn, v, x) in r and (dn, v, y) in r]
                b_ = boot[(dn, v, x, y)]
                if d_ and b_:
                    cons[f"{x} - {y}"] = dict(cov=float(np.mean(d_)), ci=[float(np.quantile(b_, 0.025)), float(np.quantile(b_, 0.975))], se=float(np.std(b_, ddof=1)))
            rec[f"{dn}|{v}"] = dict(points=pts, contrasts=cons)
            lines.append(f"| {dn} | {v} | " + " | ".join(cells) + " | " + " | ".join(
                (lambda z: f"{z['cov']:+.2f} [{z['ci'][0]:+.2f}, {z['ci'][1]:+.2f}]" if z else "--")(cons.get(f"{x} - {y}")) for x, y in CON) + " |")
    lines.append("")
    res["per_k"][str(k)] = rec
    print(f"[colourfree] k={k} done", flush=True)
# share of prompt-rewrite modes (v1 keys new w.r.t. the tuned model) that differ from a tuned-model mode only by colour
new_tot = new_col = pv_tot = 0
if VLM:
    _kf, _cf = DEFS["main"][1], DEFS["main"][0]
    v1key = lambda pid, m, j, c: _kf(pid, m, j, c)  # noqa: E731
    cor_det = _cf
    layout = lambda key: None if key is None else "|".join(x for x in key.split("|") if not x.startswith("colour="))  # noqa: E731
for pid in ids:
    kt = {v1key(pid, L, j, cor_det(pid, L, j)) for j in range(n)} - {None}
    kp = {v1key(pid, PV, j, cor_det(pid, PV, j)) for j in range(n)} - {None}
    lt = {layout(x) for x in kt}
    new = kp - kt
    pv_tot += len(kp); new_tot += len(new); new_col += sum(layout(x) in lt for x in new)
res["pv_modes"] = dict(pv_distinct=pv_tot, new_vs_tuned=new_tot, new_colour_only=new_col,
                       frac_new=new_tot / max(pv_tot, 1), frac_new_colour_only=new_col / max(new_tot, 1))
lines += [f"Prompt-rewrite modes (v1 keys, 16 seeds per prompt, pooled): {pv_tot} distinct; {new_tot} ({100 * new_tot / max(pv_tot, 1):.0f}%) not drawn by the tuned "
          f"model; of these, {new_col} ({100 * new_col / max(new_tot, 1):.0f}%) differ from a tuned-model mode only by colour (same layout part).", ""]
prov.stamp(res, __file__)
od = os.path.join(RESULTS, "e2b", a_.pair) if a_.pair else os.path.join(RESULTS, "e2", f"geneval200__{L}")
res["fit_modes"] = a_.fit_modes
json.dump(res, open(os.path.join(od, f"colourfree{a_.tag}.json"), "w"), indent=1, default=float)
open(os.path.join(od, f"colourfree{a_.tag}.md"), "w").write("\n".join(lines) + "\n")
print("\n".join(lines[-12:]))
