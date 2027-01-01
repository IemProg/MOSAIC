"""MOSAIC robustness re-score (REVIEW_v2 §4 #2; CPU). Workstream A.

python scripts/analysis_robustness.py --L geneval_nokl                                 (GenEval: main = detector + modes v1)
python scripts/analysis_robustness.py --pair sd35-pick-kl                              (preference: main = Soft-TIFA + VLM attributes)
  [--menu corridor]  restrict the method menu to the corridor points (for definitions whose features exist only for them)

All choices (MOSAIC share vector, best single setting, naive-mixing split) are made on a selection half under the MAIN definition
(shared rule, views u and a), exactly as in analysis_portfolio.py; the chosen grids are then EVALUATED on the other half under each
alternative definition of "correct" and "distinct". 50 halvings (rng 1) for points; 95% CIs = paired prompt bootstrap (B x H halvings,
every choice re-made). Alternatives (when the data exist for every menu setting):
  dino_t8 / dino_t16 : correct by the main judge, distinct = DINOv2 clusters at tau 0.34 / 0.22 (M's calibration, ~8 / ~16 clusters)
  dreamsim           : DreamSim clusters at tau 0.37 (M's calibration; results/metrics/emb)
  vlm                : VLM attribute values (results/metrics/modes_robustness/vlm; GenEval prompts)
  judge:<name>       : correctness by a held-out judge (Soft-TIFA / VQAScore), distinct = main mode keys
Writes results/<e2|e2b>/<pair>/robustness[_corridor].{json,md}.
"""
import argparse
import json
import os
import sys

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--L", default=None)
ap.add_argument("--pair", default=None)
ap.add_argument("--ks", default="4,8,16")
ap.add_argument("--B", type=int, default=300)
ap.add_argument("--H", type=int, default=2)
ap.add_argument("--menu", default="full", choices=["full", "corridor"])
ap.add_argument("--pv", default="", help="prompt-variants member: adds a fixed 'prompt variants alone' row (not in the MOSAIC menu)")
ap.add_argument("--extra", default="", help="further 1x menu members (';'-separated; e.g. pv1+alpha, pv3), in the MOSAIC menu")
ap.add_argument("--tag", default="", help="output suffix")
ap.add_argument("--pv_in_menu", action="store_true", help="prompt variants as a MOSAIC menu setting (final 1x menu); best single then includes pv")
ap.add_argument("--dino_taus", default="0.34,0.22", help="DINOv2 thresholds for ~8 / ~16 clusters (GenEval calibration; preference pools: "
                "0.30,0.17 match the GenEval cluster counts at 16 images on the base pool)")
a_ = ap.parse_args()
HERE = os.path.dirname(os.path.abspath(__file__))
src = open(os.path.join(HERE, "analysis_portfolio.py")).read()
head = src.split("res = dict(family=FAMILY, bench=args.bench")[0]
argv0 = list(sys.argv)
sys.argv = [sys.argv[0], "--ks", a_.ks, "--skip_ablation"] + (["--pair", a_.pair] if a_.pair else ["--L", a_.L]) + (["--extra", ";".join(x for x in [a_.pv] + a_.extra.split(";") if x)] if (a_.pv or a_.extra) else [])
g = {"__file__": os.path.join(HERE, "analysis_portfolio.py"), "__name__": "portfolio_lib"}
exec(compile(head, "analysis_portfolio.py(head)", "exec"), g)
sys.argv = argv0
P, L, Bm, n, ids, meta, sc, acc1 = (g[x] for x in ("P", "L", "Bm", "n", "ids", "meta", "sc", "acc1"))
cov_pp, acc_pp, portfolio_points, rule_choose, prov, md, pk = (g[x] for x in ("cov_pp", "acc_pp", "portfolio_points", "rule_choose", "prov", "md", "pk"))
FAMILY, BENCH, SCORE, MODES = g["FAMILY"], g["args"].bench, g["SCORE"], g["MODES"]
menu = g["CORRIDOR"] if a_.menu == "corridor" else [m for m in g["DEFAULT_MENU"] if m != a_.pv or a_.pv_in_menu]
PV = a_.pv if a_.pv and a_.pv in g["allm"] else None
from mosaic.embed import load_emb  # noqa: E402
from mosaic.io import read_jsonl  # noqa: E402
from mosaic.paths import RESULTS, run_dir  # noqa: E402
from mosaic.tags import member_tag  # noqa: E402
from mosaic import coverage as cvg  # noqa: E402

ALL = list(dict.fromkeys(menu + [L, Bm] + ([PV] if PV else [])))


def by_key(rows):
    return {(r["id"], r["j"]): r for r in rows}


def main_key(pid, m, j, correct_override=None):
    r = sc[m][(pid, j)]
    c = r.get("correct") if correct_override is None else correct_override
    if not c:
        return None
    if MODES == "modes_v1_nobg":
        return md.geneval_mode_key(meta[pid], dict(r, correct=True))
    if MODES == "vlm_attr":
        return g["va"].mode_key(g["ATTR"][m][(pid, j)], g["va"].ATTRS_MAIN)
    return "c"


def counts_for(keyf, emb=None, tau=None, corr=None):
    """per member: list over prompts of mode-count vectors (shared labels per prompt) + per-prompt accuracy."""
    cnt = {m: [] for m in ALL}
    acc = {m: np.zeros(P) for m in ALL}
    for pi, pid in enumerate(ids):
        keys = {m: [keyf(pid, m, j) for j in range(n)] for m in ALL}
        E = {m: np.stack([emb[m][(pid, j)] for j in range(n)]) for m in ALL} if emb is not None else None
        lab = md.mode_labels(keys, E, tau)
        Mx = int(max(l.max(initial=-1) for l in lab.values()) + 1)
        for m in ALL:
            l = lab[m]
            cnt[m].append(np.bincount(l[l >= 0], minlength=Mx)[:Mx] if Mx else np.zeros(0, int))
            acc[m][pi] = np.mean([keys[m][j] is not None or (corr is not None and corr[m][(pid, j)]) for j in range(n)]) if corr is None else \
                np.mean([bool(corr[m][(pid, j)]) for j in range(n)])
    return cnt, acc


def make_cov(cnt):
    MM = max(max((len(c) for c in cnt[m]), default=1) for m in ALL) or 1
    T = {}

    def F(m, k):
        if (m, k) not in T:
            arr = np.ones((k + 1, P, MM))
            for p, c in enumerate(cnt[m]):
                if len(c):
                    for b in range(k + 1):
                        arr[b, p, :len(c)] = pk.fail_all(n, c, b)
            T[(m, k)] = arr
        return T[(m, k)]

    def cov(members, b, k):
        prod = np.ones((P, MM))
        for m, bi in zip(members, b):
            if bi:
                prod = prod * F(m, k)[bi]
        return (1 - prod).sum(1)
    return cov


# ---------------------------------------------------------------- alternative definitions
ALTS = {}
dino = {m: load_emb(FAMILY, m, BENCH, "dinov2") for m in ALL}
if all(dino[m] is not None for m in ALL):
    corr_main = {m: {k_: bool(r.get("correct")) for k_, r in sc[m].items()} for m in ALL}
    keyc = lambda pid, m, j: "c" if sc[m][(pid, j)].get("correct") else None  # noqa: E731
    t8, t16 = (float(x) for x in a_.dino_taus.split(","))
    for nm, tau in ((f"DINOv2 clusters (~8, tau {t8})", t8), (f"DINOv2 clusters (~16, tau {t16})", t16)):
        ALTS[nm] = counts_for(keyc, dino, tau)
emb_root = os.path.join(RESULTS, "metrics", "emb", FAMILY)
ds = {m: (dict(zip(*(lambda z: (list(zip(z["ids"].tolist(), z["js"].tolist())), z["emb"].astype(np.float32)))(np.load(p_)))) if os.path.exists(p_) else None)
      for m in ALL for p_ in [os.path.join(emb_root, member_tag(m), BENCH, "emb_dreamsim.npz")]}
if all(ds[m] is not None for m in ALL):
    ds = {m: {(str(i), int(j)): e for (i, j), e in ds[m].items()} for m in ALL}
    ALTS["DreamSim clusters (~8)"] = counts_for(lambda pid, m, j: "c" if sc[m][(pid, j)].get("correct") else None, ds, 0.37)
vroot = os.path.join(RESULTS, "metrics", "modes_robustness", "vlm", FAMILY)
va = {m: (by_key(read_jsonl(p_)) if os.path.exists(p_) else None) for m in ALL for p_ in [os.path.join(vroot, member_tag(m), BENCH, "attrs.jsonl")]}
if MODES != "vlm_attr" and all(va[m] is not None for m in ALL):
    ALTS["VLM attributes"] = counts_for(lambda pid, m, j: ("|".join(f"{a}={v}" for a, v in sorted(va[m][(pid, j)]["attrs"].items()))
                                                           if sc[m][(pid, j)].get("correct") else None))
judges = []
if SCORE == "geneval":
    vs = os.path.join(RESULTS, "metrics", "verifier", "scores", FAMILY)
    judges.append(("Soft-TIFA, Qwen3-VL (judge)", {m: os.path.join(vs, member_tag(m), BENCH, "scores_softtifa_qwen3vl.jsonl") for m in ALL}))
else:
    judges.append(("VQAScore, Qwen3-VL (judge)", {m: os.path.join(run_dir(FAMILY, member_tag(m), BENCH), "scores_vqascore.jsonl") for m in ALL}))
for nm, paths in judges:
    if all(os.path.exists(p_) for p_ in paths.values()):
        J = {m: by_key(read_jsonl(paths[m])) for m in ALL}
        if all(all((pid, j) in J[m] for pid in ids for j in range(n)) for m in ALL):
            corr = {m: {(pid, j): bool(J[m][(pid, j)]["correct"]) for pid in ids for j in range(n)} for m in ALL}
            ALTS[nm] = counts_for(lambda pid, m, j: main_key(pid, m, j, corr[m][(pid, j)]), corr=corr)
covs = {nm: make_cov(c) for nm, (c, _) in ALTS.items()}
accs = {nm: a for nm, (_, a) in ALTS.items()}
print(f"[robust] {L}: P={P}, menu {len(menu)} ({a_.menu}), alternatives: {list(ALTS)}", flush=True)


def choose(k, sel):
    """MOSAIC / best single / naive mixing / tuned under the MAIN definition on the selection half, views u and a."""
    pts = portfolio_points(menu, k, sel)
    port = [(cov_pp(menu, b, k), acc_pp(menu, b, k), ("menu", b)) for b in pts]
    singles = [(cov_pp([m], (k,), k), acc1[m], ("single", m)) for m in menu]
    naive = [(cov_pp([L, Bm], (a, k - a), k), acc_pp([L, Bm], (a, k - a), k), ("naive", (a, k - a))) for a in range(k + 1)]
    out = {}
    tA = acc1[L][sel].mean() - 0.02
    for v, t in (("u", 0.0), ("a", tA)):
        for nm, fam in (("MOSAIC", port), ("best single setting", singles), ("naive mixing", naive)):
            j = rule_choose(fam, sel, t)
            out[(v, nm)] = fam[j][2] if j is not None else None
    return out


def evaluate(k, choice, ev, nm):
    cov, acc = covs[nm], accs[nm]
    res = {}
    for key, ch in choice.items():
        if ch is None:
            continue
        kind, x = ch
        if kind == "menu":
            c, a = cov(menu, x, k), sum(b * acc[m] for m, b in zip(menu, x)) / k
        elif kind == "single":
            c, a = cov([x], (k,), k), acc[x]
        else:
            c, a = cov([L, Bm], x, k), (x[0] * acc[L] + x[1] * acc[Bm]) / k
        res[key] = (float(c[ev].mean()), float(a[ev].mean()))
    c, a = cov([L], (k,), k), acc[L]
    res["tuned"] = (float(c[ev].mean()), float(a[ev].mean()))
    if PV:
        c, a = cov([PV], (k,), k), acc[PV]
        res["pv"] = (float(c[ev].mean()), float(a[ev].mean()))
    return res


out = dict(L=L, family=FAMILY, bench=BENCH, main=f"{SCORE} + {MODES}", menu=menu, P=P, alternatives=list(ALTS), per_k={})
lines = [f"# MOSAIC robustness re-score: {BENCH}, L = {L} (P = {P}; menu: {a_.menu}, {len(menu)} settings; main definition {SCORE} + {MODES})", "",
         "Choices made on a selection half under the MAIN definition (shared rule), evaluated on the other half under each alternative. "
         f"95% CIs: paired prompt bootstrap B = {a_.B} x {a_.H} halvings, choices re-made. Cells: distinct correct images / grid accuracy.", ""]
for k in [int(x) for x in a_.ks.split(",")]:
    r0 = np.random.default_rng(1)
    runs = {nm: [] for nm in ALTS}
    for _ in range(50):
        perm = r0.permutation(P)
        sel, ev = perm[: P // 2], perm[P // 2:]
        ch = choose(k, sel)
        for nm in ALTS:
            runs[nm].append(evaluate(k, ch, ev, nm))
    rng = np.random.default_rng(0)
    boot = {nm: {c: [] for c in ("u|best", "u|naive", "a|best", "a|naive", "a|tuned", "u|pv", "a|pv")} for nm in ALTS}
    for b in range(a_.B):
        idx = rng.integers(0, P, P)
        acc_r = {nm: [] for nm in ALTS}
        for _ in range(a_.H):
            perm = idx[rng.permutation(P)]
            sel, ev = perm[: P // 2], perm[P // 2:]
            ch = choose(k, sel)
            for nm in ALTS:
                acc_r[nm].append(evaluate(k, ch, ev, nm))
        for nm in ALTS:
            rr = acc_r[nm]
            for c, (v, other) in (("u|best", ("u", "best single setting")), ("u|naive", ("u", "naive mixing")), ("a|best", ("a", "best single setting")),
                                  ("a|naive", ("a", "naive mixing")), ("a|tuned", ("a", "tuned")), ("u|pv", ("u", "pv")), ("a|pv", ("a", "pv"))):
                fixed = other in ("tuned", "pv")
                ok = [r for r in rr if (v, "MOSAIC") in r and (other in r if fixed else (v, other) in r)]
                if ok:
                    boot[nm][c].append(np.mean([r[(v, "MOSAIC")][0] - (r[other][0] if fixed else r[(v, other)][0]) for r in ok]))
    out["per_k"][str(k)] = {}
    lines += [f"## k = {k}", "", "| definition | view | MOSAIC | best single setting | naive mixing | tuned | MOSAIC − best single [CI] | MOSAIC − naive [CI] | MOSAIC − tuned [CI] |"
              + (" prompt variants alone | MOSAIC − prompt variants [CI] |" if PV else ""), "|---|---|---|---|---|---|---|---|---|" + ("---|---|" if PV else "")]
    for nm in ALTS:
        rr = runs[nm]
        mean = lambda key: tuple(np.mean([r[key][i] for r in rr if key in r]) for i in (0, 1))  # noqa: E731
        rec = {}
        for v in ("u", "a"):
            pm, pb, pn, pt = mean((v, "MOSAIC")), mean((v, "best single setting")), mean((v, "naive mixing")), mean("tuned")
            ci = lambda c: [float(np.quantile(boot[nm][c], q)) for q in (0.025, 0.975)] if boot[nm][c] else [np.nan, np.nan]  # noqa: E731
            se = lambda c: float(np.std(boot[nm][c], ddof=1)) if len(boot[nm][c]) > 1 else None  # noqa: E731   (bootstrap SE, same draws)
            rec[v] = dict(mosaic=pm, best=pb, naive=pn, tuned=pt, d_best=pm[0] - pb[0], d_best_ci=ci(f"{v}|best"), d_naive=pm[0] - pn[0],
                          d_naive_ci=ci(f"{v}|naive"), d_tuned=pm[0] - pt[0], d_tuned_ci=ci("a|tuned") if v == "a" else None,
                          d_best_se=se(f"{v}|best"), d_naive_se=se(f"{v}|naive"), d_tuned_se=se("a|tuned") if v == "a" else None)
            if PV:
                pp_ = mean("pv")
                rec[v].update(pv=pp_, d_pv=pm[0] - pp_[0], d_pv_ci=ci(f"{v}|pv"), d_pv_se=se(f"{v}|pv"))
            f = lambda x: f"{x[0]:.2f} / {100 * x[1]:.1f}%"  # noqa: E731
            dc = lambda d, c: f"{d:+.2f} [{c[0]:+.2f}, {c[1]:+.2f}]" if c else "--"  # noqa: E731
            lines.append(f"| {nm} | {v} | {f(pm)} | {f(pb)} | {f(pn)} | {f(pt)} | {dc(rec[v]['d_best'], rec[v]['d_best_ci'])} | "
                         f"{dc(rec[v]['d_naive'], rec[v]['d_naive_ci'])} | {dc(rec[v]['d_tuned'], rec[v]['d_tuned_ci']) if v == 'a' else '--'} |"
                         + (f" {f(rec[v]['pv'])} | {dc(rec[v]['d_pv'], rec[v]['d_pv_ci'])} |" if PV else ""))
        out["per_k"][str(k)][nm] = rec
    lines.append("")
    print(f"[robust] k={k} done", flush=True)
prov.stamp(out, __file__)
od = os.path.join(RESULTS, "e2b", a_.pair) if a_.pair else os.path.join(RESULTS, "e2", f"{BENCH}__{L}")
suffix = ("" if a_.menu == "full" else "_corridor") + ("_pvmenu" if a_.pv_in_menu else "_pv" if PV else "") + a_.tag
json.dump(out, open(os.path.join(od, f"robustness{suffix}.json"), "w"), indent=1, default=float)
open(os.path.join(od, f"robustness{suffix}.md"), "w").write("\n".join(lines) + "\n")
print("\n".join(lines))
