#!/usr/bin/env python3
"""Tier 2 Task 5: Joint Quality-Constrained Mixing Significance Test (Table S17).

Tests rigorously whether MOSAIC's quality-constrained multi-setting mixes
(e.g., 6T + 2 RW@0.5 on SD3.5-M PickScore, 4T + 4 RW@0.75 on FLUX PickScore,
6T + 2 Base / 6T + 2 RW on SDXL DPO) significantly outperform the best
quality-preserving single setting under the EXACT same Soft-TIFA + preference
constraints from results/rev_dec2026/quality/quality_pareto.json.

Performs TWO complementary paired-bootstrap significance tests:
  A. Full leak-free held-out protocol (50 halvings seed=1, paired prompt bootstrap
     B=500 x H=2 seed=0, re-selecting BOTH jointly-constrained MOSAIC AND
     jointly-constrained best single setting on every selection half).
  B. Fixed-recipe paired prompt bootstrap (all P=100 prompts, B=2000 resamples)
     comparing each modal multi-setting mix directly against the best globally
     feasible single setting and against tuned.

Writes: results/rev_dec2026/tier2/task5_quality_sig.json
"""
import json
import os
import sys
from collections import Counter
import numpy as np

ROOT = os.environ.get("MOSAIC_ROOT") or os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "results")
OUT_DIR = os.path.join(RES, "rev_dec2026", "tier2")
sys.path.insert(0, os.path.join(ROOT, "code"))

from mosaic import modes as md  # noqa: E402
from mosaic import passk as pk  # noqa: E402
from mosaic.analyze import load_scores  # noqa: E402
from mosaic.backbones import vlm_attrs as va  # noqa: E402
from mosaic.backbones.menus import MENUS  # noqa: E402
from mosaic.io import load_prompts, read_jsonl  # noqa: E402
from mosaic.paths import run_dir  # noqa: E402
from mosaic.tags import member_tag  # noqa: E402

N_SEEDS = 16
K = 8
N_HALVINGS = 50
B_BOOT = 500
H_BOOT = 2
ACC_TOL = 0.02
LAMS = np.array([0, 0.25, 0.5, 1, 2, 4, 8, 16, 32, 64, 128, 1e6])
Q_LAMS_FULL = [0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0]
QA_LAMS_FULL = [0.0, 2.0, 8.0, 32.0, 128.0]
Q_LAMS_BOOT = [0.5, 2.0, 8.0]
QA_LAMS_BOOT = [0.0, 8.0, 32.0]
QUAL_KEYS = ("pickscore", "hpsv21", "imagereward")

MODELS = [
    dict(
        pair="sd35-pick-kl",
        pv="pv2-pickscore_kl",
        rw075="pv2-pickscore_kl|a=0.75",
        rw050="pv2-pickscore_kl|a=0.5",
        constraints=[
            ("pickscore", "retain", 0.50),
            ("pickscore", "retain", 0.75),
            ("pickscore", "delta", 0.25),
            ("pickscore", "retain", 0.90),
            ("pickscore", "delta", 0.00),
        ],
        highlight_mixes=[
            ("L x6, pv2-L|a=0.5 x2", {"L": 6, "rw050": 2}),
            ("L x6, pv2-L|a=0.75 x2", {"L": 6, "rw075": 2}),
            ("L x5, pv2-L|a=0.5 x3", {"L": 5, "rw050": 3}),
        ],
    ),
    dict(
        pair="flux-pick",
        pv="pv2-pickscore_shi",
        rw075="pv2-pickscore_shi|a=0.75",
        rw050="pv2-pickscore_shi|a=0.5",
        constraints=[
            ("pickscore", "retain", 0.50),
            ("pickscore", "retain", 0.75),
            ("pickscore", "delta", 0.25),
            ("pickscore", "retain", 0.90),
            ("pickscore", "delta", 0.00),
        ],
        highlight_mixes=[
            ("L x4, pv2-L|a=0.75 x4", {"L": 4, "rw075": 4}),
            ("L x5, pv2-L|a=0.75 x3", {"L": 5, "rw075": 3}),
            ("L x6, pv2-L|a=0.75 x2", {"L": 6, "rw075": 2}),
        ],
    ),
    dict(
        pair="sdxl-dpo",
        pv="pv2-dpo|cfg=5.0",
        rw075="pv2-dpo_wi0.75|cfg=5.0",
        rw050="pv2-dpo_wi0.5|cfg=5.0",
        constraints=[
            ("pickscore", "retain", 0.50),
            ("pickscore", "retain", 0.75),
            ("pickscore", "delta", 0.25),
            ("pickscore", "retain", 0.90),
            ("pickscore", "delta", 0.00),
            ("hpsv21", "retain", 0.75),
            ("hpsv21", "retain", 0.90),
            ("hpsv21", "delta", 0.00),
        ],
        highlight_mixes=[
            ("L x6, base|cfg=5.0 x2", {"L": 6, "Bm": 2}),
            ("L x6, pv x2", {"L": 6, "pv": 2}),
            ("L x5, pv2-dpo_wi0.75|cfg=5.0 x3", {"L": 5, "rw075": 3}),
        ],
    ),
]


def load_pair_data(cfg):
    pair = cfg["pair"]
    spec = MENUS[pair]
    family, bench, L, Bm = spec["family"], spec["bench"], spec["L"], spec["base"]
    menu = list(dict.fromkeys([L, Bm] + spec["corridor"] + spec["knobs"] + [cfg["pv"], cfg["rw075"], cfg["rw050"]]))
    meta = {p["id"]: p for p in load_prompts(bench)}
    sc = {m: load_scores(family, m, bench, "vqa_soft_tifa") for m in menu}
    attr, qual = {}, {}
    for m in menu:
        rd = run_dir(family, member_tag(m), bench)
        attr[m] = {(r["id"], r["j"]): r for r in read_jsonl(os.path.join(rd, "scores_vlmattr.jsonl"))}
        qual[m] = {(r["id"], int(r["j"])): r for r in read_jsonl(os.path.join(rd, "scores_quality.jsonl"))}

    def _ok(pid, m):
        return all((pid, j) in sc[m] for j in range(N_SEEDS)) and all(
            (pid, j) in attr[m] for j in range(N_SEEDS) if sc[m][(pid, j)].get("correct")
        )

    ids = sorted(pid for pid in meta if all(_ok(pid, m) for m in menu))
    P, M = len(ids), len(menu)
    cnts = {m: [] for m in menu}
    acc1 = np.zeros((M, P), dtype=np.float64)
    q1 = {qk: np.zeros((M, P), dtype=np.float64) for qk in QUAL_KEYS}
    for pi, pid in enumerate(ids):
        keys = {}
        for mi, m in enumerate(menu):
            cors = [bool(sc[m][(pid, j)]["correct"]) for j in range(N_SEEDS)]
            acc1[mi, pi] = np.mean(cors)
            keys[m] = [va.mode_key(attr[m][(pid, j)], va.ATTRS_MAIN) if cors[j] else None for j in range(N_SEEDS)]
            for qk in QUAL_KEYS:
                q1[qk][mi, pi] = np.mean([float(qual[m][(pid, j)][qk]) for j in range(N_SEEDS)])
        lab = md.mode_labels(keys, None, None)
        Mx = int(max(l.max(initial=-1) for l in lab.values()) + 1)
        for m in menu:
            l = lab[m]
            cnts[m].append(np.bincount(l[l >= 0], minlength=Mx)[:Mx] if Mx else np.zeros(0, int))

    MM = max(max((len(c) for c in cnts[m]), default=1) for m in menu) or 1
    FT = np.ones((M, K + 1, P, MM), dtype=np.float64)
    for mi, m in enumerate(menu):
        for pi, c in enumerate(cnts[m]):
            if len(c):
                for b in range(1, K + 1):
                    FT[mi, b, pi, : len(c)] = pk.fail_all(N_SEEDS, c, b)
    return dict(pair=pair, L=L, Bm=Bm, menu=menu, ids=ids, P=P, M=M, MM=MM, FT=FT, acc1=acc1, q1=q1)


def fmt_choice(menu, b, L, pv):
    def lbl(m):
        if m == L:
            return "L"
        if m == pv:
            return "pv"
        return m.replace(L, "L")
    return ", ".join(f"{lbl(m)} x{bi}" for m, bi in zip(menu, b) if bi)


def run_model(cfg):
    d = load_pair_data(cfg)
    menu, L, Bm, pv = d["menu"], d["L"], d["Bm"], cfg["pv"]
    P, M, MM, FT, acc1, q1 = d["P"], d["M"], d["MM"], d["FT"], d["acc1"], d["q1"]
    iL, iB = menu.index(L), menu.index(Bm)
    P_sel = P // 2

    single_bs = [tuple(K if j == i else 0 for j in range(M)) for i in range(M)]
    naive_bs = [tuple(x if j == iL else (K - x if j == iB else 0) for j in range(M)) for x in range(K + 1)]
    pair_L_bs = []
    for i in range(M):
        if i == iL:
            continue
        for x in range(1, K):
            b = [0] * M
            b[iL] += x
            b[i] += K - x
            pair_L_bs.append(tuple(b))

    cov_cache, acc_cache, q_cache = {}, {}, {}

    def eval_b(b):
        if b not in cov_cache:
            prod = np.ones((P, MM), dtype=np.float64)
            a = np.zeros(P, dtype=np.float64)
            qs = {qk: np.zeros(P, dtype=np.float64) for qk in QUAL_KEYS}
            for i, bi in enumerate(b):
                if bi:
                    prod = prod * FT[i, bi]
                    a = a + bi * acc1[i]
                    for qk in QUAL_KEYS:
                        qs[qk] = qs[qk] + bi * q1[qk][i]
            cov_cache[b] = (1.0 - prod).sum(1)
            acc_cache[b] = a / K
            q_cache[b] = {qk: qs[qk] / K for qk in QUAL_KEYS}
        return cov_cache[b], acc_cache[b], q_cache[b]

    def fast_greedy_pool(sel, qk, full=True):
        sub_FT = FT[:, :, sel, :]
        Ps = len(sel)
        F1_flat = np.ascontiguousarray(sub_FT[:, 1].reshape(M, Ps * MM))
        inv_Ps = 1.0 / Ps
        acc_m = acc1[:, sel].mean(axis=1)
        q_m = q1[qk][:, sel].mean(axis=1)

        def run_one(bonus):
            b = [0] * M
            nz = []
            prod = np.ones((Ps, MM), dtype=np.float64)
            for _ in range(K):
                sums = F1_flat @ prod.ravel()
                for i in nz:
                    bi = b[i]
                    denom = sub_FT[i, bi]
                    if (denom == 0).any():
                        newp = np.ones((Ps, MM), dtype=np.float64)
                        for j in nz:
                            bj = b[j] + (1 if j == i else 0)
                            newp = newp * sub_FT[j, bj]
                        sums[i] = newp.sum()
                    else:
                        sums[i] = (prod / denom * sub_FT[i, bi + 1]).sum()
                vals = (MM - sums * inv_Ps) + bonus
                bi_ = int(np.argmax(vals))
                bi = b[bi_]
                if bi == 0:
                    prod = prod * sub_FT[bi_, 1]
                    nz.append(bi_)
                else:
                    denom = sub_FT[bi_, bi]
                    if (denom == 0).any():
                        prod = np.ones((Ps, MM), dtype=np.float64)
                        for j in nz:
                            bj = b[j] + (1 if j == bi_ else 0)
                            prod = prod * sub_FT[j, bj]
                    else:
                        prod = prod / denom * sub_FT[bi_, bi + 1]
                b[bi_] += 1
            return tuple(b)

        pts = {b: None for b in single_bs + naive_bs + pair_L_bs}
        for lam in LAMS:
            pts[run_one(float(lam) * acc_m)] = None
        ql = Q_LAMS_FULL if full else Q_LAMS_BOOT
        qal = QA_LAMS_FULL if full else QA_LAMS_BOOT
        for lq in ql:
            for la in qal:
                pts[run_one(float(la) * acc_m + float(lq) * q_m)] = None
        return list(pts.keys())

    def choose_max_cov(bs, sel, acc_t, qk, q_t):
        best_c, best_b = -np.inf, None
        for b in bs:
            c, a, qs = eval_b(b)
            if a[sel].mean() < acc_t - 1e-12:
                continue
            if qs[qk][sel].mean() < q_t - 1e-12:
                continue
            cm = float(c[sel].mean())
            if cm > best_c:
                best_c, best_b = cm, b
        return best_b

    def c_label(qk, kind, val):
        return f"{qk}|retain={int(round(100*val))}%" if kind == "retain" else f"{qk}|delta={val:.2f}"

    def eval_split(sel, ev, full=True):
        _, ta, tq = eval_b(single_bs[iL])
        _, _, bq = eval_b(single_bs[iB])
        tA = float(ta[sel].mean()) - ACC_TOL
        pools = {}
        res = {}
        for qk, kind, val in cfg["constraints"]:
            if qk not in pools:
                pools[qk] = fast_greedy_pool(sel, qk, full=full)
            key = c_label(qk, kind, val)
            tq_s, bq_s = float(tq[qk][sel].mean()), float(bq[qk][sel].mean())
            tq_e, bq_e = float(tq[qk][ev].mean()), float(bq[qk][ev].mean())
            ta_e = float(ta[ev].mean())
            if kind == "retain":
                if tq_s <= bq_s:
                    res[key] = None
                    continue
                q_t = bq_s + val * (tq_s - bq_s)
                q_t_ev = (bq_e + val * (tq_e - bq_e)) if tq_e > bq_e else tq_e
            else:
                q_t = tq_s - val
                q_t_ev = tq_e - val
            bm = choose_max_cov(pools[qk], sel, tA, qk, q_t)
            bs = choose_max_cov(single_bs, sel, tA, qk, q_t)
            cm, am, qm = eval_b(bm)
            cs, as_, qs = eval_b(bs)
            ct, _, _ = eval_b(single_bs[iL])
            res[key] = dict(
                bm=bm, bs=bs,
                cov_m=float(cm[ev].mean()), cov_s=float(cs[ev].mean()), cov_t=float(ct[ev].mean()),
                acc_m=float(am[ev].mean()), acc_s=float(as_[ev].mean()),
                q_m=float(qm[qk][ev].mean()), q_s=float(qs[qk][ev].mean()), q_t_ev=q_t_ev,
                meets_m=bool(am[ev].mean() >= ta_e - ACC_TOL - 1e-12 and qm[qk][ev].mean() >= q_t_ev - 1e-12),
                meets_s=bool(as_[ev].mean() >= ta_e - ACC_TOL - 1e-12 and qs[qk][ev].mean() >= q_t_ev - 1e-12),
                is_mix=bool(sum(1 for x in bm if x > 0) > 1),
            )
        return res

    # A1. 50 halvings (seed=1)
    r0 = np.random.default_rng(1)
    halv = []
    for _ in range(N_HALVINGS):
        perm = r0.permutation(P)
        halv.append(eval_split(perm[:P_sel], perm[P_sel:], full=True))

    # A2. Paired prompt bootstrap (B=500 x H=2, seed=0)
    rng = np.random.default_rng(0)
    ckeys = [c_label(*c) for c in cfg["constraints"]]
    b_m_vs_s = {k: [] for k in ckeys}
    b_m_vs_t = {k: [] for k in ckeys}
    b_s_vs_t = {k: [] for k in ckeys}
    for _ in range(B_BOOT):
        idx = rng.integers(0, P, P)
        rr = []
        for _ in range(H_BOOT):
            perm = idx[rng.permutation(P)]
            rr.append(eval_split(perm[:P_sel], perm[P_sel:], full=False))
        for k in ckeys:
            vals = [r[k] for r in rr if r[k] is not None]
            if vals:
                b_m_vs_s[k].append(float(np.mean([v["cov_m"] - v["cov_s"] for v in vals])))
                b_m_vs_t[k].append(float(np.mean([v["cov_m"] - v["cov_t"] for v in vals])))
                b_s_vs_t[k].append(float(np.mean([v["cov_s"] - v["cov_t"] for v in vals])))

    heldout_out = {}
    for qk, kind, val in cfg["constraints"]:
        k = c_label(qk, kind, val)
        rows = [h[k] for h in halv if h[k] is not None]
        if not rows:
            heldout_out[k] = dict(feasible_rate=0.0)
            continue
        m_chs = [fmt_choice(menu, r["bm"], L, pv) for r in rows]
        s_chs = [fmt_choice(menu, r["bs"], L, pv) for r in rows]
        arr_ms = np.array(b_m_vs_s[k])
        arr_mt = np.array(b_m_vs_t[k])
        arr_st = np.array(b_s_vs_t[k])
        heldout_out[k] = dict(
            n_halvings=len(rows),
            mosaic_modal=max(sorted(set(m_chs)), key=m_chs.count),
            mosaic_top3=dict(Counter(m_chs).most_common(3)),
            mosaic_mix_rate=float(np.mean([r["is_mix"] for r in rows])),
            best_single_modal=max(sorted(set(s_chs)), key=s_chs.count),
            best_single_top3=dict(Counter(s_chs).most_common(3)),
            cov_mosaic=float(np.mean([r["cov_m"] for r in rows])),
            cov_best_single=float(np.mean([r["cov_s"] for r in rows])),
            cov_tuned=float(np.mean([r["cov_t"] for r in rows])),
            acc_mosaic=float(np.mean([r["acc_m"] for r in rows])),
            acc_best_single=float(np.mean([r["acc_s"] for r in rows])),
            q_mosaic=float(np.mean([r["q_m"] for r in rows])),
            q_best_single=float(np.mean([r["q_s"] for r in rows])),
            meets_ev_mosaic=float(np.mean([r["meets_m"] for r in rows])),
            meets_ev_best_single=float(np.mean([r["meets_s"] for r in rows])),
            mosaic_minus_best_single=dict(
                delta=float(np.mean([r["cov_m"] - r["cov_s"] for r in rows])),
                se=float(np.std(arr_ms, ddof=1)),
                ci95=[float(np.quantile(arr_ms, 0.025)), float(np.quantile(arr_ms, 0.975))],
                p_boot_le0=float(np.mean(arr_ms <= 0.0)),
                sig_95_gt0=bool(np.quantile(arr_ms, 0.025) > 0.0),
            ),
            mosaic_minus_tuned=dict(
                delta=float(np.mean([r["cov_m"] - r["cov_t"] for r in rows])),
                se=float(np.std(arr_mt, ddof=1)),
                ci95=[float(np.quantile(arr_mt, 0.025)), float(np.quantile(arr_mt, 0.975))],
            ),
            best_single_minus_tuned=dict(
                delta=float(np.mean([r["cov_s"] - r["cov_t"] for r in rows])),
                se=float(np.std(arr_st, ddof=1)),
                ci95=[float(np.quantile(arr_st, 0.025)), float(np.quantile(arr_st, 0.975))],
            ),
        )

    # B. Full-100-prompt global feasibility of ALL single settings + fixed-mix paired bootstrap (B=2000)
    all_singles = []
    _, ta_all, tq_all = eval_b(single_bs[iL])
    _, _, bq_all = eval_b(single_bs[iB])
    for i, m in enumerate(menu):
        c, a, qs = eval_b(single_bs[i])
        all_singles.append(dict(
            member=m,
            cov=float(c.mean()),
            acc=float(a.mean()),
            pickscore=float(qs["pickscore"].mean()),
            hpsv21=float(qs["hpsv21"].mean()),
            imagereward=float(qs["imagereward"].mean()),
        ))

    name_map = {"L": L, "Bm": Bm, "pv": pv, "rw075": cfg["rw075"], "rw050": cfg["rw050"]}
    rng_fix = np.random.default_rng(42)
    B_FIX = 2000
    boot_idx = rng_fix.integers(0, P, size=(B_FIX, P))

    fixed_comparisons = []
    for label, spec_dict in cfg["highlight_mixes"]:
        b_mix = [0] * M
        for k_short, cnt in spec_dict.items():
            b_mix[menu.index(name_map[k_short])] = cnt
        b_mix = tuple(b_mix)
        cm, am, qm = eval_b(b_mix)

        # Find best globally feasible single setting at each constraint this mix satisfies
        per_c = {}
        for qk, kind, val in cfg["constraints"]:
            ck = c_label(qk, kind, val)
            tA_all = float(ta_all.mean()) - ACC_TOL
            q_t_all = (float(bq_all[qk].mean()) + val * (float(tq_all[qk].mean()) - float(bq_all[qk].mean()))) if kind == "retain" else (float(tq_all[qk].mean()) - val)
            mix_ok = (float(am.mean()) >= tA_all - 1e-12) and (float(qm[qk].mean()) >= q_t_all - 1e-12)
            # Feasible single settings
            feas_s = []
            for i in range(M):
                cs, as_, qs = eval_b(single_bs[i])
                if float(as_.mean()) >= tA_all - 1e-12 and float(qs[qk].mean()) >= q_t_all - 1e-12:
                    feas_s.append((float(cs.mean()), i))
            feas_s.sort(reverse=True)
            best_i = feas_s[0][1]
            cs, as_, qs = eval_b(single_bs[best_i])
            diff = cm - cs
            bd = diff[boot_idx].mean(axis=1)
            per_c[ck] = dict(
                mix_feasible_all100=bool(mix_ok),
                n_feasible_singles=len(feas_s),
                feasible_singles=[menu[i] for _, i in feas_s],
                best_feasible_single=menu[best_i],
                cov_mix=float(cm.mean()),
                cov_best_single=float(cs.mean()),
                delta=float(diff.mean()),
                se=float(np.std(bd, ddof=1)),
                ci95=[float(np.quantile(bd, 0.025)), float(np.quantile(bd, 0.975))],
                p_boot_le0=float(np.mean(bd <= 0.0)),
                sig_95_gt0=bool(np.quantile(bd, 0.025) > 0.0),
            )
        fixed_comparisons.append(dict(
            mix=label,
            cov=float(cm.mean()),
            acc=float(am.mean()),
            pickscore=float(qm["pickscore"].mean()),
            hpsv21=float(qm["hpsv21"].mean()),
            imagereward=float(qm["imagereward"].mean()),
            vs_best_feasible_single_by_constraint=per_c,
        ))

    return dict(
        pair=cfg["pair"],
        P=P,
        menu_size=M,
        all_singles_global=all_singles,
        heldout_mosaic_vs_best_single=heldout_out,
        fixed_mix_vs_best_feasible_single=fixed_comparisons,
    )


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    out = {}
    for cfg in MODELS:
        print(f"[task5] Running quality-constrained mixing significance for {cfg['pair']}...", flush=True)
        r = run_model(cfg)
        out[cfg["pair"]] = r
        for k, v in r["heldout_mosaic_vs_best_single"].items():
            if v.get("n_halvings", 0) == 0:
                continue
            ms = v["mosaic_minus_best_single"]
            print(
                f"  {k:22s}: MOSAIC {v['cov_mosaic']:.2f} ({v['mosaic_modal']}) vs BestSingle {v['cov_best_single']:.2f} ({v['best_single_modal']}) "
                f"| Delta={ms['delta']:+.3f} ± {ms['se']:.3f} [{ms['ci95'][0]:+.3f}, {ms['ci95'][1]:+.3f}] sig={ms['sig_95_gt0']}",
                flush=True,
            )
    p = os.path.join(OUT_DIR, "task5_quality_sig.json")
    json.dump(out, open(p, "w"), indent=1)
    print(f"[task5] Saved {p}", flush=True)


if __name__ == "__main__":
    main()
