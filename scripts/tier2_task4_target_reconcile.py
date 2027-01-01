#!/usr/bin/env python3
"""Tier 2 Task 4: Held-Out Target-Meeting Rates, Calibration Margin Sweep,
Exact 50-Halving Recipe Distributions, and Table 4 vs. Table S18 Reconciliation.

Part A: Across all 6 models in Table 4 (incl. Table 2 SD3.5-M no-KL):
  - Held-out fraction of 50 halvings where A_8^test(s*) >= A*^test (= A_8^test(tuned) - 2 pts)
    AND vs global A* (= global_tuned_acc - 2 pts), for:
    MOSAIC, best single (1x), plain rewrites, rewrites@0.75, naive mixing.
  - Exact recipe distribution across all 50 halvings (count, %, mean held-out Cov_8, acc).
  - Calibration safety-margin sweep: constrain A_8^sel(s) >= A_8^sel(tuned) - 2 pts + margin
    for margin in {0.0, +0.5, +1.0, +1.5, +2.0} pts -> check held-out target-meeting rate & Cov_8.
  - Calibration safety-margin sweep for Table S17 quality-constrained MOSAIC on the 3 preference
    models (adding +0.5/+1.0 pt acc margin AND +0.02/+0.05/+0.10 PickScore margin).

Part B: Exact Table 4 vs. Table S18 Reconciliation (SD3.5-M PickScore KL & SDXL DPO):
  Decomposes the gap between Table 4 (4.50 / 4.26, 79.7%) and Table S18 (3.84/4.06 & 3.89/3.93, 77.9%)
  into:
    (1) Non-modal rewrite halvings driving Table 4's 50-halving mean (vs modal recipe alone),
    (2) Multinomial plug-in product estimator in mixed_indep_proto.json vs unbiased hypergeometric
        product estimator used in Table 4 (on the EXACT same j=0..15 data!),
    (3) Fresh-seed sampling variance on j=16..23 (n=8).

Writes: results/rev_dec2026/tier2/task4_target_reconcile.json
"""
import json
import os
import sys
from collections import Counter, defaultdict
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
ACC_TOL = 0.02
LAMS = np.array([0, 0.25, 0.5, 1, 2, 4, 8, 16, 32, 64, 128, 1e6])
MARGINS_PTS = [0.0, 0.5, 1.0, 1.5, 2.0]


def sd35_geneval_menu(L):
    ALPHAS = [f"{L}|a={a}" for a in (0.25, 0.5, 0.75, 1.25)]
    FWD = [f"tsw:{L}|tau={t}" for t in (0.2, 0.4, 0.6)]
    REV = [f"tsw:{L}|tau={t},rev=1" for t in (0.2, 0.4, 0.6)]
    KNOBS = [f"{L}|{x}" for x in ("pg=0.02", "pg=0.05", "cads=0.1", "ig=0.2-0.8", "cfg=3", "cfg=7", "eta=0.8")]
    extras = [f"pv1-{L}", f"pv1-{L}|a=0.75", f"pv1-{L}|a=0.5", f"pv3-{L}"]
    return list(dict.fromkeys([L, "base"] + ALPHAS + FWD + REV + KNOBS + extras))


MODELS = [
    dict(name="sd35-geneval-nokl", family="sd35m", bench="geneval200", score="geneval",
         L="geneval_nokl", Bm="base", pv="pv1-geneval_nokl", rw75="pv1-geneval_nokl|a=0.75",
         menu=sd35_geneval_menu("geneval_nokl"), is_pref=False),
    dict(name="sd35-geneval-kl", family="sd35m", bench="geneval200", score="geneval",
         L="geneval_kl", Bm="base", pv="pv1-geneval_kl", rw75="pv1-geneval_kl|a=0.75",
         menu=sd35_geneval_menu("geneval_kl"), is_pref=False),
    dict(name="flux-geneval", family="flux", bench="geneval150_e2", score="geneval",
         L=MENUS["flux-geneval"]["L"], Bm=MENUS["flux-geneval"]["base"], pv="pv1-geneval_shi", rw75="pv1-geneval_shi|a=0.75",
         menu=list(dict.fromkeys([MENUS["flux-geneval"]["L"], MENUS["flux-geneval"]["base"]] + MENUS["flux-geneval"]["corridor"] + MENUS["flux-geneval"]["knobs"] + ["pv1-geneval_shi", "pv1-geneval_shi|a=0.75", "pv1-geneval_shi|a=0.5", "pv3-geneval_shi"])),
         is_pref=False),
    dict(name="flux-pick", family="flux", bench="diversity_v3_100", score="vqa_soft_tifa",
         L=MENUS["flux-pick"]["L"], Bm=MENUS["flux-pick"]["base"], pv="pv2-pickscore_shi", rw75="pv2-pickscore_shi|a=0.75",
         menu=list(dict.fromkeys([MENUS["flux-pick"]["L"], MENUS["flux-pick"]["base"]] + MENUS["flux-pick"]["corridor"] + MENUS["flux-pick"]["knobs"] + ["pv2-pickscore_shi", "pv2-pickscore_shi|a=0.75", "pv2-pickscore_shi|a=0.5"])),
         is_pref=True),
    dict(name="sd35-pick-kl", family="sd35m", bench="diversity_v3_100", score="vqa_soft_tifa",
         L=MENUS["sd35-pick-kl"]["L"], Bm=MENUS["sd35-pick-kl"]["base"], pv="pv2-pickscore_kl", rw75="pv2-pickscore_kl|a=0.75",
         menu=list(dict.fromkeys([MENUS["sd35-pick-kl"]["L"], MENUS["sd35-pick-kl"]["base"]] + MENUS["sd35-pick-kl"]["corridor"] + MENUS["sd35-pick-kl"]["knobs"] + ["pv2-pickscore_kl", "pv2-pickscore_kl|a=0.75", "pv2-pickscore_kl|a=0.5"])),
         is_pref=True),
    dict(name="sdxl-dpo", family="sdxl", bench="diversity_v3_100", score="vqa_soft_tifa",
         L=MENUS["sdxl-dpo"]["L"], Bm=MENUS["sdxl-dpo"]["base"], pv="pv2-dpo|cfg=5.0", rw75="pv2-dpo_wi0.75|cfg=5.0",
         menu=list(dict.fromkeys([MENUS["sdxl-dpo"]["L"], MENUS["sdxl-dpo"]["base"]] + MENUS["sdxl-dpo"]["corridor"] + MENUS["sdxl-dpo"]["knobs"] + ["pv2-dpo|cfg=5.0", "pv2-dpo_wi0.75|cfg=5.0", "pv2-dpo_wi0.5|cfg=5.0"])),
         is_pref=True),
]


def load_data(cfg):
    fam, bench, score, menu = cfg["family"], cfg["bench"], cfg["score"], cfg["menu"]
    meta = {p["id"]: p for p in load_prompts(bench)}
    sc = {m: load_scores(fam, m, bench, score) for m in menu}
    is_vlm = score == "vqa_soft_tifa"
    attr, qual = {}, {}
    for m in menu:
        rd = run_dir(fam, member_tag(m), bench)
        if is_vlm:
            ap_ = os.path.join(rd, "scores_vlmattr.jsonl")
            attr[m] = {(r["id"], r["j"]): r for r in read_jsonl(ap_)} if os.path.exists(ap_) else {}
            qp_ = os.path.join(rd, "scores_quality.jsonl")
            qual[m] = {(r["id"], int(r["j"])): r for r in read_jsonl(qp_)} if os.path.exists(qp_) else {}

    def _ok(pid, m):
        ok = all((pid, j) in sc[m] for j in range(N_SEEDS))
        if is_vlm:
            ok = ok and all((pid, j) in attr[m] for j in range(N_SEEDS) if sc[m][(pid, j)].get("correct"))
        return ok

    ids = sorted(pid for pid in meta if all(_ok(pid, m) for m in menu))
    P, M = len(ids), len(menu)
    cnts = {m: [] for m in menu}
    acc1 = np.zeros((M, P), dtype=np.float64)
    pick1 = np.zeros((M, P), dtype=np.float64) if is_vlm else None
    for pi, pid in enumerate(ids):
        keys = {}
        for mi, m in enumerate(menu):
            cors = [bool(sc[m][(pid, j)]["correct"]) for j in range(N_SEEDS)]
            acc1[mi, pi] = np.mean(cors)
            if is_vlm:
                keys[m] = [va.mode_key(attr[m][(pid, j)], va.ATTRS_MAIN) if cors[j] else None for j in range(N_SEEDS)]
                if qual[m]:
                    pick1[mi, pi] = np.mean([float(qual[m][(pid, j)]["pickscore"]) for j in range(N_SEEDS)])
            else:
                keys[m] = [md.geneval_mode_key(meta[pid], sc[m][(pid, j)]) for j in range(N_SEEDS)]
        lab = md.mode_labels(keys, None, None)
        Mx = int(max(l.max(initial=-1) for l in lab.values()) + 1)
        for m in menu:
            l = lab[m]
            cnts[m].append(np.bincount(l[l >= 0], minlength=Mx)[:Mx] if Mx else np.zeros(0, int))

    MM = max(max((len(c) for c in cnts[m]), default=1) for m in menu) or 1
    FT = np.ones((M, K + 1, P, MM), dtype=np.float64)
    FT_mult = np.ones((M, K + 1, P, MM), dtype=np.float64)  # multinomial plug-in for exact S18 reconciliation
    for mi, m in enumerate(menu):
        for pi, c in enumerate(cnts[m]):
            if len(c):
                p_m = c / float(N_SEEDS)
                for b in range(1, K + 1):
                    FT[mi, b, pi, : len(c)] = pk.fail_all(N_SEEDS, c, b)
                    FT_mult[mi, b, pi, : len(c)] = (1.0 - p_m) ** b
    return dict(ids=ids, P=P, M=M, MM=MM, FT=FT, FT_mult=FT_mult, acc1=acc1, pick1=pick1, cnts=cnts)


def fmt_choice(menu, b, L, pv):
    def lbl(m):
        if m == L:
            return "L"
        if m == pv:
            return "pv"
        return m.replace(L, "L")
    return ", ".join(f"{lbl(m)} x{bi}" for m, bi in zip(menu, b) if bi)


def run_model(cfg):
    data = load_data(cfg)
    menu, L, Bm, pv, rw75 = cfg["menu"], cfg["L"], cfg["Bm"], cfg["pv"], cfg["rw75"]
    P, M, MM, FT, acc1 = data["P"], data["M"], data["MM"], data["FT"], data["acc1"]
    iL, iB, iPV, i75 = menu.index(L), menu.index(Bm), menu.index(pv), menu.index(rw75)
    P_sel = P // 2

    cov_cache, acc_cache, pick_cache = {}, {}, {}

    def eval_b(b):
        if b not in cov_cache:
            prod = np.ones((P, MM), dtype=np.float64)
            a = np.zeros(P, dtype=np.float64)
            q = np.zeros(P, dtype=np.float64) if data["pick1"] is not None else None
            for mi, bi in enumerate(b):
                if bi:
                    prod = prod * FT[mi, bi]
                    a = a + bi * acc1[mi]
                    if q is not None:
                        q = q + bi * data["pick1"][mi]
            cov_cache[b] = (1.0 - prod).sum(1)
            acc_cache[b] = a / K
            if q is not None:
                pick_cache[b] = q / K
        return cov_cache[b], acc_cache[b], (pick_cache[b] if data["pick1"] is not None else None)

    single_bs = [tuple(K if j == i else 0 for j in range(M)) for i in range(M)]
    naive_bs = [tuple(x if j == iL else (K - x if j == iB else 0) for j in range(M)) for x in range(K + 1)]
    pair_L_bs = [tuple(x if j == iL else (K - x if j == i else 0) for j in range(M))
                 for i in range(M) if i != iL for x in range(1, K)]

    def greedy_cands(sel):
        FTs = FT[:, :, sel, :]
        accs = acc1[:, sel]
        Ps = len(sel)
        acc_m = accs.mean(axis=1)
        cands = {b: None for b in single_bs + naive_bs}
        for lam in LAMS:
            lk = float(lam) * K
            b = [0] * M
            prod = np.ones((Ps, MM), dtype=np.float64)
            for _ in range(K):
                best, bi_, bp = -np.inf, 0, None
                for i in range(M):
                    bi = b[i]
                    if bi:
                        denom = FTs[i, bi]
                        if (denom == 0).any():
                            newp = np.ones((Ps, MM), dtype=np.float64)
                            for j in range(M):
                                bj = b[j] + (1 if j == i else 0)
                                if bj:
                                    newp = newp * FTs[j, bj]
                        else:
                            newp = prod / denom * FTs[i, bi + 1]
                    else:
                        newp = prod * FTs[i, 1]
                    val = float((1.0 - newp).sum(1).mean()) + lk * float(acc_m[i]) / K
                    if val > best:
                        best, bi_, bp = val, i, newp
                b[bi_] += 1
                prod = bp
            cands[tuple(b)] = None
        return list(cands.keys())

    def choose_from(bs, sel, acc_t, pick_t=None):
        best_c, best_b = -np.inf, None
        for b in bs:
            c, a, q = eval_b(b)
            if a[sel].mean() < acc_t - 1e-12:
                continue
            if pick_t is not None and q[sel].mean() < pick_t - 1e-12:
                continue
            cm = float(c[sel].mean())
            if cm > best_c:
                best_c, best_b = cm, b
        return best_b

    # Exact 50 halvings (seed=1)
    r0 = np.random.default_rng(1)
    splits = []
    for _ in range(N_HALVINGS):
        perm = r0.permutation(P)
        splits.append((perm[:P_sel], perm[P_sel:]))

    global_tuned_acc = float(acc1[iL].mean())
    global_target = global_tuned_acc - ACC_TOL

    # 1. Baseline held-out target-meeting rates (margin = 0)
    methods_eval = {nm: [] for nm in ("MOSAIC", "best_single", "plain_rewrites", "rewrites@0.75", "naive_mixing")}
    recipe_stats = defaultdict(list)

    cand_pools = [greedy_cands(sel) for sel, _ in splits]

    for (sel, ev), cpool in zip(splits, cand_pools):
        tA_sel = float(acc1[iL, sel].mean()) - ACC_TOL
        tA_ev = float(acc1[iL, ev].mean()) - ACC_TOL

        b_mos = choose_from(cpool, sel, tA_sel)
        b_bs = choose_from(single_bs, sel, tA_sel)
        b_nm = choose_from(naive_bs, sel, tA_sel)
        b_pv = single_bs[iPV]
        b_75 = single_bs[i75]

        for nm, b in (("MOSAIC", b_mos), ("best_single", b_bs), ("plain_rewrites", b_pv),
                      ("rewrites@0.75", b_75), ("naive_mixing", b_nm)):
            c, a, _ = eval_b(b)
            am_sel = float(a[sel].mean())
            am_ev = float(a[ev].mean())
            cm_ev = float(c[ev].mean())
            methods_eval[nm].append(dict(
                choice=fmt_choice(menu, b, L, pv),
                cov_ev=cm_ev,
                acc_ev=am_ev,
                acc_tuned_ev=float(acc1[iL, ev].mean()),
                meets_sel=bool(am_sel >= tA_sel - 1e-12),
                meets_ev_paired=bool(am_ev >= tA_ev - 1e-12),
                meets_ev_global=bool(am_ev >= global_target - 1e-12),
                gap_ev_paired_pts=100.0 * (am_ev - tA_ev),
                shortfall_ev_paired_pts=100.0 * max(0.0, tA_ev - am_ev),
            ))
        ch_m = fmt_choice(menu, b_mos, L, pv)
        cm_ev, am_ev = float(eval_b(b_mos)[0][ev].mean()), float(eval_b(b_mos)[1][ev].mean())
        recipe_stats[ch_m].append((cm_ev, am_ev, bool(am_ev >= tA_ev - 1e-12)))

    target_meeting = {}
    for nm, recs in methods_eval.items():
        target_meeting[nm] = dict(
            cov8_mean=float(np.mean([r["cov_ev"] for r in recs])),
            acc_mean_pct=float(100.0 * np.mean([r["acc_ev"] for r in recs])),
            meets_sel_pct=float(100.0 * np.mean([r["meets_sel"] for r in recs])),
            meets_ev_paired_pct=float(100.0 * np.mean([r["meets_ev_paired"] for r in recs])),
            meets_ev_global_pct=float(100.0 * np.mean([r["meets_ev_global"] for r in recs])),
            mean_gap_vs_target_pts=float(np.mean([r["gap_ev_paired_pts"] for r in recs])),
            mean_shortfall_pts=float(np.mean([r["shortfall_ev_paired_pts"] for r in recs])),
            max_shortfall_pts=float(np.max([r["shortfall_ev_paired_pts"] for r in recs])),
        )

    # Exact 50-halving recipe histogram for MOSAIC
    recipe_dist = []
    for ch, vals in sorted(recipe_stats.items(), key=lambda kv: (-len(kv[1]), kv[0])):
        recipe_dist.append(dict(
            recipe=ch,
            count=len(vals),
            pct=float(100.0 * len(vals) / N_HALVINGS),
            mean_cov8_ev=float(np.mean([v[0] for v in vals])),
            mean_acc_ev_pct=float(100.0 * np.mean([v[1] for v in vals])),
            meets_ev_paired_pct=float(100.0 * np.mean([v[2] for v in vals])),
        ))

    # 2. Calibration margin sweep for standard MOSAIC
    margin_sweep = {}
    for m_pts in MARGINS_PTS:
        m_tol = ACC_TOL - (m_pts / 100.0)
        recs = []
        chs = []
        for (sel, ev), cpool in zip(splits, cand_pools):
            tA_sel = float(acc1[iL, sel].mean()) - m_tol
            tA_ev_orig = float(acc1[iL, ev].mean()) - ACC_TOL
            b = choose_from(cpool, sel, tA_sel)
            c, a, _ = eval_b(b)
            am_ev = float(a[ev].mean())
            cm_ev = float(c[ev].mean())
            chs.append(fmt_choice(menu, b, L, pv))
            recs.append((cm_ev, am_ev, am_ev >= tA_ev_orig - 1e-12, am_ev >= global_target - 1e-12,
                         100.0 * max(0.0, tA_ev_orig - am_ev)))
        modal = max(sorted(set(chs)), key=chs.count)
        margin_sweep[f"+{m_pts:.1f}pt"] = dict(
            sel_tol_pts=round(2.0 - m_pts, 2),
            cov8=float(np.mean([r[0] for r in recs])),
            acc_pct=float(100.0 * np.mean([r[1] for r in recs])),
            meets_ev_paired_pct=float(100.0 * np.mean([r[2] for r in recs])),
            meets_ev_global_pct=float(100.0 * np.mean([r[3] for r in recs])),
            mean_shortfall_pts=float(np.mean([r[4] for r in recs])),
            modal_choice=modal,
            modal_count=chs.count(modal),
        )

    # 3. Quality-constrained (Table S17, PickScore >= 75% gap) safety-margin sweep on preference models
    s17_margin_sweep = None
    if cfg["is_pref"] and data["pick1"] is not None:
        s17_margin_sweep = {}
        # Use cpool + pair_L_bs for joint candidates (fast, exact match to top mixes)
        for acc_m, q_m in ((0.0, 0.0), (0.5, 0.0), (0.5, 0.03), (1.0, 0.05), (1.0, 0.10)):
            recs = []
            chs = []
            for (sel, ev), cpool in zip(splits, cand_pools):
                jpool = list(dict.fromkeys(cpool + pair_L_bs))
                tA_sel = float(acc1[iL, sel].mean()) - ACC_TOL + (acc_m / 100.0)
                tA_ev = float(acc1[iL, ev].mean()) - ACC_TOL
                tq_sel, bq_sel = float(data["pick1"][iL, sel].mean()), float(data["pick1"][iB, sel].mean())
                tq_ev, bq_ev = float(data["pick1"][iL, ev].mean()), float(data["pick1"][iB, ev].mean())
                qt_sel = bq_sel + 0.75 * (tq_sel - bq_sel) + q_m
                qt_ev = bq_ev + 0.75 * (tq_ev - bq_ev)
                b = choose_from(jpool, sel, tA_sel, pick_t=qt_sel)
                if b is None:
                    b = single_bs[iL]
                c, a, q = eval_b(b)
                am_ev, qm_ev, cm_ev = float(a[ev].mean()), float(q[ev].mean()), float(c[ev].mean())
                chs.append(fmt_choice(menu, b, L, pv))
                recs.append((cm_ev, am_ev, qm_ev,
                             am_ev >= tA_ev - 1e-12,
                             qm_ev >= qt_ev - 1e-12,
                             (am_ev >= tA_ev - 1e-12) and (qm_ev >= qt_ev - 1e-12)))
            modal = max(sorted(set(chs)), key=chs.count)
            s17_margin_sweep[f"acc+{acc_m:.1f}pt,pick+{q_m:.2f}"] = dict(
                cov8=float(np.mean([r[0] for r in recs])),
                d_cov_vs_tuned=float(np.mean([r[0] for r in recs]) - float(eval_b(single_bs[iL])[0].mean())),
                acc_pct=float(100.0 * np.mean([r[1] for r in recs])),
                pickscore=float(np.mean([r[2] for r in recs])),
                meets_acc_ev_pct=float(100.0 * np.mean([r[3] for r in recs])),
                meets_pick_ev_pct=float(100.0 * np.mean([r[4] for r in recs])),
                meets_both_ev_pct=float(100.0 * np.mean([r[5] for r in recs])),
                modal_choice=modal,
            )

    # 4. Exact Table 4 vs S18 check for sd35-pick-kl and sdxl-dpo
    s18_reconcile = None
    if cfg["name"] in ("sd35-pick-kl", "sdxl-dpo"):
        n_tuned = 3 if cfg["name"] == "sd35-pick-kl" else 6
        n_base = K - n_tuned
        b_modal = [0] * M
        b_modal[iL] = n_tuned
        b_modal[iB] = n_base
        b_modal = tuple(b_modal)

        # Hypergeometric product estimator (Table 4 / analysis_final.py) on ALL 100 prompts j=0..15
        prod_hyp = data["FT"][iL, n_tuned] * data["FT"][iB, n_base]
        cov_hyp_all100 = float((1.0 - prod_hyp).sum(1).mean())
        # Multinomial plug-in product estimator (Table S18 / rev_u1221_protocol_eval.py) on ALL 100 prompts j=0..15
        prod_mult = data["FT_mult"][iL, n_tuned] * data["FT_mult"][iB, n_base]
        cov_mult_all100 = float((1.0 - prod_mult).sum(1).mean())
        acc_modal_all100 = float((n_tuned * acc1[iL].mean() + n_base * acc1[iB].mean()) / K)

        # Load mixed_indep_proto.json for exact side-by-side comparison
        s18 = json.load(open(os.path.join(RES, "rev_dec2026", "indep", "mixed_indep_proto.json")))
        s18_key = "sd35m_5base_3pkl" if cfg["name"] == "sd35-pick-kl" else "sdxl_2base_6dpo"
        s18_cfg = s18["configs"][s18_key]

        # Split MOSAIC's 50 halvings into modal vs non-modal
        modal_label = fmt_choice(menu, b_modal, L, pv)
        m_halvs = [r for r in methods_eval["MOSAIC"] if r["choice"] == modal_label]
        nm_halvs = [r for r in methods_eval["MOSAIC"] if r["choice"] != modal_label]
        rw_halvs = [r for r in methods_eval["MOSAIC"] if "pv" in r["choice"]]

        s18_reconcile = dict(
            modal_recipe=modal_label,
            modal_count_of_50=len(m_halvs),
            non_modal_count_of_50=len(nm_halvs),
            rewrite_containing_halvings_of_50=len(rw_halvs),
            tab4_mosaic_50halv_cov8=target_meeting["MOSAIC"]["cov8_mean"],
            tab4_mosaic_50halv_acc_pct=target_meeting["MOSAIC"]["acc_mean_pct"],
            modal_only_halvings_cov8=float(np.mean([r["cov_ev"] for r in m_halvs])) if m_halvs else None,
            non_modal_halvings_cov8=float(np.mean([r["cov_ev"] for r in nm_halvs])) if nm_halvs else None,
            rewrite_halvings_cov8=float(np.mean([r["cov_ev"] for r in rw_halvs])) if rw_halvs else None,
            fixed_modal_hypergeom_j0_15_cov8=cov_hyp_all100,
            fixed_modal_multinomial_j0_15_cov8=cov_mult_all100,
            fixed_modal_j0_15_acc_pct=100.0 * acc_modal_all100,
            s18_product_est_j0_15_cov8=s18_cfg["product_est_j0_15"]["cov8"]["mean"],
            s18_product_est_j0_15_acc_pct=100.0 * s18_cfg["product_est_j0_15"]["acc"]["mean"],
            s18_indep_j16_23_cov8=s18_cfg["indep_j16_23"]["cov8"]["mean"],
            s18_indep_j16_23_acc_pct=100.0 * s18_cfg["indep_j16_23"]["acc"]["mean"],
            s18_paired_j0_7_cov8=s18_cfg["paired_j0_7"]["cov8"]["mean"],
            s18_tuned_single_old_vs_indep=dict(
                cov8_old=s18_cfg["single_sanity"]["tuned_cov8_old"],
                cov8_indep=s18_cfg["single_sanity"]["tuned_cov8_indep"],
                acc_old_pct=100.0 * s18_cfg["single_sanity"]["tuned_acc_old"],
                acc_indep_pct=100.0 * s18_cfg["single_sanity"]["tuned_acc_indep"],
            ),
            decomposition=dict(
                gap_tab4_minus_fixed_modal_hypergeom=target_meeting["MOSAIC"]["cov8_mean"] - cov_hyp_all100,
                gap_hypergeom_minus_multinomial_j0_15=cov_hyp_all100 - cov_mult_all100,
                gap_indep_minus_hypergeom=s18_cfg["indep_j16_23"]["cov8"]["mean"] - cov_hyp_all100,
            ),
        )

    return dict(
        name=cfg["name"],
        P_total=P,
        global_tuned_acc_pct=100.0 * global_tuned_acc,
        global_target_pct=100.0 * global_target,
        target_meeting=target_meeting,
        recipe_dist_50_halvings=recipe_dist,
        margin_sweep=margin_sweep,
        s17_margin_sweep=s17_margin_sweep,
        s18_reconcile=s18_reconcile,
    )


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    results = []
    for cfg in MODELS:
        print(f"[task4] Running target-meeting, margin sweep & S18 reconciliation for {cfg['name']}...", flush=True)
        r = run_model(cfg)
        results.append(r)
        tm = r["target_meeting"]
        print(
            f"  {cfg['name']:18s}: MOSAIC meets(ev)={tm['MOSAIC']['meets_ev_paired_pct']:3.0f}% (glob {tm['MOSAIC']['meets_ev_global_pct']:3.0f}%), "
            f"best_single={tm['best_single']['meets_ev_paired_pct']:3.0f}%, pv={tm['plain_rewrites']['meets_ev_paired_pct']:3.0f}%, "
            f"naive={tm['naive_mixing']['meets_ev_paired_pct']:3.0f}% | +1pt margin -> meets={r['margin_sweep']['+1.0pt']['meets_ev_paired_pct']:.0f}%, cov={r['margin_sweep']['+1.0pt']['cov8']:.2f}",
            flush=True,
        )
        if r["s18_reconcile"]:
            s = r["s18_reconcile"]
            print(
                f"  [S18 {cfg['name']}] tab4={s['tab4_mosaic_50halv_cov8']:.2f} (modal {s['modal_count_of_50']}/50={s['modal_only_halvings_cov8']:.2f}, "
                f"non-modal {s['non_modal_count_of_50']}/50={s['non_modal_halvings_cov8']:.2f}) | "
                f"fixed modal hyp={s['fixed_modal_hypergeom_j0_15_cov8']:.2f} vs mult={s['fixed_modal_multinomial_j0_15_cov8']:.2f} "
                f"(s18 prod={s['s18_product_est_j0_15_cov8']:.2f}) vs indep={s['s18_indep_j16_23_cov8']:.2f}",
                flush=True,
            )
    jp = os.path.join(OUT_DIR, "task4_target_reconcile.json")
    with open(jp, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"[task4] Wrote {jp}", flush=True)


if __name__ == "__main__":
    main()
