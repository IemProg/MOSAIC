#!/usr/bin/env python3
"""Round 2 Micro-Polish Offline Computation Script.

Computes:
  1. Table S19(b) aligned 100% to Table S17 (tier2_task5_quality_sig.py exact loader,
     2D (la, lq) candidate pool, 50 halvings seed=1, PickScore >= 75% gap).
  2. Table S21 64-seed base DINOv2 (P=124) paired prompt bootstrap SEs & 95% CIs
     for (MOSAIC - tuned) and (MOSAIC - plain RW) on SD3.5-M GenEval no-KL & KL.
  3. Table S23 in-support Cov_8^{in} paired prompt bootstrap SEs & 95% CIs
     for (MOSAIC - tuned), (MOSAIC - plain RW), (RW@0.5 - tuned), (RW@0.5 - plain RW),
     (plain RW - tuned) on SD3.5-M GenEval no-KL & KL (main & layout, restricted P=124).
  4. Diagnostic check of SDXL DPO tuned Soft-TIFA 81.4% vs 81.9% and 4.26 vs 4.27.

Writes: results/rev_dec2026/tier2/round2_polish.json
"""
import json
import os
import sys
from collections import Counter
import numpy as np

ROOT = os.environ.get("MOSAIC_ROOT") or os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "results")
OUT = os.path.join(RES, "rev_dec2026", "tier2", "round2_polish.json")
sys.path.insert(0, os.path.join(ROOT, "code"))
sys.path.insert(0, os.path.join(ROOT, "scripts"))

import tier2_task5_quality_sig as t5  # noqa: E402
import tier2_task6_s20_iia as t6  # noqa: E402
from mosaic import coverage as cov  # noqa: E402
from mosaic import modes as md  # noqa: E402
from mosaic import passk as pk  # noqa: E402
from mosaic.analyze import load_scores  # noqa: E402
from mosaic.embed import load_emb  # noqa: E402
from mosaic.io import load_prompts, read_jsonl  # noqa: E402
from mosaic.paths import run_dir  # noqa: E402


def boot_paired(diff_arr, B=2000, seed=0):
    arr = np.asarray(diff_arr, dtype=np.float64)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(arr), size=(B, len(arr)))
    bs = arr[idx].mean(axis=1)
    lo, hi = float(np.quantile(bs, 0.025)), float(np.quantile(bs, 0.975))
    return dict(
        mean=float(arr.mean()),
        se=float(bs.std(ddof=1)),
        ci95=[lo, hi],
        sig=bool(lo > 0 or hi < 0),
    )


def part1_s19b_aligned():
    print("=== Part 1: Table S19(b) aligned to Table S17 ===")
    margins = [
        (0.000, 0.00),
        (0.005, 0.03),
        (0.010, 0.05),
        (0.010, 0.10),
    ]
    out = {}
    for cfg in t5.MODELS:
        d = t5.load_pair_data(cfg)
        pair, menu, L, Bm, pv = d["pair"], d["menu"], d["L"], d["Bm"], cfg["pv"]
        P, M, MM, FT, acc1, q1 = d["P"], d["M"], d["MM"], d["FT"], d["acc1"], d["q1"]
        iL, iB = menu.index(L), menu.index(Bm)
        P_sel = P // 2
        K = t5.K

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
                qs = {qk: np.zeros(P, dtype=np.float64) for qk in t5.QUAL_KEYS}
                for i, bi in enumerate(b):
                    if bi:
                        prod = prod * FT[i, bi]
                        a = a + bi * acc1[i]
                        for qk in t5.QUAL_KEYS:
                            qs[qk] = qs[qk] + bi * q1[qk][i]
                cov_cache[b] = (1.0 - prod).sum(1)
                acc_cache[b] = a / K
                q_cache[b] = {qk: qs[qk] / K for qk in t5.QUAL_KEYS}
            return cov_cache[b], acc_cache[b], q_cache[b]

        def fast_greedy_pool(sel, qk):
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
            for lam in t5.LAMS:
                pts[run_one(float(lam) * acc_m)] = None
            for lq in t5.Q_LAMS_FULL:
                for la in t5.QA_LAMS_FULL:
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
            return best_b if best_b is not None else single_bs[iL]

        # Exact 50 halvings (seed=1) matching Table S17
        r0 = np.random.default_rng(1)
        splits = []
        pools = []
        for _ in range(t5.N_HALVINGS):
            perm = r0.permutation(P)
            sel, ev = perm[:P_sel], perm[P_sel:]
            splits.append((sel, ev))
            pools.append(fast_greedy_pool(sel, "pickscore"))

        _, ta, tq = eval_b(single_bs[iL])
        _, _, bq = eval_b(single_bs[iB])
        ct, _, _ = eval_b(single_bs[iL])

        rows = []
        for amarg, qmarg in margins:
            covs, dts, dss, ma_list, mq_list, mb_list, choices = [], [], [], [], [], [], []
            for (sel, ev), pool in zip(splits, pools):
                ta_s, ta_e = float(ta[sel].mean()), float(ta[ev].mean())
                tq_s, bq_s = float(tq["pickscore"][sel].mean()), float(bq["pickscore"][sel].mean())
                tq_e, bq_e = float(tq["pickscore"][ev].mean()), float(bq["pickscore"][ev].mean())
                acc_t_sel = ta_s - t5.ACC_TOL + amarg
                q_t_sel = min(tq_s, bq_s + 0.75 * (tq_s - bq_s) + qmarg)
                q_t_ev = bq_e + 0.75 * (tq_e - bq_e)
                acc_t_ev = ta_e - t5.ACC_TOL

                bm = choose_max_cov(pool, sel, acc_t_sel, "pickscore", q_t_sel)
                bs = choose_max_cov(single_bs, sel, acc_t_sel, "pickscore", q_t_sel)
                cm, am, qm = eval_b(bm)
                cs, _, _ = eval_b(bs)

                ok_a = bool(am[ev].mean() >= acc_t_ev - 1e-12)
                ok_q = bool(qm["pickscore"][ev].mean() >= q_t_ev - 1e-12)
                covs.append(float(cm[ev].mean()))
                dts.append(float(cm[ev].mean() - ct[ev].mean()))
                dss.append(float(cm[ev].mean() - cs[ev].mean()))
                ma_list.append(ok_a)
                mq_list.append(ok_q)
                mb_list.append(ok_a and ok_q)
                choices.append(t5.fmt_choice(menu, bm, L, pv))

            modal, modal_cnt = Counter(choices).most_common(1)[0]
            rec = dict(
                acc_margin_pt=round(amarg * 100, 2),
                pick_margin=qmarg,
                cov8=float(np.mean(covs)),
                delta_vs_tuned=float(np.mean(dts)),
                delta_vs_best_single=float(np.mean(dss)),
                meets_acc_pct=100.0 * float(np.mean(ma_list)),
                meets_pick_pct=100.0 * float(np.mean(mq_list)),
                meets_both_pct=100.0 * float(np.mean(mb_list)),
                modal_choice=modal,
                modal_count=int(modal_cnt),
                mix_rate_pct=100.0 * float(np.mean(["," in c for c in choices])),
            )
            rows.append(rec)
            print(
                f"  {pair} (+{amarg*100:.1f}pt, +{qmarg:.2f}): "
                f"cov8={rec['cov8']:.2f} (dt={rec['delta_vs_tuned']:+.2f}, ds={rec['delta_vs_best_single']:+.2f}) "
                f"acc={rec['meets_acc_pct']:.0f}% pick={rec['meets_pick_pct']:.0f}% both={rec['meets_both_pct']:.0f}% "
                f"modal={modal} ({modal_cnt}/50)"
            )
        out[pair] = rows
    return out


def part2_s21_dino64_ses():
    print("\n=== Part 2: Table S21 64-seed base DINOv2 (P=124) SEs ===")
    meta = {p["id"]: p for p in load_prompts(t6.BENCH)}
    ext_path = os.path.join(run_dir("sd35m", "base", "geneval150_e2"), "scores_geneval.jsonl")
    ext_base = {(r["id"], int(r["j"])): r for r in read_jsonl(ext_path)}
    z64 = np.load(os.path.join(run_dir("sd35m", "base", "geneval150_e2"), "emb_dinov2.npz"))
    emb64 = {(str(i), int(j)): e.astype(np.float32) for i, j, e in zip(z64["ids"], z64["js"], z64["emb"])}

    out = {}
    for L in ("geneval_nokl", "geneval_kl"):
        menu = t6.build_menu(L)
        M = len(menu)
        iL, iB = menu.index(L), menu.index("base")
        iRW = menu.index(f"pv1-{L}")
        det = {m: load_scores(t6.FAMILY, m, t6.BENCH, "geneval") for m in menu}
        emb = {m: load_emb(t6.FAMILY, m, t6.BENCH, "dinov2") for m in menu}
        ids = sorted(pid for pid in meta if all((pid, j) in det[m] for m in menu for j in range(t6.N_SEEDS)))
        P = len(ids)

        # Main mode FT (for MOSAIC selection, matching protocol)
        cnts_main = {m: [] for m in menu}
        acc1 = np.zeros((M, P), dtype=np.float64)
        for pi, pid in enumerate(ids):
            keys = {}
            for mi, m in enumerate(menu):
                cors = [bool(det[m][(pid, j)]["correct"]) for j in range(t6.N_SEEDS)]
                acc1[mi, pi] = np.mean(cors)
                keys[m] = [md.geneval_mode_key(meta[pid], det[m][(pid, j)]) if cors[j] else None for j in range(t6.N_SEEDS)]
            lab = md.mode_labels(keys, None, None)
            Mx = int(max(l.max(initial=-1) for l in lab.values()) + 1)
            for m in menu:
                l = lab[m]
                cnts_main[m].append(np.bincount(l[l >= 0], minlength=Mx)[:Mx] if Mx else np.zeros(0, int))
        MM_main = max(max((len(c) for c in cnts_main[m]), default=1) for m in menu) or 1
        FT_main = np.ones((M, t6.K + 1, P, MM_main), dtype=np.float64)
        for mi, m in enumerate(menu):
            for pi, c in enumerate(cnts_main[m]):
                if len(c):
                    for b in range(1, t6.K + 1):
                        FT_main[mi, b, pi, : len(c)] = pk.fail_all(t6.N_SEEDS, c, b)

        # Pooled 64-seed base + 16-seed menu DINOv2 clusters (matching task6_s20_iia.py Part A)
        cnts_dino = {m: [] for m in menu}
        restr_idx = []
        for pi, pid in enumerate(ids):
            b64_cor = [j for j in range(64) if ext_base[(pid, j)]["correct"]]
            if len(b64_cor) >= 8:
                restr_idx.append(pi)
            embs_list = [emb64[(pid, j)] for j in b64_cor]
            slices = {"__b64__": (0, len(b64_cor))}
            cur = len(b64_cor)
            for m in menu:
                m_cor = [j for j in range(t6.N_SEEDS) if det[m][(pid, j)]["correct"]]
                embs_list.extend(emb[m][(pid, j)] for j in m_cor)
                slices[m] = (cur, cur + len(m_cor))
                cur += len(m_cor)
            if cur == 0:
                for m in menu:
                    cnts_dino[m].append(np.zeros(0, int))
                continue
            X = np.stack(embs_list, axis=0)
            lab = cov.cluster_labels(X, t6.TAU_DINO, linkage="average")
            Mx = int(lab.max()) + 1
            for m in menu:
                s, e = slices[m]
                l = lab[s:e]
                cnts_dino[m].append(np.bincount(l, minlength=Mx)[:Mx] if len(l) else np.zeros(0, int))

        restr_idx = np.array(restr_idx, dtype=int)
        MM_dino = max(max((len(c) for c in cnts_dino[m]), default=1) for m in menu) or 1
        FT_dino = np.ones((M, t6.K + 1, P, MM_dino), dtype=np.float64)
        for mi, m in enumerate(menu):
            for pi, c in enumerate(cnts_dino[m]):
                if len(c):
                    for b in range(1, t6.K + 1):
                        FT_dino[mi, b, pi, : len(c)] = pk.fail_all(t6.N_SEEDS, c, b)

        # Point estimates over 50 halvings (seed=1) on all P=150, evaluated on ev ∩ restr_idx
        b_tuned = tuple(t6.K if j == iL else 0 for j in range(M))
        b_rw = tuple(t6.K if j == iRW else 0 for j in range(M))
        cov_tuned = t6.eval_b_cov(FT_dino, b_tuned)
        cov_rw = t6.eval_b_cov(FT_dino, b_rw)

        r0 = np.random.default_rng(1)
        P_sel = P // 2
        restr_set = set(restr_idx.tolist())
        # Per-prompt average over halvings where prompt is in eval half (for prompt-cluster bootstrap)
        sum_m = np.zeros(P, dtype=np.float64)
        cnt_m = np.zeros(P, dtype=np.int64)
        halv_m, halv_t, halv_rw = [], [], []
        for _ in range(50):
            perm = r0.permutation(P)
            sel, ev = perm[:P_sel], perm[P_sel:]
            bm = t6.fast_choose_mosaic(FT_main, acc1, sel, iL, iB)
            cm = t6.eval_b_cov(FT_dino, bm)
            ev_r = np.array([i for i in ev if i in restr_set], dtype=int)
            halv_m.append(float(cm[ev_r].mean()))
            halv_t.append(float(cov_tuned[ev_r].mean()))
            halv_rw.append(float(cov_rw[ev_r].mean()))
            sum_m[ev] += cm[ev]
            cnt_m[ev] += 1

        # Leak-free paired prompt bootstrap (B=500 x H=2, seed=0) — exact same protocol as colourfree_debt.json!
        rng_b = np.random.default_rng(0)
        B_BOOT, H_BOOT = 500, 2
        d_mt_boot = np.zeros(B_BOOT, dtype=np.float64)
        d_mrw_boot = np.zeros(B_BOOT, dtype=np.float64)
        for bi in range(B_BOOT):
            sample = rng_b.integers(0, P, size=P)
            # Build resampled FT_main, acc1, FT_dino views via indexing
            dt_acc, drw_acc = [], []
            for _ in range(H_BOOT):
                perm = rng_b.permutation(P)
                sel = sample[perm[:P_sel]]
                ev = sample[perm[P_sel:]]
                bm = t6.fast_choose_mosaic(FT_main, acc1, sel, iL, iB)
                cm = t6.eval_b_cov(FT_dino, bm)
                ev_r = np.array([i for i in ev if i in restr_set], dtype=int)
                dt_acc.append(float((cm[ev_r] - cov_tuned[ev_r]).mean()))
                drw_acc.append(float((cm[ev_r] - cov_rw[ev_r]).mean()))
            d_mt_boot[bi] = np.mean(dt_acc)
            d_mrw_boot[bi] = np.mean(drw_acc)

        # Also prompt-level bootstrap over per-prompt held-out averages on restr_idx
        per_p_m = sum_m[restr_idx] / np.maximum(cnt_m[restr_idx], 1)
        pboot_mt = boot_paired(per_p_m - cov_tuned[restr_idx], B=2000, seed=0)
        pboot_mrw = boot_paired(per_p_m - cov_rw[restr_idx], B=2000, seed=0)

        rec = dict(
            P_restricted=int(len(restr_idx)),
            tuned=float(np.mean(halv_t)),
            mosaic=float(np.mean(halv_m)),
            plain_rw=float(np.mean(halv_rw)),
            delta_vs_tuned_mean=float(np.mean(halv_m) - np.mean(halv_t)),
            delta_vs_rw_mean=float(np.mean(halv_m) - np.mean(halv_rw)),
            leakfree_boot_B500x2=dict(
                mosaic_minus_tuned=dict(
                    se=float(d_mt_boot.std(ddof=1)),
                    ci95=[float(np.quantile(d_mt_boot, 0.025)), float(np.quantile(d_mt_boot, 0.975))],
                    sig=bool(np.quantile(d_mt_boot, 0.025) > 0 or np.quantile(d_mt_boot, 0.975) < 0),
                ),
                mosaic_minus_rw=dict(
                    se=float(d_mrw_boot.std(ddof=1)),
                    ci95=[float(np.quantile(d_mrw_boot, 0.025)), float(np.quantile(d_mrw_boot, 0.975))],
                    sig=bool(np.quantile(d_mrw_boot, 0.025) > 0 or np.quantile(d_mrw_boot, 0.975) < 0),
                ),
            ),
            per_prompt_boot_B2000=dict(
                mosaic_minus_tuned=pboot_mt,
                mosaic_minus_rw=pboot_mrw,
            ),
        )
        out[L] = rec
        lf = rec["leakfree_boot_B500x2"]
        print(
            f"  {L} (P={rec['P_restricted']}): tuned={rec['tuned']:.2f}, MOSAIC={rec['mosaic']:.2f} "
            f"| M-T={rec['delta_vs_tuned_mean']:+.2f}±{lf['mosaic_minus_tuned']['se']:.2f} "
            f"CI={np.round(lf['mosaic_minus_tuned']['ci95'], 2).tolist()} "
            f"| M-RW={rec['delta_vs_rw_mean']:+.2f}±{lf['mosaic_minus_rw']['se']:.2f} "
            f"CI={np.round(lf['mosaic_minus_rw']['ci95'], 2).tolist()}"
        )
    return out


def part3_s23_insupport_ses():
    print("\n=== Part 3: Table S23 In-Support Cov_8^{in} Paired Bootstrap SEs ===")
    meta = {p["id"]: p for p in load_prompts(t6.BENCH)}
    ext_path = os.path.join(run_dir("sd35m", "base", "geneval150_e2"), "scores_geneval.jsonl")
    ext_base = {(r["id"], int(r["j"])): r for r in read_jsonl(ext_path)}

    out = {}
    for L in ("geneval_nokl", "geneval_kl"):
        menu = t6.build_menu(L)
        M = len(menu)
        iL, iB = menu.index(L), menu.index("base")
        iRW = menu.index(f"pv1-{L}")
        iRW75 = menu.index(f"pv1-{L}|a=0.75")
        iRW50 = menu.index(f"pv1-{L}|a=0.5")
        det = {m: load_scores(t6.FAMILY, m, t6.BENCH, "geneval") for m in menu}
        ids = sorted(pid for pid in meta if all((pid, j) in det[m] for m in menu for j in range(t6.N_SEEDS)))
        P = len(ids)

        def build_ft_and_mask(layout_only=False):
            cnts = {m: [] for m in menu}
            in_mask_list = []
            restr_idx = []
            acc1 = np.zeros((M, P), dtype=np.float64)
            for pi, pid in enumerate(ids):
                b64_keys = []
                for j in range(64):
                    r = ext_base[(pid, j)]
                    if r["correct"]:
                        kk = md.geneval_mode_key(meta[pid], r)
                        if kk is not None:
                            b64_keys.append(kk.split("/")[0] if layout_only else kk)
                if len(b64_keys) >= 8:
                    restr_idx.append(pi)
                keys = {"__b64__": b64_keys}
                for mi, m in enumerate(menu):
                    cors = [bool(det[m][(pid, j)]["correct"]) for j in range(t6.N_SEEDS)]
                    acc1[mi, pi] = np.mean(cors)
                    ks = []
                    for j in range(t6.N_SEEDS):
                        if cors[j]:
                            kk = md.geneval_mode_key(meta[pid], det[m][(pid, j)])
                            ks.append((kk.split("/")[0] if layout_only else kk) if kk is not None else None)
                        else:
                            ks.append(None)
                    keys[m] = ks
                lab = md.mode_labels(keys, None, None)
                Mx = int(max(l.max(initial=-1) for l in lab.values()) + 1)
                b64_l = lab["__b64__"]
                b64_cnt = np.bincount(b64_l[b64_l >= 0], minlength=Mx)[:Mx] if Mx else np.zeros(0, int)
                in_mask_list.append(b64_cnt > 0)
                for m in menu:
                    l = lab[m]
                    cnts[m].append(np.bincount(l[l >= 0], minlength=Mx)[:Mx] if Mx else np.zeros(0, int))
            MM = max(max((len(c) for c in cnts[m]), default=1) for m in menu) or 1
            FT = np.ones((M, t6.K + 1, P, MM), dtype=np.float64)
            in_mask = np.zeros((P, MM), dtype=bool)
            for pi, mk in enumerate(in_mask_list):
                if len(mk):
                    in_mask[pi, : len(mk)] = mk
            for mi, m in enumerate(menu):
                for pi, c in enumerate(cnts[m]):
                    if len(c):
                        for b in range(1, t6.K + 1):
                            FT[mi, b, pi, : len(c)] = pk.fail_all(t6.N_SEEDS, c, b)
            return FT, acc1, in_mask, np.array(restr_idx, dtype=int)

        FT_main, acc1, mask_main, restr_idx = build_ft_and_mask(layout_only=False)
        FT_lay, _, mask_lay, _ = build_ft_and_mask(layout_only=True)

        # Fit 50 halvings on main (seed=1) once
        r0 = np.random.default_rng(1)
        P_sel = P // 2
        splits_bm = []
        for _ in range(50):
            perm = r0.permutation(P)
            sel, ev = perm[:P_sel], perm[P_sel:]
            bm = t6.fast_choose_mosaic(FT_main, acc1, sel, iL, iB)
            splits_bm.append((ev, bm))

        def eval_in(FT, in_mask, b):
            prod = np.ones((P, FT.shape[3]), dtype=np.float64)
            for mi, bi in enumerate(b):
                if bi:
                    prod = prod * FT[mi, bi]
            return ((1.0 - prod) * in_mask).sum(1)

        out[L] = {}
        for dname, FT_d, mask_d in [("main", FT_main, mask_main), ("layout", FT_lay, mask_lay)]:
            b_t = tuple(t6.K if j == iL else 0 for j in range(M))
            b_rw = tuple(t6.K if j == iRW else 0 for j in range(M))
            b_75 = tuple(t6.K if j == iRW75 else 0 for j in range(M))
            b_50 = tuple(t6.K if j == iRW50 else 0 for j in range(M))

            c_t = eval_in(FT_d, mask_d, b_t)
            c_rw = eval_in(FT_d, mask_d, b_rw)
            c_75 = eval_in(FT_d, mask_d, b_75)
            c_50 = eval_in(FT_d, mask_d, b_50)

            sum_m = np.zeros(P, dtype=np.float64)
            cnt_m = np.zeros(P, dtype=np.int64)
            for ev, bm in splits_bm:
                cm = eval_in(FT_d, mask_d, bm)
                sum_m[ev] += cm[ev]
                cnt_m[ev] += 1
            c_m = sum_m / np.maximum(cnt_m, 1)

            r = restr_idx
            contrasts = {
                "mosaic_minus_tuned": boot_paired(c_m[r] - c_t[r]),
                "mosaic_minus_plain_rw": boot_paired(c_m[r] - c_rw[r]),
                "rw05_minus_tuned": boot_paired(c_50[r] - c_t[r]),
                "rw05_minus_plain_rw": boot_paired(c_50[r] - c_rw[r]),
                "plain_rw_minus_tuned": boot_paired(c_rw[r] - c_t[r]),
            }
            out[L][dname] = contrasts
            print(f"  {L} / {dname}:")
            for k, v in contrasts.items():
                print(f"    {k:22s}: {v['mean']:+.2f} ± {v['se']:.2f}  CI={np.round(v['ci95'], 2).tolist()} sig={v['sig']}")
    return out


def part4_sdxl_check():
    print("\n=== Part 4: SDXL DPO 81.4% vs 81.9% & 4.26 vs 4.27 check ===")
    qp = json.load(open(os.path.join(RES, "rev_dec2026", "quality", "quality_pareto.json")))
    fu = json.load(open(os.path.join(RES, "e2b", "sdxl-dpo", "final_uniform.json")))
    fp = json.load(open(os.path.join(RES, "e2b", "sdxl-dpo", "final.json")))
    mi = json.load(open(os.path.join(RES, "rev_dec2026", "indep", "mixed_indep_proto.json")))

    # Check scores_vqa_soft_tifa for dpo|cfg=5.0 vs dpo on diversity_v3_100
    meta = {p["id"]: p for p in load_prompts("diversity_v3_100")}
    sc_cfg5 = load_scores("sdxl", "dpo|cfg=5.0", "diversity_v3_100", "vqa_soft_tifa")
    sc_base = load_scores("sdxl", "base|cfg=5.0", "diversity_v3_100", "vqa_soft_tifa")
    ids = sorted(meta.keys())
    acc_cfg5_16 = np.mean([bool(sc_cfg5[(pid, j)]["correct"]) for pid in ids for j in range(16)])
    acc_cfg5_8 = np.mean([bool(sc_cfg5[(pid, j)]["correct"]) for pid in ids for j in range(8)])
    acc_base_16 = np.mean([bool(sc_base[(pid, j)]["correct"]) for pid in ids for j in range(16)])

    # Check if MI used different ids or threshold or seeds
    d = dict(
        sdxl_dpo_cfg5_j0_15_acc=float(acc_cfg5_16),
        sdxl_dpo_cfg5_j0_7_acc=float(acc_cfg5_8),
        sdxl_base_cfg5_j0_15_acc=float(acc_base_16),
        mi_single_sanity=mi["configs"]["sdxl_2base_6dpo"]["single_sanity"],
        final_paper_k8_a=fp.get("k8", fp.get("8", {})).get("a", fp.get("summary", {})),
        final_uniform_k8_a=fu.get("k8", fu.get("8", {})).get("a", fu.get("summary", {})),
    )
    print("  dpo|cfg=5.0 j0..15 acc:", f"{acc_cfg5_16*100:.3f}%")
    print("  dpo|cfg=5.0 j0..7  acc:", f"{acc_cfg5_8*100:.3f}%")
    print("  base|cfg=5.0 j0..15 acc:", f"{acc_base_16*100:.3f}%")
    print("  MI single_sanity:", d["mi_single_sanity"])
    # Check what script produced mixed_indep_proto.json
    return d


def main():
    res = {
        "s19b_aligned": part1_s19b_aligned(),
        "s21_dino64_ses": part2_s21_dino64_ses(),
        "s23_insupport_ses": part3_s23_insupport_ses(),
        "sdxl_check": part4_sdxl_check(),
    }
    with open(OUT, "w") as f:
        json.dump(res, f, indent=2)
    print(f"\nWrote {OUT}")


if __name__ == "__main__":
    main()
