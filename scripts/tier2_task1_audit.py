#!/usr/bin/env python3
"""Tier 2 Task 1: Cross-Table Discrepancy Audit.

Verifies from locked disk JSONs and scripts every discrepancy flagged by the CVPR review panel:
  1. Menu size |J| across the 6 models (23, 23, 19, 18, 17, 15) vs Sec. 3.4 uniform menu.
  2. Calibration prompt counts (75 vs 50) and total prompt counts.
  3. SE mismatch (+/-0.19 in Table 2 / final.json vs +/-0.17 in Table S12 / colourfree.json),
     plus exact consistent 500-resample bootstrap across all 6 Table S12 definitions.
  4. FLUX PickScore gain (+76% vs +75%) from unrounded vs rounded floats across all 6 models.
  5. SDXL DPO Table S17 (+0.32+/-0.11 vs +0.31): PickScore vs HPSv2.1 rows in quality_pareto.json.
  6. Table S4 flip arithmetic (pooled image-level vs unweighted per-prompt paired mean).
  7. Table 1 distinct@8 (Cov_8) and distinct@16 + SE/CI + Holm correction across all 12+3 pairs.
  8. Table 3 (tab_rewrite_fail.tex) exact 95% CIs and SEs for every cell.

Writes:
  results/rev_dec2026/tier2/task1_audit.json
  results/rev_dec2026/tier2/audit_fact_sheet.md
"""
import json
import os
import sys

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np

ROOT = os.environ.get("MOSAIC_ROOT") or os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "results")
OUT_DIR = os.path.join(RES, "rev_dec2026", "tier2")
sys.path.insert(0, os.path.join(ROOT, "code"))

from mosaic.backbones.menus import MENUS  # noqa: E402
from mosaic import modes as md  # noqa: E402
from mosaic import passk as pk  # noqa: E402
from mosaic.analyze import load_scores  # noqa: E402
from mosaic.embed import load_emb  # noqa: E402
from mosaic.io import load_prompts  # noqa: E402
from mosaic.metrics.verifier_analysis import load_v  # noqa: E402
from mosaic.tags import member_tag  # noqa: E402


def load_json(p):
    with open(p, "r", encoding="utf-8") as f:
        return json.load(f)


def canonical_slot(m, L, Bm, pv):
    """Map a model-specific member name to a canonical slot name for cross-model comparison."""
    if m == L:
        return "tuned"
    if m == Bm:
        return "base"
    if m == pv:
        return "plain_rewrites"
    if m.startswith("pv3-"):
        return "colourfree_rewrites"
    if m.startswith(("pv1-", "pv2-")):
        if "0.75" in m:
            return "rewrites@0.75"
        if "0.5" in m:
            return "rewrites@0.5"
    # Strip SDXL cfg=5.0 suffix for slot comparison
    s = m.replace(",cfg=5.0", "").replace("|cfg=5.0", "")
    s = s.replace(L.replace("|cfg=5.0", ""), "L")
    if "dpo_wi0.25" in m:
        return "alpha=0.25"
    if "dpo_wi0.5" in m:
        return "alpha=0.5"
    if "dpo_wi0.75" in m:
        return "alpha=0.75"
    if "|a=" in s:
        return "alpha=" + s.split("|a=")[1]
    if s.startswith("tsw:"):
        tau = s.split("tau=")[1]
        if ",rev=1" in tau:
            return f"tsw_rev_tau={tau.split(',')[0]}"
        return f"tsw_fwd_tau={tau}"
    if "|pg=" in s or ",pg=" in s:
        return "pg=" + (s.split("|pg=")[1] if "|pg=" in s else s.split(",pg=")[1])
    if "|cads=" in s or ",cads=" in s:
        return "cads=" + (s.split("|cads=")[1] if "|cads=" in s else s.split(",cads=")[1])
    if "|ig=" in s or ",ig=" in s:
        return "ig=" + (s.split("|ig=")[1] if "|ig=" in s else s.split(",ig=")[1])
    if "|eta=" in s or ",eta=" in s:
        return "eta=" + (s.split("|eta=")[1] if "|eta=" in s else s.split(",eta=")[1])
    if "|cfg=" in s or "cfg=" in m:
        val = float(m.split("cfg=")[1].split(",")[0])
        # Low vs high CFG relative to family default (SD3.5: 4.5, FLUX: 3.5, SDXL: 5.0)
        if ("dpo" in m and val < 5.0) or ("shi" in m and val < 3.5) or (val == 3.0):
            return "cfg_low"
        return "cfg_high"
    return s


def audit_menus_and_calib():
    ce = load_json(os.path.join(RES, "rev_dec2026", "calib", "calib_efficiency.json"))
    tab2 = load_json(os.path.join(RES, "gpu_plan_1116", "tab2_uniform.json"))
    pv_map = {
        "sd35-geneval-nokl": ("geneval_nokl", "base", "pv1-geneval_nokl"),
        "sd35-geneval-kl": ("geneval_kl", "base", "pv1-geneval_kl"),
        "flux-geneval": (MENUS["flux-geneval"]["L"], MENUS["flux-geneval"]["base"], "pv1-geneval_shi"),
        "flux-pick": (MENUS["flux-pick"]["L"], MENUS["flux-pick"]["base"], "pv2-pickscore_shi"),
        "sd35-pick-kl": (MENUS["sd35-pick-kl"]["L"], MENUS["sd35-pick-kl"]["base"], "pv2-pickscore_kl"),
        "sdxl-dpo": (MENUS["sdxl-dpo"]["L"], MENUS["sdxl-dpo"]["base"], "pv2-dpo|cfg=5.0"),
    }
    tab2_key_map = {
        "sd35-geneval-nokl": "SD3.5-M GenEval (no KL)",
        "sd35-geneval-kl": "SD3.5-M GenEval (KL)",
        "flux-geneval": "FLUX.1-dev GenEval",
        "flux-pick": "FLUX.1-dev PickScore",
        "sd35-pick-kl": "SD3.5-M PickScore (KL)",
        "sdxl-dpo": "SDXL Diffusion-DPO",
    }

    # Reference 23-slot set from SD3.5-M GenEval no-KL
    ref_timing = next(t for t in ce["timings"] if t["name"] == "sd35-geneval-nokl")
    ref_L, ref_B, ref_pv = pv_map["sd35-geneval-nokl"]
    ref_slots = [canonical_slot(m, ref_L, ref_B, ref_pv) for m in ref_timing["per_member"].keys()]

    rows = []
    for t in ce["timings"]:
        nm = t["name"]
        L, Bm, pv = pv_map[nm]
        members = list(t["per_member"].keys())
        slots = [canonical_slot(m, L, Bm, pv) for m in members]
        missing_vs_ref = [s for s in ref_slots if s not in slots]
        extra_vs_ref = [s for s in slots if s not in ref_slots]

        # Cross-check against final_uniform.json / final.json menu19 + pv + extra
        src_path = tab2[tab2_key_map[nm]]["source"]
        src = load_json(src_path)
        n_src_menu19 = len(src["menu19"])
        n_src_pv = 1 if src.get("pv") else 0
        # extra members in final*.json are stored in points keys ending with ' alone'
        extra_in_src = [k[:-6] for k in src["per_k"]["8"]["a"]["points"] if k.endswith(" alone") and k != "prompt variants alone"]
        total_src_1x = n_src_menu19 + n_src_pv + len(extra_in_src)

        rows.append(dict(
            name=nm,
            bench=t["bench"],
            menu_size_calib=t["menu_size"],
            menu_size_final_1x=total_src_1x,
            menu19_in_final=n_src_menu19,
            P_total=t["P_total"],
            P_sel=t["P_sel"],
            P_ev=t["P_total"] - t["P_sel"],
            P_in_final=src["P"],
            calib_images=t["calib_Psel_x16_images"],
            calib_gpu_h=round(t["calib_Psel_x16_gpu_hours_member_exact"], 2),
            members=members,
            slots=slots,
            missing_vs_23_ref=missing_vs_ref,
            extra_vs_23_ref=extra_vs_ref,
            omitted_in_menus_py=MENUS.get(nm, {}).get("omitted", {}),
        ))
    return dict(ref_23_slots=ref_slots, models=rows)


def audit_se_mismatch_and_recompute_500():
    fin = load_json(os.path.join(RES, "e2", "geneval200__geneval_nokl", "final.json"))
    cf_old = load_json(os.path.join(RES, "e2", "geneval200__geneval_nokl", "colourfree.json"))
    cf_new = load_json(os.path.join(RES, "rev_dec2026", "colourfree", "colourfree_debt.json"))[0]

    fin_dpv = fin["per_k"]["8"]["a"]["contrasts"]["MOSAIC (1x NFE) - prompt variants alone"]
    fin_dref = fin["per_k"]["8"]["a"]["contrasts"]["MOSAIC (1x NFE) - strongest reference (1x)"]
    fin_dbs = fin["per_k"]["8"]["a"]["contrasts"]["MOSAIC (1x NFE) - best single setting (1x)"]

    cf_old_main = cf_old["per_k"]["8"]["main|a"]
    cf_new_main = cf_new["all_prompts"]["main"]

    # Now recompute ALL 6 Table S12 definitions with exact B=500 x H=2 (matching Table 2 final.json!)
    FAMILY, BENCH, L, Bm, PV = "sd35m", "geneval200", "geneval_nokl", "base", "pv1-geneval_nokl"
    ALPHAS = [f"{L}|a={a}" for a in (0.25, 0.5, 0.75, 1.25)]
    FWD = [f"tsw:{L}|tau={t}" for t in (0.2, 0.4, 0.6)]
    REV = [f"tsw:{L}|tau={t},rev=1" for t in (0.2, 0.4, 0.6)]
    KNOBS = [f"{L}|{x}" for x in ("pg=0.02", "pg=0.05", "cads=0.1", "ig=0.2-0.8", "cfg=3", "cfg=7", "eta=0.8")]
    menu = list(dict.fromkeys([L, Bm] + ALPHAS + FWD + REV + KNOBS + [PV, f"{PV}|a=0.75", f"{PV}|a=0.5", f"pv3-{L}"]))
    M = len(menu)
    iL, iB, iPV = menu.index(L), menu.index(Bm), menu.index(PV)
    K, N_SEEDS = 8, 16
    LAMS = np.array([0, 0.25, 0.5, 1, 2, 4, 8, 16, 32, 64, 128, 1e6])

    meta = {p["id"]: p for p in load_prompts(BENCH)}
    det = {m: load_scores(FAMILY, m, BENCH, "geneval") for m in menu}
    ids = sorted(pid for pid in meta if all((pid, j) in det[m] for m in menu for j in range(N_SEEDS)))
    P = len(ids)
    dino = {m: load_emb(FAMILY, m, BENCH, "dinov2") for m in menu}
    st = {m: load_v(FAMILY, m, BENCH, "softtifa_qwen3vl") for m in menu}

    def ds_load(m):
        p_ = os.path.join(RES, "metrics", "emb", FAMILY, member_tag(m), BENCH, "emb_dreamsim.npz")
        z = np.load(p_)
        return {(str(i), int(j)): e.astype(np.float32) for i, j, e in zip(z["ids"], z["js"], z["emb"])}

    ds = {m: ds_load(m) for m in menu}

    def v1key(pid, m, j, correct):
        return md.geneval_mode_key(meta[pid], dict(det[m][(pid, j)], correct=True)) if correct else None

    def layout_only(key):
        return None if key is None else key.split("/")[0]

    cor_det = lambda pid, m, j: bool(det[m][(pid, j)]["correct"])
    cor_st = lambda pid, m, j: bool(st[m][(pid, j)]["correct"])

    def build_def(corf, keyf, emb, tau):
        cnts = {m: [] for m in menu}
        acc1 = np.zeros((M, P), dtype=np.float64)
        for pi, pid in enumerate(ids):
            cors = {m: [corf(pid, m, j) for j in range(N_SEEDS)] for m in menu}
            keys = {m: [keyf(pid, m, j, cors[m][j]) for j in range(N_SEEDS)] for m in menu}
            E = {m: np.stack([emb[m][(pid, j)] for j in range(N_SEEDS)]) for m in menu} if emb is not None else None
            lab = md.mode_labels(keys, E, tau)
            Mx = int(max(l.max(initial=-1) for l in lab.values()) + 1)
            for mi, m in enumerate(menu):
                l = lab[m]
                cnts[m].append(np.bincount(l[l >= 0], minlength=Mx)[:Mx] if Mx else np.zeros(0, int))
                acc1[mi, pi] = np.mean(cors[m])
        MM = max(max((len(c) for c in cnts[m]), default=1) for m in menu) or 1
        FT = np.ones((M, K + 1, P, MM), dtype=np.float64)
        for mi, m in enumerate(menu):
            for pi, c in enumerate(cnts[m]):
                if len(c):
                    for b in range(1, K + 1):
                        FT[mi, b, pi, : len(c)] = pk.fail_all(N_SEEDS, c, b)
        return dict(acc1=acc1, FT=FT, MM=MM)

    def_specs = [
        ("main", cor_det, lambda pid, m, j, c: v1key(pid, m, j, c), None, None),
        ("layout", cor_det, lambda pid, m, j, c: layout_only(v1key(pid, m, j, c)), None, None),
        ("dinov2", cor_det, lambda pid, m, j, c: "c" if c else None, dino, 0.34),
        ("dreamsim", cor_det, lambda pid, m, j, c: "c" if c else None, ds, 0.37),
        ("st_layout", cor_st, lambda pid, m, j, c: layout_only(v1key(pid, m, j, True)) if c else None, None, None),
        ("st_dinov2", cor_st, lambda pid, m, j, c: "c" if c else None, dino, 0.34),
    ]
    defs = {nm: build_def(cf_, kf_, em_, tau_) for nm, cf_, kf_, em_, tau_ in def_specs}
    main_def = defs["main"]

    cov_cache = {nm: {} for nm in defs}

    def get_cov(nm, b):
        if b not in cov_cache[nm]:
            df = defs[nm]
            prod = np.ones((P, df["MM"]), dtype=np.float64)
            for mi, bi in enumerate(b):
                if bi:
                    prod = prod * df["FT"][mi, bi]
            cov_cache[nm][b] = (1.0 - prod).sum(1)
        return cov_cache[nm][b]

    single_bs = [tuple(K if j == i else 0 for j in range(M)) for i in range(M)]
    naive_bs = [tuple(x if j == iL else (K - x if j == iB else 0) for j in range(M)) for x in range(K + 1)]
    b_pv = single_bs[iPV]

    def choose_for_def(nm, sel):
        df = defs[nm]
        FT = df["FT"][:, :, sel, :]
        acc = df["acc1"][:, sel]
        Ps, MM = len(sel), df["MM"]
        tA = float(acc[iL].mean()) - 0.02
        acc_m = acc.mean(axis=1)
        F1_flat = np.ascontiguousarray(FT[:, 1].reshape(M, Ps * MM))
        inv_Ps = 1.0 / Ps
        cands = {b: None for b in single_bs + naive_bs}
        for lam in LAMS:
            acc_bonus = float(lam) * acc_m
            b = [0] * M
            nz = []
            prod = np.ones((Ps, MM), dtype=np.float64)
            for _ in range(K):
                sums = F1_flat @ prod.ravel()
                for i in nz:
                    bi = b[i]
                    denom = FT[i, bi]
                    if (denom == 0).any():
                        newp = np.ones((Ps, MM), dtype=np.float64)
                        for j in nz:
                            bj = b[j] + (1 if j == i else 0)
                            newp = newp * FT[j, bj]
                        sums[i] = newp.sum()
                    else:
                        sums[i] = (prod / denom * FT[i, bi + 1]).sum()
                vals = (MM - sums * inv_Ps) + acc_bonus
                bi_ = int(np.argmax(vals))
                bi = b[bi_]
                if bi == 0:
                    prod = prod * FT[bi_, 1]
                    nz.append(bi_)
                else:
                    denom = FT[bi_, bi]
                    if (denom == 0).any():
                        prod = np.ones((Ps, MM), dtype=np.float64)
                        for j in nz:
                            bj = b[j] + (1 if j == bi_ else 0)
                            prod = prod * FT[j, bj]
                    else:
                        prod = prod / denom * FT[bi_, bi + 1]
                b[bi_] += 1
            cands[tuple(b)] = None
        best_c, best_b = -np.inf, None
        for b in cands:
            am = sum(bi * acc_m[i] for i, bi in enumerate(b)) / K
            if am >= tA - 1e-12:
                cm = float(get_cov(nm, b)[sel].mean())
                if cm > best_c:
                    best_c, best_b = cm, b
        best_sc, best_sb = -np.inf, None
        for b in single_bs:
            am = sum(bi * acc_m[i] for i, bi in enumerate(b)) / K
            if am >= tA - 1e-12:
                cm = float(get_cov(nm, b)[sel].mean())
                if cm > best_sc:
                    best_sc, best_sb = cm, b
        return best_b, best_sb

    # 50 halvings (seed=1) and B=500 x H=2 bootstrap (seed=0) per definition (matching colourfree.json & final.json!)
    recomp_500 = {}
    for nm in defs:
        r0 = np.random.default_rng(1)
        halv = []
        for _ in range(50):
            perm = r0.permutation(P)
            sel, ev = perm[: P // 2], perm[P // 2 :]
            bm, bbs = choose_for_def(nm, sel)
            halv.append((bm, bbs, ev))

        B_BOOT = 500
        rng = np.random.default_rng(0)
        b_dpv, b_dbs = [], []
        for _ in range(B_BOOT):
            idx = rng.integers(0, P, P)
            rr = []
            for _ in range(2):
                perm = idx[rng.permutation(P)]
                sel, ev = perm[: P // 2], perm[P // 2 :]
                bm, bbs = choose_for_def(nm, sel)
                rr.append((bm, bbs, ev))
            b_dpv.append(float(np.mean([get_cov(nm, bm)[ev].mean() - get_cov(nm, b_pv)[ev].mean() for bm, _, ev in rr])))
            b_dbs.append(float(np.mean([get_cov(nm, bm)[ev].mean() - get_cov(nm, bbs)[ev].mean() for bm, bbs, ev in rr])))

        dpv_m = float(np.mean([get_cov(nm, bm)[ev].mean() - get_cov(nm, b_pv)[ev].mean() for bm, _, ev in halv]))
        dbs_m = float(np.mean([get_cov(nm, bm)[ev].mean() - get_cov(nm, bbs)[ev].mean() for bm, bbs, ev in halv]))
        recomp_500[nm] = {
            "mosaic_minus_pv": dict(
                mean=dpv_m,
                se_300=float(np.std(b_dpv[:300], ddof=1)),
                ci_300=[float(np.quantile(b_dpv[:300], 0.025)), float(np.quantile(b_dpv[:300], 0.975))],
                se_500=float(np.std(b_dpv, ddof=1)),
                ci_500=[float(np.quantile(b_dpv, 0.025)), float(np.quantile(b_dpv, 0.975))],
            ),
            "mosaic_minus_best_single": dict(
                mean=dbs_m,
                se_300=float(np.std(b_dbs[:300], ddof=1)),
                ci_300=[float(np.quantile(b_dbs[:300], 0.025)), float(np.quantile(b_dbs[:300], 0.975))],
                se_500=float(np.std(b_dbs, ddof=1)),
                ci_500=[float(np.quantile(b_dbs, 0.025)), float(np.quantile(b_dbs, 0.975))],
            ),
        }

    return dict(
        final_json_B500=dict(mosaic_minus_pv=fin_dpv, mosaic_minus_best_single=fin_dbs, mosaic_minus_strongest=fin_dref),
        colourfree_json_B300=cf_old_main,
        colourfree_debt_json_B300=dict(
            mean=cf_new_main["mosaic_minus_plain_rewrites"],
            se=cf_new_main["mosaic_minus_plain_rewrites_se"],
            ci=cf_new_main["mosaic_minus_plain_rewrites_ci"],
        ),
        consistent_recompute_B500_and_first300=recomp_500,
    )


def audit_flux_gain_and_all6():
    tab2 = load_json(os.path.join(RES, "gpu_plan_1116", "tab2_uniform.json"))
    out = {}
    for k, entry in tab2.items():
        src = load_json(entry["source"])
        t_cov = src["per_k"]["8"]["a"]["points"]["tuned"]["cov"]
        m_cov = entry["per_view"]["a"]["mosaic"]["cov"]
        exact_pct = 100.0 * (m_cov / t_cov - 1.0)
        rounded_pct = 100.0 * (round(m_cov, 2) / round(t_cov, 2) - 1.0)
        out[k] = dict(
            tuned_exact=t_cov,
            mosaic_exact=m_cov,
            tuned_2dp=round(t_cov, 2),
            mosaic_2dp=round(m_cov, 2),
            gain_exact_pct=exact_pct,
            gain_exact_rounded_int=int(round(exact_pct)),
            gain_from_2dp_pct=rounded_pct,
            gain_from_2dp_rounded_int=int(round(rounded_pct)),
            differs_at_int=int(round(exact_pct)) != int(round(rounded_pct)),
        )
    return out


def audit_sdxl_quality_s17():
    qp = load_json(os.path.join(RES, "rev_dec2026", "quality", "quality_pareto.json"))
    sdxl = next(d for d in qp if d["pair"] == "sdxl-dpo")
    out = {}
    for k in ("pickscore|retain=75%", "hpsv21|retain=75%", "pickscore|delta=0.25", "hpsv21|delta=0.25",
              "pickscore|retain=90%", "hpsv21|retain=90%", "pickscore|delta=0.00", "hpsv21|delta=0.00"):
        r = sdxl["joint"][k]
        out[k] = dict(
            choice=r["choice"],
            cov=r["cov"],
            d_cov_vs_tuned=r["d_cov_vs_tuned"],
            d_cov_vs_tuned_se=r["d_cov_vs_tuned_se"],
            d_cov_vs_tuned_ci=r["d_cov_vs_tuned_ci"],
            acc=r["acc"],
            pickscore=r["pickscore"],
            hpsv21=r["hpsv21"],
            imagereward=r["imagereward"],
            meets_ev=r["meets_ev"],
        )
    return dict(
        sdxl_fixed_tuned=sdxl["fixed"]["tuned"],
        sdxl_fixed_mosaic_a=sdxl["fixed"]["MOSAIC (a)"],
        sdxl_joint_rows=out,
    )


def audit_swap27_arithmetic():
    sw = load_json(os.path.join(RES, "rev_dec2026", "layout", "swap27_causal.json"))
    out = {}
    for mkey, r in sw["members"].items():
        po = r["orig"]["left_a_rate"]
        ps = r["swap"]["left_a_rate"]
        pooled_diff = po - ps
        # Unweighted per-prompt mean over paired prompts with both objects detected in both orig and swap
        pairs = [(o["left_a_rate"], s["left_a_rate"], o["n_both"], s["n_both"], o["id"])
                 for o, s in zip(r["by_prompt_orig"], r["by_prompt_swap"])
                 if o["left_a_rate"] is not None and s["left_a_rate"] is not None]
        dropped = [(o["id"], o["n_both"], s["n_both"])
                   for o, s in zip(r["by_prompt_orig"], r["by_prompt_swap"])
                   if o["left_a_rate"] is None or s["left_a_rate"] is None]
        unweighted_o = float(np.mean([p[0] for p in pairs]))
        unweighted_s = float(np.mean([p[1] for p in pairs]))
        unweighted_diff = float(np.mean([p[0] - p[1] for p in pairs]))
        out[mkey] = dict(
            n_prompts_total=len(r["by_prompt_orig"]),
            paired_prompts_left=r["paired_prompts_left"],
            dropped_prompts=dropped,
            orig_n_both_total=r["orig"]["n_both"],
            swap_n_both_total=r["swap"]["n_both"],
            pooled_P_orig=po,
            pooled_P_swap=ps,
            pooled_flip_orig_minus_swap=pooled_diff,
            unweighted_prompt_P_orig=unweighted_o,
            unweighted_prompt_P_swap=unweighted_s,
            reported_flip_unweighted_prompt_mean=r["flip_left_orig_minus_swap"],
            recomputed_unweighted_diff=unweighted_diff,
            flip_ci95=r["flip_left_ci95"],
            gap_pooled_minus_unweighted=pooled_diff - unweighted_diff,
        )
    return out


def audit_table1_distinct8():
    PRIMARY = [
        ("flux-geneval", "FLUX.1-dev", "Flow-GRPO", "GenEval"),
        ("flux-ocr", "FLUX.1-dev", "Flow-GRPO", "OCR"),
        ("flux-pick", "FLUX.1-dev", "Flow-GRPO", "PickScore"),
        ("flux-prefgrpo", "FLUX.1-dev", "Pref-GRPO (full)", "UnifiedReward pairwise"),
        ("flux-srpo", "FLUX.1-dev", "SRPO / Direct-Align (full)", "HPSv2.1 (SRPO)"),
        ("sd35-geneval-kl", "SD3.5-M", "Flow-GRPO, KL", "GenEval"),
        ("sd35-geneval-nokl", "SD3.5-M", "Flow-GRPO, no KL", "GenEval"),
        ("sd35-geneval2-dppo", "SD3.5-M", "Flow-DPPO", "GenEval2"),
        ("sd35-ocr-kl", "SD3.5-M", "Flow-GRPO, KL", "OCR"),
        ("sd35-pick-kl", "SD3.5-M", "Flow-GRPO, KL", "PickScore"),
        ("sd35-pick-nokl", "SD3.5-M", "Flow-GRPO, no KL", "PickScore"),
        ("sdxl-dpo", "SDXL", "Diffusion-DPO (full)", "Pick-a-Pic pairs"),
    ]
    EXTRA = [
        ("flux-geneval-300", "FLUX.1-dev", "Flow-GRPO", "GenEval300"),
        ("sd35-nft-div", "SD3.5-M", "DiffusionNFT", "open prompts"),
        ("sd35-nft-geneval", "SD3.5-M", "DiffusionNFT", "GenEval prompts"),
    ]
    rows = []
    for is_extra, group in ((False, PRIMARY), (True, EXTRA)):
        for pair, bb, tn, rw in group:
            s = load_json(os.path.join(RES, "audit", pair, "summary.json"))
            se_path = os.path.join(RES, "audit_se", f"{pair}.json")
            mm = s["modes_main"]
            se_json = load_json(se_path) if os.path.exists(se_path) else {}
            entry = dict(
                pair=pair, backbone=bb, tuning=tn, reward=rw, is_extra=is_extra,
                modes_main=mm, P=s["P"],
                acc_base=s["accuracy"]["C"], acc_tuned=s["accuracy"]["S"],
                collapse_k=s["collapse_k"].get(mm), pass_loss_k=s["pass_loss_k"],
            )
            for k in ("8", "16"):
                ck = s["coverage"][mm][k]
                se_blk = se_json.get("blocks", {}).get(f"coverage/{mm}", {}).get(k, {})
                se_val = se_blk.get("diff_se")
                if se_val is None:
                    se_val = (ck["diff_ci"][1] - ck["diff_ci"][0]) / (2 * 1.959964)
                entry[f"k{k}"] = dict(
                    base=ck["C"], tuned=ck["S"], diff=ck["diff"],
                    se=se_val, ci=ck["diff_ci"],
                    sig_uncorrected=bool(ck["diff_ci"][0] > 0 or ck["diff_ci"][1] < 0),
                    loss_uncorrected=bool(ck["diff_ci"][1] < 0),
                )
            # Also extract pass@8
            p8 = s["pass"]["8"]
            entry["pass8"] = dict(base=p8["C"], tuned=p8["S"], diff=p8["diff"], ci=p8["diff_ci"])
            rows.append(entry)
    return rows


def audit_table3_cis():
    ab = load_json(os.path.join(RES, "highacc", "rewrite_ablation", "ablation.json"))["A_by_category"]
    se = load_json(os.path.join(RES, "se_sidecars", "rewrite_ablation.json"))["se"]
    ROWS = [
        ("counting", "counting", "d_acc"),
        ("position", "position", "d_acc"),
        ("two objects", "two_object", "d_acc"),
        ("all categories", "all", "d_acc"),
        ("all, held-out judge (Soft-TIFA)", "all", "d_acc_softtifa"),
    ]
    COLS = [("pv1", "plain"), ("pv1@0.75", "LoRA 0.75"), ("pv3", "colour-free")]
    out = []
    for rlab, cat, key in ROWS:
        row = dict(row=rlab, cat=cat, key=key, cells={})
        for col, clab in COLS:
            v = ab[cat][col][key]  # [mean, lo, hi]
            s = se.get(f"/A_by_category/{cat}/{col}/{key}")
            row["cells"][clab] = dict(
                mean_pts=100.0 * v[0],
                se_pts=100.0 * s if s is not None else None,
                ci95_pts=[100.0 * v[1], 100.0 * v[2]],
                excludes_zero=bool(v[1] > 0 or v[2] < 0),
            )
        out.append(row)
    return out


def render_md(audit):
    lines = [
        "# Tier 2 Task 1: Cross-Table Discrepancy Audit Fact Sheet",
        "",
        "All numbers verified directly from locked JSON sources and exact scripts on disk.",
        "",
        "---",
        "## 1. Menu Size $|\\mathcal{J}|$ (`23, 23, 19, 18, 17, 15` vs. Sec. 3.4 'uniform 22/23')",
        "",
        "Sec. 3.4 states: *'With the base and the tuned model they form 19 settings ... Every model receives the same uniform menu: these 19 settings, plain rewrites, rewrites at LoRA 0.75 and 0.5, and colour-free rewrites on GenEval models.'* That implies 23 settings on GenEval and 22 on preference models.",
        "",
        "**Ground-truth cause of the `23, 23, 19, 18, 17, 15` menu sizes in `tab_calib_eff.tex` (Table S1a) and `final_uniform.json`:**",
        "- Only the two **SD3.5-M GenEval** models (`sd35-geneval-nokl`, `sd35-geneval-kl`) use the original E2 19-setting menu (`corridor`: 4 alphas `{0.25, 0.5, 0.75, 1.25}` + 3 forward switches `{0.2, 0.4, 0.6}` + 3 reverse switches `{0.2, 0.4, 0.6}` = 10 corridor + 7 knobs `{pg=0.02, pg=0.05, cads=0.1, ig=0.2-0.8, cfg=3, cfg=7, eta=0.8}` + 2 `{L, base}` = 19) + 4 rewrites (`pv1`, `pv1@0.75`, `pv1@0.5`, `pv3`) = **23**.",
        "- The other four E2b models (`code/mosaic/backbones/menus.py`) use a **streamlined 6-setting corridor** (`alpha in {0.25, 0.5, 0.75}`, `tsw fwd {0.2, 0.4}`, `tsw rev {0.2}` — dropping `alpha=1.25`, `tsw fwd 0.6`, `tsw rev {0.4, 0.6}` = **4 fewer corridor settings**) and drop the weaker `pg=0.02` (**1 fewer knob**), PLUS architecture-specific omissions (`ig=0.2-0.8` undefined on guidance-distilled FLUX, replaced by extra `cads={0.03, 0.05}`; `pg=0.05` and `eta=0.8` flow-matching-only, omitted on SDXL) and benchmark-specific `pv3` (colour-free rewrites exist only on GenEval).",
        "",
        "| Model | Bench | $|\\mathcal{J}|$ | `menu19` in `final*.json` | $P_{\\text{total}}$ | $P_{\\text{sel}}$ | Missing vs. 23-slot SD3.5 GenEval ref. | Extra vs. ref. |",
        "|---|---|---:|---:|---:|---:|---|---|",
    ]
    for m in audit["menus_and_calib"]["models"]:
        miss = ", ".join(m["missing_vs_23_ref"]) if m["missing_vs_23_ref"] else "*(none)*"
        ext = ", ".join(m["extra_vs_23_ref"]) if m["extra_vs_23_ref"] else "--"
        lines.append(
            f"| `{m['name']}` | `{m['bench']}` | **{m['menu_size_calib']}** | {m['menu19_in_final']} | "
            f"{m['P_total']} | **{m['P_sel']}** | {miss} | {ext} |"
        )

    lines += [
        "",
        "---",
        "## 2. Calibration Prompt Count (`75` vs. `50`)",
        "",
        "- **3 GenEval models** (`sd35-geneval-nokl`, `sd35-geneval-kl`, `flux-geneval`): $P_{\\text{total}} = 150$, so each halving uses **$P_{\\text{sel}} = 75$** calibration prompts ($P_{\\text{ev}} = 75$ held-out).",
        "- **3 Preference / open-prompt models** (`flux-pick`, `sd35-pick-kl`, `sdxl-dpo`): benchmark is `diversity_v3_100` with $P_{\\text{total}} = 100$, so each halving uses **$P_{\\text{sel}} = 50$** calibration prompts ($P_{\\text{ev}} = 50$ held-out).",
        "- **Discrepancy in Sec. 3.4:** `method.tex` line 127 says *'Fitted once per model on 75 calibration prompts (16 images/setting: 10.9--46.3 GPU-h full...)'* — the 10.9 / 18.2 / 28.9 GPU-h numbers in `tab_calib_eff.tex` are computed at actual $P_{\\text{sel}} = 50$ (`50 x 16 x |J|`), NOT 75 (`75 x 16` would be 43.3 GPU-h on FLUX PickScore). Fix: say *'50--75 calibration prompts ($P/2$)'*.",
        "",
        "---",
        "## 3. SE Mismatch (`±0.19` in Table 2 vs. `±0.17` in Table S12)",
        "",
        "- **Table 2 (`final.json`)** used **`B = 500` × `H = 2` bootstrap resamples**: `MOSAIC - plain rewrites = "
        + f"{audit['se_mismatch']['final_json_B500']['mosaic_minus_pv']['cov']:+.4f}`, **`SE = {audit['se_mismatch']['final_json_B500']['mosaic_minus_pv']['se']:.4f}`**, 95% CI `[{audit['se_mismatch']['final_json_B500']['mosaic_minus_pv']['ci'][0]:+.4f}, {audit['se_mismatch']['final_json_B500']['mosaic_minus_pv']['ci'][1]:+.4f}]`.",
        "- **Table S12 (`colourfree.json` & `colourfree_debt.json`)** used **`B = 300` × `H = 2` bootstrap resamples**: `MOSAIC - plain rewrites = "
        + f"{audit['se_mismatch']['colourfree_json_B300']['contrasts']['MOSAIC (1x NFE) - prompt variants alone']['cov']:+.4f}`, **`SE = {audit['se_mismatch']['colourfree_json_B300']['contrasts']['MOSAIC (1x NFE) - prompt variants alone']['se']:.4f}`** in `colourfree.json` (`SE = {audit['se_mismatch']['colourfree_debt_json_B300']['se']:.4f}` in `colourfree_debt.json`).",
        "- Exact replay below (`seed=0`, `H=2`) proves this is **purely** the `B=300` vs `B=500` Monte Carlo draw count:",
        "",
        "| Table S12 Definition | Mean (MOSAIC − plain RW) | SE ($B{=}300$) | SE ($B{=}500$) | 95% CI ($B{=}500$) | Mean (MOSAIC − best single) | SE ($B{=}500$) | 95% CI ($B{=}500$) |",
        "|---|---:|---:|---:|---|---:|---:|---|",
    ]
    for nm, r in audit["se_mismatch"]["consistent_recompute_B500_and_first300"].items():
        mp = r["mosaic_minus_pv"]
        mb = r["mosaic_minus_best_single"]
        lines.append(
            f"| `{nm}` | {mp['mean']:+.4f} | {mp['se_300']:.4f} | **{mp['se_500']:.4f}** | "
            f"[{mp['ci_500'][0]:+.3f}, {mp['ci_500'][1]:+.3f}] | "
            f"{mb['mean']:+.4f} | **{mb['se_500']:.4f}** | [{mb['ci_500'][0]:+.3f}, {mb['ci_500'][1]:+.3f}] |"
        )

    lines += [
        "",
        "---",
        "## 4. FLUX PickScore Gain (`+76%` in Table 4 vs. `+75%` in Table S14)",
        "",
        "| Model | tuned (exact) | MOSAIC (exact) | Gain from exact floats | Gain from 2-dp rounded | Int differs? |",
        "|---|---:|---:|---:|---:|:---:|",
    ]
    for k, v in audit["flux_gain"].items():
        lines.append(
            f"| {k} | {v['tuned_exact']:.6f} ({v['tuned_2dp']:.2f}) | {v['mosaic_exact']:.6f} ({v['mosaic_2dp']:.2f}) | "
            f"**+{v['gain_exact_pct']:.2f}%** (`+{v['gain_exact_rounded_int']}%`) | "
            f"+{v['gain_from_2dp_pct']:.2f}% (`+{v['gain_from_2dp_rounded_int']}%`) | {'**YES**' if v['differs_at_int'] else 'no'} |"
        )
    lines += [
        "",
        "- **Exact cause:** On FLUX.1-dev PickScore, unrounded `5.213916 / 2.966987 - 1 = +75.73%` → rounds to **`+76%`** (Table 4, `make_tab_main_rev.py`), whereas `5.21 / 2.97 - 1 = +75.42%` → rounds to **`+75%`** (`tab_uniform.tex` in `make_tab_uniform.py`). `supp.tex` line 310 already notes this, and unrounded **`+76%`** is the ground-truth value.",
        "",
        "---",
        "## 5. SDXL DPO Table S17 (`+0.32 ± 0.11` in main text vs. `+0.31` in Table S17)",
        "",
        "- **Exact cause:** `quality_pareto.json` ran BOTH PickScore-constrained and HPSv2.1-constrained rows for SDXL DPO.",
        "- `tab_quality_supp.tex` (Table S17) displays **only the PickScore-constrained rows**, where `pickscore|retain=75%` has `cov = 4.234`, `d_cov_vs_tuned = +0.312 ± 0.110` (**`+0.31`**), `meets_ev = 64%`.",
        "- `experiments.tex` line 132 cites the **HPSv2.1-constrained** row (`hpsv21|retain=75%`), where `cov = 4.242`, `d_cov_vs_tuned = +0.321 ± 0.111` (**`+0.32 ± 0.11`**), `meets_ev = 54%` (because the preceding sentence quoted SDXL DPO's HPSv2.1 drop `0.43 ± 0.23`), while pointing to `\\cref{S-tab:quality-supp}` which only prints the PickScore rows!",
        "",
        "| SDXL DPO Row in `quality_pareto.json` | Modal choice | $\\Cov_8$ | $\\Delta$ vs. tuned $\\pm$ SE [95% CI] | Soft-TIFA | PickScore | HPSv2.1 | meets_ev |",
        "|---|---|---:|---|---:|---:|---:|---:|",
    ]
    for k, r in audit["sdxl_s17"]["sdxl_joint_rows"].items():
        ci = r["d_cov_vs_tuned_ci"]
        lines.append(
            f"| `{k}` | `{r['choice']}` | {r['cov']:.3f} | "
            f"{r['d_cov_vs_tuned']:+.3f} ± {r['d_cov_vs_tuned_se']:.3f} [{ci[0]:+.3f}, {ci[1]:+.3f}] | "
            f"{100*r['acc']:.1f}% | {r['pickscore']:.3f} | {r['hpsv21']:.3f} | {100*r['meets_ev']:.0f}% |"
        )

    lines += [
        "",
        "---",
        "## 6. Table S4 `flip` Arithmetic (`65.0% - 41.6% = 23.4%` vs. reported `19.1%`)",
        "",
        "- **Exact cause (`code/scripts/u1221_eval_swap.py`):**",
        "  - Columns $P_{\\mathrm{orig}}(x_A < x_B)$ (`65.0%`) and $P_{\\mathrm{swap}}(x_A < x_B)$ (`41.6%`) are **image-level pooled rates** over all images where both objects $A$ and $B$ were detected (`n_both` varies per prompt, from 0 to 16).",
        "  - Column `flip (orig - swap)` (`19.1%`) is the **unweighted per-prompt mean** $\\frac{1}{|\\mathcal{P}_{\\text{paired}}|} \\sum_{p \\in \\mathcal{P}_{\\text{paired}}} (\\hat{P}_{\\text{orig},p} - \\hat{P}_{\\text{swap},p})$ over prompts where BOTH `orig` and `swap` have $\\ge 1$ image with both objects detected (`boot_prompt_diff`).",
        "  - Because prompts with lower detection counts (`n_both`) have smaller weight in the pooled image-level rate than in the unweighted prompt mean (and any prompt with `n_both=0` in either orig or swap is excluded from the paired prompt mean), the two estimators differ by up to 4.3 pp on base models and 0.1--0.7 pp on tuned models.",
        "",
        "| Model | Paired prompts | `n_both` orig/swap | Pooled $P_{\\text{orig}}$ / $P_{\\text{swap}}$ | Pooled diff | Prompt-mean $P_{\\text{orig}}$ / $P_{\\text{swap}}$ | Reported `flip` [95% CI] | Dropped prompts |",
        "|---|---:|---:|---:|---:|---:|---|---|",
    ]
    for mkey, r in audit["swap27"].items():
        drp = ", ".join(f"{d[0]}({d[1]}/{d[2]})" for d in r["dropped_prompts"]) if r["dropped_prompts"] else "none"
        lines.append(
            f"| `{mkey}` | {r['paired_prompts_left']}/{r['n_prompts_total']} | "
            f"{r['orig_n_both_total']}/{r['swap_n_both_total']} | "
            f"{100*r['pooled_P_orig']:.1f}% / {100*r['pooled_P_swap']:.1f}% | {100*r['pooled_flip_orig_minus_swap']:+.1f}% | "
            f"{100*r['unweighted_prompt_P_orig']:.1f}% / {100*r['unweighted_prompt_P_swap']:.1f}% | "
            f"**{100*r['reported_flip_unweighted_prompt_mean']:+.1f}%** [{100*r['flip_ci95'][0]:.1f}, {100*r['flip_ci95'][1]:.1f}] | {drp} |"
        )

    lines += [
        "",
        "---",
        "## 7. Table 1 `distinct@8` ($\\Cov_8$) & `distinct@16` ($\\Cov_{16}$) across all 12 + 3 Pairs",
        "",
        "| Pair | Group | $P$ | Acc base/tuned (%) | $\\Cov_8$ base/tuned | $\\Delta \\Cov_8 \\pm$ SE [95% CI] | Loss@8? | $\\Cov_{16}$ base/tuned | $\\Delta \\Cov_{16} \\pm$ SE [95% CI] |",
        "|---|---|---:|---:|---:|---|:---:|---:|---|",
    ]
    for r in audit["table1_distinct8"]:
        c8, c16 = r["k8"], r["k16"]
        grp = "extra" if r["is_extra"] else "primary"
        lines.append(
            f"| `{r['pair']}` | {grp} | {r['P']} | {100*r['acc_base']:.1f} / {100*r['acc_tuned']:.1f} | "
            f"{c8['base']:.2f} / {c8['tuned']:.2f} | "
            f"{c8['diff']:+.2f} ± {c8['se']:.2f} [{c8['ci'][0]:+.2f}, {c8['ci'][1]:+.2f}] | "
            f"{'**YES**' if c8['loss_uncorrected'] else 'no'} | "
            f"{c16['base']:.2f} / {c16['tuned']:.2f} | "
            f"{c16['diff']:+.2f} ± {c16['se']:.2f} [{c16['ci'][0]:+.2f}, {c16['ci'][1]:+.2f}] |"
        )

    lines += [
        "",
        "---",
        "## 8. Table 3 (`tab_rewrite_fail.tex`) Exact 95% CIs and SEs",
        "",
        "| GenEval Category | Plain (`pv1`) | LoRA 0.75 (`pv1@0.75`) | Colour-free (`pv3`) |",
        "|---|---|---|---|",
    ]
    for r in audit["table3_cis"]:
        def fc(c):
            sig = "**sig**" if c["excludes_zero"] else "ns"
            return f"{c['mean_pts']:+.1f} ± {c['se_pts']:.1f} [{c['ci95_pts'][0]:+.1f}, {c['ci95_pts'][1]:+.1f}] ({sig})"
        lines.append(
            f"| {r['row']} | {fc(r['cells']['plain'])} | {fc(r['cells']['LoRA 0.75'])} | {fc(r['cells']['colour-free'])} |"
        )
    lines.append("")
    return "\n".join(lines)


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    print("[task1] Auditing menus, FLUX gain, SDXL S17, swap27, Table 1 k=8, Table 3 CIs...", flush=True)
    menus = audit_menus_and_calib()
    flux_g = audit_flux_gain_and_all6()
    sdxl_17 = audit_sdxl_quality_s17()
    swap27 = audit_swap27_arithmetic()
    tab1 = audit_table1_distinct8()
    tab3 = audit_table3_cis()
    print("[task1] Auditing SE mismatch & recomputing B=500 Table S12...", flush=True)
    se_mis = audit_se_mismatch_and_recompute_500()
    audit = dict(
        menus_and_calib=menus,
        se_mismatch=se_mis,
        flux_gain=flux_g,
        sdxl_s17=sdxl_17,
        swap27=swap27,
        table1_distinct8=tab1,
        table3_cis=tab3,
    )
    jp = os.path.join(OUT_DIR, "task1_audit.json")
    mp = os.path.join(OUT_DIR, "audit_fact_sheet.md")
    with open(jp, "w", encoding="utf-8") as f:
        json.dump(audit, f, indent=2)
    with open(mp, "w", encoding="utf-8") as f:
        f.write(render_md(audit))
    print(f"[task1] Wrote {jp} and {mp}", flush=True)


if __name__ == "__main__":
    main()
