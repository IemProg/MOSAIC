"""Task 1B: Exact Wall-Clock / GPU-Hour Accounting & Calibration Sample-Efficiency.

Part 1 — Wall-clock & GPU-hours:
  Reads `sec` fields from `index/*.jsonl` across all uniform-menu members of all 6 models:
    sd35-geneval-nokl, sd35-geneval-kl, flux-geneval, flux-pick, sd35-pick-kl, sdxl-dpo.
  Deduplicates by (id, j) keeping last. Reports per-member and model-level mean/median/IQR
  per-image seconds, plus exact GPU-hours for:
    - Full 75-prompt x 16-seed calibration per model (normalized to 75x16 AND actual P_sel x 16),
    - Test-time 1x MOSAIC grid (8 images + 1 LLM call where applicable),
    - Best-of-N (N=16, 32, 64), rejection sampling (~1.7x = 13.6 images), rewrites+novelty (2x = 16 images).
  Notes LLM rewriter runtime explicitly (inferred from sequential mtimes in logs/cv-b-pvablate-smoke-1089260.out).

Part 2 — Calibration-budget sweep & 2-stage successive halving:
  Models: sd35-geneval-nokl, sd35-geneval-kl, flux-pick, sdxl-dpo (uniform menu, k=8,
  tuned-accuracy target = tuned_acc - 2 pts, 50 halvings, ALWAYS evaluated on held-out half with FULL 16 seeds).
  - Sweeps P_cal in {10, 20, 35, 50, 75} (capped at selection-half size) and n_cal in {4, 8, 16}.
    Note: when n_cal < k (i.e. n_cal = 4 < 8), uses the multinomial plug-in fail probability (1 - c/n_cal)^b;
    for n_cal >= 8 uses exact unbiased hypergeometric pk.fail_all(n_cal, c, b).
  - 2-stage successive halving:
    - Variant A: Stage 1 (P1=25, n1=4) all settings -> keep top 5 by Cov_8 among those near accuracy target
      (>= tuned_acc_s1 - 0.05; falling back to top by Cov_8 if fewer than 5 qualify) + always keep base & tuned
      -> Stage 2 evaluates only those 7 settings to (P2=min(75, P_sel), n2=16).
    - Variant B: Same Stage 1 -> Stage 2 evaluates those 7 settings to (P2=min(50, P_sel), n2=8).
  - Records held-out Cov_8, grid acc (%), % agreement with full-calibration modal choice,
    and total calibration images / estimated GPU-hours.
"""
import glob
import json
import os
import sys
from collections import Counter

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))

from mosaic import modes as md  # noqa: E402
from mosaic import passk as pk  # noqa: E402
from mosaic.analyze import load_scores  # noqa: E402
from mosaic.backbones import vlm_attrs as va  # noqa: E402
from mosaic.backbones.menus import MENUS  # noqa: E402
from mosaic.io import load_prompts, read_jsonl  # noqa: E402
from mosaic.paths import RESULTS, run_dir  # noqa: E402
from mosaic.tags import member_tag  # noqa: E402

OUT_DIR = os.path.join(RESULTS, "rev_dec2026", "calib")
N_FULL = 16
K = 8
N_HALVINGS = 50
ACC_TOL = 0.02
LAMS = np.array([0, 0.25, 0.5, 1, 2, 4, 8, 16, 32, 64, 128, 1e6])
P_SWEEP = [10, 20, 35, 50, 75]
N_SWEEP = [4, 8, 16]


def sd35_geneval_members(L, extras):
    ALPHAS = [f"{L}|a={a}" for a in (0.25, 0.5, 0.75, 1.25)]
    FWD = [f"tsw:{L}|tau={t}" for t in (0.2, 0.4, 0.6)]
    REV = [f"tsw:{L}|tau={t},rev=1" for t in (0.2, 0.4, 0.6)]
    KNOBS = [f"{L}|{x}" for x in ("pg=0.02", "pg=0.05", "cads=0.1", "ig=0.2-0.8", "cfg=3", "cfg=7", "eta=0.8")]
    return list(dict.fromkeys([L, "base"] + ALPHAS + FWD + REV + KNOBS + extras))


ALL_MODELS = [
    dict(
        name="sd35-geneval-nokl",
        family="sd35m",
        bench="geneval200",
        score="geneval",
        L="geneval_nokl",
        Bm="base",
        pv="pv1-geneval_nokl",
        menu=sd35_geneval_members("geneval_nokl", ["pv1-geneval_nokl", "pv1-geneval_nokl|a=0.75", "pv1-geneval_nokl|a=0.5", "pv3-geneval_nokl"]),
        eval_calib=True,
    ),
    dict(
        name="sd35-geneval-kl",
        family="sd35m",
        bench="geneval200",
        score="geneval",
        L="geneval_kl",
        Bm="base",
        pv="pv1-geneval_kl",
        menu=sd35_geneval_members("geneval_kl", ["pv1-geneval_kl", "pv1-geneval_kl|a=0.75", "pv1-geneval_kl|a=0.5", "pv3-geneval_kl"]),
        eval_calib=True,
    ),
    dict(
        name="flux-geneval",
        family="flux",
        bench="geneval150_e2",
        score="geneval",
        L=MENUS["flux-geneval"]["L"],
        Bm=MENUS["flux-geneval"]["base"],
        pv="pv1-geneval_shi",
        menu=list(dict.fromkeys([MENUS["flux-geneval"]["L"], MENUS["flux-geneval"]["base"]] + MENUS["flux-geneval"]["corridor"] + MENUS["flux-geneval"]["knobs"] + ["pv1-geneval_shi", "pv1-geneval_shi|a=0.75", "pv1-geneval_shi|a=0.5", "pv3-geneval_shi"])),
        eval_calib=False,
    ),
    dict(
        name="flux-pick",
        family="flux",
        bench="diversity_v3_100",
        score="vqa_soft_tifa",
        L=MENUS["flux-pick"]["L"],
        Bm=MENUS["flux-pick"]["base"],
        pv="pv2-pickscore_shi",
        menu=list(dict.fromkeys([MENUS["flux-pick"]["L"], MENUS["flux-pick"]["base"]] + MENUS["flux-pick"]["corridor"] + MENUS["flux-pick"]["knobs"] + ["pv2-pickscore_shi", "pv2-pickscore_shi|a=0.75", "pv2-pickscore_shi|a=0.5"])),
        eval_calib=True,
    ),
    dict(
        name="sd35-pick-kl",
        family="sd35m",
        bench="diversity_v3_100",
        score="vqa_soft_tifa",
        L=MENUS["sd35-pick-kl"]["L"],
        Bm=MENUS["sd35-pick-kl"]["base"],
        pv="pv2-pickscore_kl",
        menu=list(dict.fromkeys([MENUS["sd35-pick-kl"]["L"], MENUS["sd35-pick-kl"]["base"]] + MENUS["sd35-pick-kl"]["corridor"] + MENUS["sd35-pick-kl"]["knobs"] + ["pv2-pickscore_kl", "pv2-pickscore_kl|a=0.75", "pv2-pickscore_kl|a=0.5"])),
        eval_calib=False,
    ),
    dict(
        name="sdxl-dpo",
        family="sdxl",
        bench="diversity_v3_100",
        score="vqa_soft_tifa",
        L=MENUS["sdxl-dpo"]["L"],
        Bm=MENUS["sdxl-dpo"]["base"],
        pv="pv2-dpo|cfg=5.0",
        menu=list(dict.fromkeys([MENUS["sdxl-dpo"]["L"], MENUS["sdxl-dpo"]["base"]] + MENUS["sdxl-dpo"]["corridor"] + MENUS["sdxl-dpo"]["knobs"] + ["pv2-dpo|cfg=5.0", "pv2-dpo_wi0.75|cfg=5.0", "pv2-dpo_wi0.5|cfg=5.0"])),
        eval_calib=True,
    ),
]


def infer_llm_rewriter_timing():
    """Estimate Qwen2.5-7B-Instruct rewriter seconds/prompt from sequential job outputs.

    Explicit per-prompt timing was not logged; logs/cv-b-pvablate-smoke-1089260.out ran
    v4s (150 prompts) -> v4v (150 prompts) -> v4c (99 prompts) sequentially on 1x NVIDIA A40.
    """
    vp = os.path.join(RESULTS, "highacc", "variants")
    files = {k: os.path.join(vp, f"{k}.jsonl") for k in ("v4s", "v4v", "v4c")}
    if all(os.path.exists(p) for p in files.values()):
        t_s = os.path.getmtime(files["v4s"])
        t_v = os.path.getmtime(files["v4v"])
        t_c = os.path.getmtime(files["v4c"])
        n_v = sum(1 for _ in open(files["v4v"]))
        n_c = sum(1 for _ in open(files["v4c"]))
        dt_v = t_v - t_s
        dt_c = t_c - t_v
        if dt_v > 0 and dt_c > 0:
            return dict(
                source="inferred from sequential mtimes of v4s->v4v->v4c in logs/cv-b-pvablate-smoke-1089260.out (1x NVIDIA A40, incl. model load)",
                exact=False,
                v4v_prompts=n_v,
                v4v_sec_total=float(dt_v),
                v4v_sec_per_prompt=float(dt_v / n_v),
                v4c_prompts=n_c,
                v4c_sec_total=float(dt_c),
                v4c_sec_per_prompt=float(dt_c / n_c),
                estimated_sec_per_prompt=float((dt_v + dt_c) / (n_v + n_c)),
            )
    return dict(source="unavailable", exact=False, estimated_sec_per_prompt=None)


def timing_accounting(cfg, llm_info):
    fam, bench = cfg["family"], cfg["bench"]
    per_member = {}
    all_secs = []
    fresh_secs = []
    for m in cfg["menu"]:
        idx_dir = os.path.join(run_dir(fam, member_tag(m), bench), "index")
        files = sorted(glob.glob(os.path.join(idx_dir, "*.jsonl")))
        recs = {}
        for fp in files:
            for r in read_jsonl(fp):
                recs[(str(r["id"]), int(r["j"]))] = r
        secs = np.array([float(r["sec"]) for r in recs.values() if r.get("sec") is not None and float(r["sec"]) > 0], dtype=float)
        fsecs = np.array([float(r["sec"]) for r in recs.values() if r.get("sec") is not None and float(r["sec"]) > 0 and not r.get("reused_from")], dtype=float)
        all_secs.append(secs)
        if len(fsecs):
            fresh_secs.append(fsecs)
        per_member[m] = dict(
            n_images=int(len(recs)),
            n_sec_valid=int(len(secs)),
            n_fresh=int(len(fsecs)),
            n_reused=int(len(recs) - len(fsecs)),
            mean_sec=float(secs.mean()) if len(secs) else None,
            median_sec=float(np.median(secs)) if len(secs) else None,
            p25_sec=float(np.quantile(secs, 0.25)) if len(secs) else None,
            p75_sec=float(np.quantile(secs, 0.75)) if len(secs) else None,
        )

    pooled = np.concatenate(all_secs) if all_secs else np.zeros(0)
    mean_sec = float(pooled.mean())
    median_sec = float(np.median(pooled))
    p25_sec = float(np.quantile(pooled, 0.25))
    p75_sec = float(np.quantile(pooled, 0.75))
    M = len(cfg["menu"])
    P_total = 150 if "geneval" in bench else 100
    P_sel = P_total // 2

    # Member-specific mean sum for full calibration (accounts for slower members like pg=0.05!)
    sum_member_mean_sec = float(sum(per_member[m]["mean_sec"] for m in cfg["menu"]))
    tuned_sec = per_member[cfg["L"]]["mean_sec"]
    llm_sec = llm_info["estimated_sec_per_prompt"] or 0.0

    def hrs(n_img, s_per_img=mean_sec):
        return float(n_img * s_per_img / 3600.0)

    return dict(
        name=cfg["name"],
        family=fam,
        bench=bench,
        menu_size=M,
        P_total=P_total,
        P_sel=P_sel,
        pooled_mean_sec=mean_sec,
        pooled_median_sec=median_sec,
        pooled_p25_sec=p25_sec,
        pooled_p75_sec=p75_sec,
        tuned_mean_sec=tuned_sec,
        mean_across_members_sec=float(sum_member_mean_sec / M),
        calib_75x16_images=75 * 16 * M,
        calib_75x16_gpu_hours_pooled=hrs(75 * 16 * M, mean_sec),
        calib_75x16_gpu_hours_member_exact=float(75 * 16 * sum_member_mean_sec / 3600.0),
        calib_Psel_x16_images=P_sel * 16 * M,
        calib_Psel_x16_gpu_hours_member_exact=float(P_sel * 16 * sum_member_mean_sec / 3600.0),
        test_time_sec=dict(
            mosaic_1x_8img_no_llm=float(8 * tuned_sec),
            mosaic_1x_8img_plus_1llm=float(8 * tuned_sec + llm_sec),
            best_of_16=float(16 * tuned_sec),
            best_of_32=float(32 * tuned_sec),
            best_of_64=float(64 * tuned_sec),
            rejection_sampling_1p7x=float(1.7 * 8 * tuned_sec),
            rewrites_novelty_2x_plus_1llm=float(16 * tuned_sec + llm_sec),
        ),
        test_time_gpu_hours_1000_prompts=dict(
            mosaic_1x_8img_plus_1llm=float(1000 * (8 * tuned_sec + llm_sec) / 3600.0),
            best_of_16=float(1000 * 16 * tuned_sec / 3600.0),
            best_of_32=float(1000 * 32 * tuned_sec / 3600.0),
            best_of_64=float(1000 * 64 * tuned_sec / 3600.0),
            rejection_sampling_1p7x=float(1000 * 1.7 * 8 * tuned_sec / 3600.0),
            rewrites_novelty_2x_plus_1llm=float(1000 * (16 * tuned_sec + llm_sec) / 3600.0),
        ),
        per_member=per_member,
    )


def load_calib_data(cfg):
    fam, bench, L, Bm, score = cfg["family"], cfg["bench"], cfg["L"], cfg["Bm"], cfg["score"]
    menu = cfg["menu"]
    meta = {p["id"]: p for p in load_prompts(bench)}
    sc = {m: load_scores(fam, m, bench, score) for m in menu}
    is_vlm = score == "vqa_soft_tifa"
    attr = {}
    if is_vlm:
        for m in menu:
            ap_ = os.path.join(run_dir(fam, member_tag(m), bench), "scores_vlmattr.jsonl")
            attr[m] = {(r["id"], r["j"]): r for r in read_jsonl(ap_)} if os.path.exists(ap_) else {}

    def _complete(pid, m):
        ok = all((pid, j) in sc[m] for j in range(N_FULL))
        if is_vlm:
            ok = ok and all((pid, j) in attr[m] for j in range(N_FULL) if sc[m][(pid, j)].get("correct"))
        return ok

    ids = sorted(pid for pid in meta if all(_complete(pid, m) for m in menu))
    P = len(ids)
    M = len(menu)

    # Extract per-image integer mode labels (discrete keys are independent of subsampling!)
    # and per-image correctness arrays.
    cor_arr = np.zeros((M, P, N_FULL), dtype=bool)
    lab_arr = np.full((M, P, N_FULL), -1, dtype=np.int32)
    max_modes = 0
    for pi, pid in enumerate(ids):
        lut = {}
        for mi, m in enumerate(menu):
            for j in range(N_FULL):
                r = sc[m][(pid, j)]
                c = bool(r["correct"])
                cor_arr[mi, pi, j] = c
                if is_vlm:
                    key = va.mode_key(attr[m][(pid, j)], va.ATTRS_MAIN) if c else None
                else:
                    key = md.geneval_mode_key(meta[pid], r)
                if key is not None:
                    lab_arr[mi, pi, j] = lut.setdefault(key, len(lut))
        max_modes = max(max_modes, len(lut))

    MM = max(max_modes, 1)

    # Full 16-seed fail_all table for exact held-out evaluation: (M, K+1, P, MM)
    full_cnts = np.zeros((M, P, MM), dtype=np.int32)
    for mi in range(M):
        for pi in range(P):
            ls = lab_arr[mi, pi]
            pos = ls[ls >= 0]
            if len(pos):
                full_cnts[mi, pi, : pos.max() + 1] = np.bincount(pos)
    full_acc1 = cor_arr.mean(axis=2)  # (M, P)
    FT_full = np.ones((M, K + 1, P, MM), dtype=np.float64)
    for mi in range(M):
        for pi in range(P):
            c = full_cnts[mi, pi]
            nz = c > 0
            if nz.any():
                c_nz = c[nz]
                for b in range(1, K + 1):
                    FT_full[mi, b, pi, nz] = pk.fail_all(N_FULL, c_nz, b)

    return dict(
        name=cfg["name"],
        L=L,
        Bm=Bm,
        pv=cfg["pv"],
        menu=menu,
        M=M,
        P=P,
        MM=MM,
        cor_arr=cor_arr,
        lab_arr=lab_arr,
        FT_full=FT_full,
        full_acc1=full_acc1,
        full_cnts=full_cnts,
    )


def build_sub_tables(data, active_idxs, sel_p, n_cal, seed_perms):
    """Build fail_all tables and acc1 using ONLY sel_p prompts and n_cal seeds per (prompt, member).

    When n_cal >= K, uses exact unbiased hypergeometric pk.fail_all(n_cal, c, b).
    When n_cal < K (e.g. n_cal = 4 < 8), uses multinomial plug-in (1 - c / n_cal)^b.
    """
    Ps = len(sel_p)
    A = len(active_idxs)
    MM = data["MM"]
    FT = np.ones((A, K + 1, Ps, MM), dtype=np.float64)
    acc = np.zeros((A, Ps), dtype=np.float64)
    use_hyper = n_cal >= K
    for ai, mi in enumerate(active_idxs):
        for si, pi in enumerate(sel_p):
            js = seed_perms[mi, pi, :n_cal]
            acc[ai, si] = data["cor_arr"][mi, pi, js].mean()
            ls = data["lab_arr"][mi, pi, js]
            pos = ls[ls >= 0]
            if len(pos):
                bc = np.bincount(pos, minlength=MM)[:MM]
                nz = bc > 0
                c_nz = bc[nz]
                if use_hyper:
                    for b in range(1, K + 1):
                        FT[ai, b, si, nz] = pk.fail_all(n_cal, c_nz, b)
                else:
                    p_nz = c_nz / float(n_cal)
                    for b in range(1, K + 1):
                        FT[ai, b, si, nz] = (1.0 - p_nz) ** b
    return FT, acc


def choose_portfolio(FT, acc, iL, iB):
    """Run greedy Lagrangian path + naive {L,B} + singletons on the active sub-menu.

    Returns best share vector (over active indices) maximizing sel-mean cov_8 s.t. sel-mean acc >= acc_L - 0.02.
    """
    A, _, Ps, MM = FT.shape
    tA = float(acc[iL].mean()) - ACC_TOL
    acc_m = acc.mean(axis=1)  # (A,)

    def eval_vec(b):
        prod = np.ones((Ps, MM), dtype=np.float64)
        a_sum = 0.0
        for i, bi in enumerate(b):
            if bi:
                prod = prod * FT[i, bi]
                a_sum += bi * acc_m[i]
        return float((1.0 - prod).sum(1).mean()), a_sum / K

    cands = {}
    for lam in LAMS:
        lk = float(lam) * K
        b = [0] * A
        prod = np.ones((Ps, MM), dtype=np.float64)
        for _ in range(K):
            best, bi_, bp = -np.inf, 0, None
            for i in range(A):
                bi = b[i]
                if bi:
                    denom = FT[i, bi]
                    if (denom == 0).any():
                        newp = np.ones((Ps, MM), dtype=np.float64)
                        for j in range(A):
                            bj = b[j] + (1 if j == i else 0)
                            if bj:
                                newp = newp * FT[j, bj]
                    else:
                        newp = prod / denom * FT[i, bi + 1]
                else:
                    newp = prod * FT[i, 1]
                val = float((1.0 - newp).sum(1).mean()) + lk * float(acc_m[i]) / K
                if val > best:
                    best, bi_, bp = val, i, newp
            b[bi_] += 1
            prod = bp
        cands[tuple(b)] = None

    for x in range(K + 1):
        b = [0] * A
        b[iL] += x
        b[iB] += K - x
        cands[tuple(b)] = None
    for i in range(A):
        b = [0] * A
        b[i] = K
        cands[tuple(b)] = None

    best_c, best_b = -np.inf, None
    for b in cands:
        cm, am = eval_vec(b)
        if am >= tA - 1e-12 and cm > best_c:
            best_c, best_b = cm, b
    return best_b


def eval_on_heldout(data, full_b, ev_p):
    FT = data["FT_full"]
    acc = data["full_acc1"]
    prod = np.ones((len(ev_p), data["MM"]), dtype=np.float64)
    a_sum = 0.0
    for mi, bi in enumerate(full_b):
        if bi:
            prod = prod * FT[mi, bi, ev_p]
            a_sum += bi * float(acc[mi, ev_p].mean())
    return float((1.0 - prod).sum(1).mean()), a_sum / K


def format_choice(menu, b, L, pv):
    def lbl(m):
        if m == L:
            return "L"
        if m == pv:
            return "pv"
        return m.replace(L, "L")

    return ", ".join(f"{lbl(m)} x{bi}" for m, bi in zip(menu, b) if bi)


def run_calib_sweep(cfg, timing):
    data = load_calib_data(cfg)
    M, P, menu, L, Bm, pv = data["M"], data["P"], data["menu"], data["L"], data["Bm"], data["pv"]
    iL, iB = menu.index(L), menu.index(Bm)
    P_sel_max = P // 2
    mean_sec = timing["mean_across_members_sec"]

    p_vals = sorted(set(min(p, P_sel_max) for p in P_SWEEP))
    all_idxs = list(range(M))

    # Fixed 50 halvings (matching analysis_final.py seed=1)
    r_halv = np.random.default_rng(1)
    r_sub = np.random.default_rng(2026)

    grid_records = {(pc, nc): [] for pc in p_vals for nc in N_SWEEP}
    sh_records = {"2stage_A": [], "2stage_B": []}
    full_records = []

    for h in range(N_HALVINGS):
        perm = r_halv.permutation(P)
        sel_full = perm[:P_sel_max]
        ev_p = perm[P_sel_max:]
        # Per-halving deterministic seed permutations for subsampling n_cal < 16
        seed_perms = np.argsort(r_sub.random((M, P, N_FULL)), axis=2)

        # Reference full-calibration choice on this halving (P_sel_max, 16)
        b_full = choose_portfolio(data["FT_full"][:, :, sel_full, :], data["full_acc1"][:, sel_full], iL, iB)
        ch_full = format_choice(menu, b_full, L, pv)
        cov_full, acc_full = eval_on_heldout(data, b_full, ev_p)
        full_records.append(dict(cov=cov_full, acc=acc_full, choice=ch_full, b=b_full))

        # Fixed (P_cal, n_cal) grid
        for pc in p_vals:
            sel_p = sel_full[:pc]
            for nc in N_SWEEP:
                if pc == P_sel_max and nc == N_FULL:
                    b_c = b_full
                    cov_c, acc_c, ch_c = cov_full, acc_full, ch_full
                else:
                    FT_c, acc_c_mat = build_sub_tables(data, all_idxs, sel_p, nc, seed_perms)
                    b_c = choose_portfolio(FT_c, acc_c_mat, iL, iB)
                    ch_c = format_choice(menu, b_c, L, pv)
                    cov_c, acc_c = eval_on_heldout(data, b_c, ev_p)
                grid_records[(pc, nc)].append(dict(cov=cov_c, acc=acc_c, choice=ch_c, agree=int(ch_c == ch_full)))

        # Two-stage successive halving
        P1, n1 = min(25, P_sel_max), 4
        sel_p1 = sel_full[:P1]
        FT_s1, acc_s1 = build_sub_tables(data, all_idxs, sel_p1, n1, seed_perms)
        # Single-setting Cov_8 and acc at Stage 1
        s1_cov = np.array([float((1.0 - FT_s1[mi, K]).sum(1).mean()) for mi in range(M)])
        s1_acc = acc_s1.mean(axis=1)
        acc_t_s1 = s1_acc[iL] - 0.05  # looser stage-1 filter to avoid pruning borderline candidates

        # Rank non-{L, B} settings that meet Stage-1 accuracy target; fill if fewer than 5 qualify
        others = [mi for mi in range(M) if mi not in (iL, iB)]
        qual = sorted([mi for mi in others if s1_acc[mi] >= acc_t_s1], key=lambda mi: -s1_cov[mi])
        rest = sorted([mi for mi in others if mi not in qual], key=lambda mi: -s1_cov[mi])
        top5 = (qual + rest)[:5]
        keep_idxs = sorted([iL, iB] + top5)
        s2_iL = keep_idxs.index(iL)
        s2_iB = keep_idxs.index(iB)

        for vname, P2_raw, n2 in (("2stage_A", 75, 16), ("2stage_B", 50, 8)):
            P2 = min(P2_raw, P_sel_max)
            sel_p2 = sel_full[:P2]
            if n2 == N_FULL and P2 == P_sel_max:
                FT_s2 = data["FT_full"][keep_idxs][:, :, sel_p2, :]
                acc_s2 = data["full_acc1"][keep_idxs][:, sel_p2]
            else:
                FT_s2, acc_s2 = build_sub_tables(data, keep_idxs, sel_p2, n2, seed_perms)
            b_s2 = choose_portfolio(FT_s2, acc_s2, s2_iL, s2_iB)
            b_full_idx = [0] * M
            for ai, mi in enumerate(keep_idxs):
                b_full_idx[mi] = b_s2[ai]
            b_full_idx = tuple(b_full_idx)
            ch_s2 = format_choice(menu, b_full_idx, L, pv)
            cov_s2, acc_s2_ev = eval_on_heldout(data, b_full_idx, ev_p)
            # Total UNIQUE calibration images (Stage 2 reuses Stage 1 images on the 7 kept settings)
            imgs_total = M * P1 * n1 + len(keep_idxs) * (P2 * n2 - P1 * n1)
            sh_records[vname].append(dict(cov=cov_s2, acc=acc_s2_ev, choice=ch_s2, agree=int(ch_s2 == ch_full), imgs=imgs_total))

    # Summarize
    full_choices = [r["choice"] for r in full_records]
    full_modal = max(sorted(set(full_choices)), key=full_choices.count)
    full_cov_mean = float(np.mean([r["cov"] for r in full_records]))
    full_acc_mean = float(np.mean([r["acc"] for r in full_records]))

    def _agg(recs, imgs):
        chs = [r["choice"] for r in recs]
        modal = max(sorted(set(chs)), key=chs.count)
        return dict(
            cov=float(np.mean([r["cov"] for r in recs])),
            cov_sd_halvings=float(np.std([r["cov"] for r in recs], ddof=1)),
            d_cov_vs_full=float(np.mean([r["cov"] for r in recs]) - full_cov_mean),
            acc=float(np.mean([r["acc"] for r in recs])),
            agree_halving_pct=float(100.0 * np.mean([r["agree"] for r in recs])),
            agree_modal_pct=float(100.0 * np.mean([c == full_modal for c in chs])),
            modal_choice=modal,
            calib_images=int(imgs),
            est_gpu_hours=float(imgs * mean_sec / 3600.0),
        )

    sweep_out = {}
    for (pc, nc), recs in sorted(grid_records.items()):
        imgs = M * pc * nc
        sweep_out[f"P={pc},n={nc}"] = dict(P_cal=pc, n_cal=nc, **_agg(recs, imgs))

    sh_out = {}
    for vname, recs in sh_records.items():
        imgs = int(np.mean([r["imgs"] for r in recs]))
        sh_out[vname] = _agg(recs, imgs)

    return dict(
        name=cfg["name"],
        P_total=P,
        P_sel_max=P_sel_max,
        menu_size=M,
        full_calib_ref=dict(
            P_cal=P_sel_max,
            n_cal=N_FULL,
            cov=full_cov_mean,
            acc=full_acc_mean,
            modal_choice=full_modal,
            calib_images=M * P_sel_max * N_FULL,
            est_gpu_hours=float(M * P_sel_max * N_FULL * mean_sec / 3600.0),
        ),
        sweep=sweep_out,
        successive_halving=sh_out,
        note_n4="For n_cal=4 < k=8, Cov_8 on the selection half uses the multinomial plug-in (1 - c/n_cal)^b; held-out evaluation ALWAYS uses exact hypergeometric on all 16 seeds.",
    )


def render_md(llm_info, timings, calibs):
    lines = [
        "# Task 1B: Wall-Clock / GPU-Hour Accounting & Calibration Sample-Efficiency",
        "",
        "## Part 1 — Wall-Clock & GPU-Hour Accounting (`index/*.jsonl` `sec` fields)",
        "",
        f"LLM rewriter runtime: **{llm_info['estimated_sec_per_prompt']:.2f} s/prompt** (approx., `{llm_info['source']}`).",
        "",
        "| model | menu | pooled sec/img (med [p25, p75]) | tuned sec/img | 75x16 cal imgs | 75x16 GPU-h (member-exact) | actual P_sel x 16 GPU-h | 1x MOSAIC (8 img+LLM) | Bo16 | Bo32 | Bo64 | RejSamp (1.7x) | RW+Nov (2x+LLM) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for t in timings:
        tt = t["test_time_sec"]
        lines.append(
            f"| {t['name']} | {t['menu_size']} | {t['pooled_mean_sec']:.2f} ({t['pooled_median_sec']:.2f} [{t['pooled_p25_sec']:.2f},{t['pooled_p75_sec']:.2f}]) | "
            f"{t['tuned_mean_sec']:.2f} | {t['calib_75x16_images']:,} | {t['calib_75x16_gpu_hours_member_exact']:.2f}h | "
            f"{t['calib_Psel_x16_gpu_hours_member_exact']:.2f}h | {tt['mosaic_1x_8img_plus_1llm']:.1f}s | "
            f"{tt['best_of_16']:.1f}s | {tt['best_of_32']:.1f}s | {tt['best_of_64']:.1f}s | "
            f"{tt['rejection_sampling_1p7x']:.1f}s | {tt['rewrites_novelty_2x_plus_1llm']:.1f}s |"
        )
    lines += [
        "",
        "### Amortization (GPU-hours for 1,000 test-time prompt grids vs. calibration)",
        "",
        "| model | 1,000x MOSAIC (8 img+LLM) | 1,000x Bo16 | 1,000x Bo32 | 1,000x Bo64 | 1,000x RejSamp (1.7x) | 1,000x RW+Nov (2x+LLM) |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for t in timings:
        gh = t["test_time_gpu_hours_1000_prompts"]
        lines.append(
            f"| {t['name']} | {gh['mosaic_1x_8img_plus_1llm']:.2f}h | {gh['best_of_16']:.2f}h | {gh['best_of_32']:.2f}h | "
            f"{gh['best_of_64']:.2f}h | {gh['rejection_sampling_1p7x']:.2f}h | {gh['rewrites_novelty_2x_plus_1llm']:.2f}h |"
        )
    lines += ["", "## Part 2 — Calibration-Budget Sweep & 2-Stage Successive Halving (`k = 8`, view `a`, 50 halvings)", ""]

    for c in calibs:
        ref = c["full_calib_ref"]
        lines += [
            f"### {c['name']} (`P_sel_max = {c['P_sel_max']}`, menu = {c['menu_size']})",
            "",
            f"Full-calibration reference (`P={ref['P_cal']}, n=16`): Cov_8 = **{ref['cov']:.2f}**, acc = **{100*ref['acc']:.1f}%**, modal = `{ref['modal_choice']}`, images = {ref['calib_images']:,} (~{ref['est_gpu_hours']:.2f} GPU-h).",
            "",
            "| setting | imgs | GPU-h | Cov_8 (Δ vs full) | acc | agree w/ full (per-halving) | agree w/ full modal | modal choice |",
            "|---|---:|---:|---:|---:|---:|---:|---|",
        ]
        for k, v in c["sweep"].items():
            lines.append(
                f"| `{k}` | {v['calib_images']:,} | {v['est_gpu_hours']:.2f}h | {v['cov']:.2f} ({v['d_cov_vs_full']:+.2f}) | "
                f"{100*v['acc']:.1f}% | {v['agree_halving_pct']:.0f}% | {v['agree_modal_pct']:.0f}% | `{v['modal_choice']}` |"
            )
        for k, v in c["successive_halving"].items():
            lines.append(
                f"| **`{k}`** | {v['calib_images']:,} | {v['est_gpu_hours']:.2f}h | {v['cov']:.2f} ({v['d_cov_vs_full']:+.2f}) | "
                f"{100*v['acc']:.1f}% | {v['agree_halving_pct']:.0f}% | {v['agree_modal_pct']:.0f}% | `{v['modal_choice']}` |"
            )
        lines.append("")
    return "\n".join(lines)


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    llm_info = infer_llm_rewriter_timing()
    print(f"[calib] LLM rewriter timing: {llm_info}", flush=True)

    timings = []
    calibs = []
    for cfg in ALL_MODELS:
        t = timing_accounting(cfg, llm_info)
        timings.append(t)
        print(
            f"[timing] {cfg['name']:18s}: M={t['menu_size']:2d}, pooled={t['pooled_mean_sec']:.2f}s (med {t['pooled_median_sec']:.2f}s), "
            f"75x16={t['calib_75x16_gpu_hours_member_exact']:.2f}h, actual={t['calib_Psel_x16_gpu_hours_member_exact']:.2f}h, "
            f"1x_grid={t['test_time_sec']['mosaic_1x_8img_plus_1llm']:.1f}s",
            flush=True,
        )
        if cfg["eval_calib"]:
            print(f"[calib] Running sweep for {cfg['name']}...", flush=True)
            c = run_calib_sweep(cfg, t)
            calibs.append(c)
            for vname in ("2stage_A", "2stage_B"):
                v = c["successive_halving"][vname]
                print(
                    f"  {vname}: imgs={v['calib_images']:,} ({v['est_gpu_hours']:.2f}h vs {c['full_calib_ref']['est_gpu_hours']:.2f}h full) "
                    f"cov={v['cov']:.2f} ({v['d_cov_vs_full']:+.2f}) agree={v['agree_halving_pct']:.0f}%/{v['agree_modal_pct']:.0f}% modal={v['modal_choice']}",
                    flush=True,
                )

    out = dict(llm_rewriter=llm_info, timings=timings, calibration_sweep=calibs)
    json.dump(out, open(os.path.join(OUT_DIR, "calib_efficiency.json"), "w"), indent=1)
    open(os.path.join(OUT_DIR, "calib_efficiency.md"), "w").write(render_md(llm_info, timings, calibs) + "\n")
    print(f"[calib] Wrote {OUT_DIR}/calib_efficiency.{{json,md}}", flush=True)


if __name__ == "__main__":
    main()
