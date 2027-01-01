#!/usr/bin/env python3
"""Tier 2 Task 2: Base-Support Mode Recall (In-Support Debt Repaid) & Conditional Distribution Distance.

On SD3.5-M GenEval no-KL and KL (124 restricted prompts and all 150 prompts):
  - Defines base support M_0(x) = {m : c_{0,m}(x) > 0} using BOTH the 64-seed base pool
    (sd35m/base/geneval150_e2, matching the debt definition) AND 16-seed base pool (geneval200).
  - Evaluates BOTH 'main' (layout x open colour) AND 'layout' (layout-only) mode definitions.
  - For tuned, plain rewrites, rewrites@0.75, rewrites@0.5, colour-free rewrites (pv3),
    and MOSAIC (held-out over 50 halvings, view a tuned-accuracy target):
      * Total Cov_8
      * In-support Cov_8 (sum ONLY over m in M_0(x))
      * Extrinsic / novel-mode Cov_8 (sum ONLY over m not in M_0(x))
      * In-support debt repaid (%): (Cov_8_in(method) - Cov_8_in(tuned)) / (R_8 - Cov_8_in(tuned))
      * Share of total Cov_8 gain over tuned that comes from in-support modes vs extrinsic modes
      * Mean per-prompt Total Variation (TV) distance and Jensen-Shannon divergence (JSD, base 2)
        between each method's conditional distribution over correct modes pi_C(.|x) and base p_{0,C}(.|x)
        (plus finite-sample noise floor: 16 base seeds vs held-out 48 base seeds on the 64-seed pool!).

Writes: results/rev_dec2026/tier2/task2_base_support.json
"""
import json
import os
import sys
from math import comb
import numpy as np
from scipy.stats import binom

ROOT = os.environ.get("MOSAIC_ROOT") or os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "results")
OUT_DIR = os.path.join(RES, "rev_dec2026", "tier2")
sys.path.insert(0, os.path.join(ROOT, "code"))

from mosaic import modes as md  # noqa: E402
from mosaic import passk as pk  # noqa: E402
from mosaic.analyze import load_scores  # noqa: E402
from mosaic.io import load_prompts, read_jsonl  # noqa: E402
from mosaic.paths import run_dir  # noqa: E402

FAMILY, BENCH = "sd35m", "geneval200"
N_SEEDS = 16
K = 8
ACC_TOL = 0.02
N_HALVINGS = 50
B_BOOT = 500
LAMS = np.array([0, 0.25, 0.5, 1, 2, 4, 8, 16, 32, 64, 128, 1e6])


def sd35_menu(L):
    ALPHAS = [f"{L}|a={a}" for a in (0.25, 0.5, 0.75, 1.25)]
    FWD = [f"tsw:{L}|tau={t}" for t in (0.2, 0.4, 0.6)]
    REV = [f"tsw:{L}|tau={t},rev=1" for t in (0.2, 0.4, 0.6)]
    KNOBS = [f"{L}|{x}" for x in ("pg=0.02", "pg=0.05", "cads=0.1", "ig=0.2-0.8", "cfg=3", "cfg=7", "eta=0.8")]
    extras = [f"pv1-{L}", f"pv1-{L}|a=0.75", f"pv1-{L}|a=0.5", f"pv3-{L}"]
    return list(dict.fromkeys([L, "base"] + ALPHAS + FWD + REV + KNOBS + extras))


def D_hyp(c, j):
    c = np.asarray(c, int)
    N = int(c.sum())
    j = min(j, N)
    if j <= 0:
        return 0.0
    return float(sum(1.0 - comb(N - int(ci), j) / comb(N, j) for ci in c if ci))


def tv_jsd(p, q):
    """Total variation distance and Jensen-Shannon divergence (bits, in [0, 1])."""
    p = np.asarray(p, dtype=np.float64)
    q = np.asarray(q, dtype=np.float64)
    tv = 0.5 * float(np.abs(p - q).sum())
    m = 0.5 * (p + q)
    def kl(a, b):
        mask = a > 0
        return float(np.sum(a[mask] * np.log2(a[mask] / b[mask])))
    jsd = 0.5 * kl(p, m) + 0.5 * kl(q, m)
    return tv, jsd


def boot_mean_ci(arr, B=1000, seed=0):
    arr = np.asarray(arr, dtype=np.float64)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(arr), size=(B, len(arr)))
    bs = arr[idx].mean(axis=1)
    return dict(mean=float(arr.mean()), se=float(bs.std(ddof=1)),
                ci95=[float(np.quantile(bs, 0.025)), float(np.quantile(bs, 0.975))])


def run_model(L):
    menu = sd35_menu(L)
    M = len(menu)
    Bm = "base"
    pv = f"pv1-{L}"
    rw75 = f"pv1-{L}|a=0.75"
    rw50 = f"pv1-{L}|a=0.5"
    pv3 = f"pv3-{L}"
    iL, iB = menu.index(L), menu.index(Bm)

    meta = {p["id"]: p for p in load_prompts(BENCH)}
    det = {m: load_scores(FAMILY, m, BENCH, "geneval") for m in menu}
    ids = sorted(pid for pid in meta if all((pid, j) in det[m] for m in menu for j in range(N_SEEDS)))
    P = len(ids)

    ext_path = os.path.join(run_dir("sd35m", "base", "geneval150_e2"), "scores_geneval.jsonl")
    ext_base = {(r["id"], int(r["j"])): r for r in read_jsonl(ext_path)}
    assert all((pid, j) in ext_base for pid in ids for j in range(64))

    def mode_key(pid, row, layout_only=False):
        kk = md.geneval_mode_key(meta[pid], row)
        if kk is None:
            return None
        return kk.split("/")[0] if layout_only else kk

    out_defs = {}
    # First build main FT for MOSAIC selection (selection always uses main definition!)
    def build_space(layout_only=False):
        cnts = {m: [] for m in menu}
        c_base64 = []
        c_base48_ref = []  # j=16..63 for unbiased finite-sample base-vs-base noise floor vs j=0..15
        acc1 = np.zeros((M, P), dtype=np.float64)
        for pi, pid in enumerate(ids):
            lut = {}
            # Register all modes across all 23 menu members AND 64-seed base pool in one shared lut!
            b64_ks = []
            b48_ks = []
            for j in range(64):
                kk = mode_key(pid, ext_base[(pid, j)], layout_only=layout_only)
                if kk is not None:
                    idx = lut.setdefault(kk, len(lut))
                    b64_ks.append(idx)
                    if j >= 16:
                        b48_ks.append(idx)
            mem_ks = {}
            for mi, m in enumerate(menu):
                ks = []
                cors = 0
                for j in range(N_SEEDS):
                    r = det[m][(pid, j)]
                    if r["correct"]:
                        cors += 1
                    kk = mode_key(pid, r, layout_only=layout_only)
                    if kk is not None:
                        ks.append(lut.setdefault(kk, len(lut)))
                mem_ks[m] = ks
                acc1[mi, pi] = cors / float(N_SEEDS)
            Mx = len(lut)
            c_base64.append(np.bincount(b64_ks, minlength=Mx)[:Mx] if Mx else np.zeros(0, int))
            c_base48_ref.append(np.bincount(b48_ks, minlength=Mx)[:Mx] if Mx else np.zeros(0, int))
            for m in menu:
                cnts[m].append(np.bincount(mem_ks[m], minlength=Mx)[:Mx] if Mx else np.zeros(0, int))
        MM = max(max(len(c) for c in c_base64), 1)
        FT = np.ones((M, K + 1, P, MM), dtype=np.float64)
        for mi, m in enumerate(menu):
            for pi, c in enumerate(cnts[m]):
                if len(c):
                    for b in range(1, K + 1):
                        FT[mi, b, pi, : len(c)] = pk.fail_all(N_SEEDS, c, b)
        # Base support masks (P, MM)
        sup64 = np.zeros((P, MM), dtype=bool)
        sup16 = np.zeros((P, MM), dtype=bool)
        for pi in range(P):
            c64 = c_base64[pi]
            if len(c64):
                sup64[pi, : len(c64)] = c64 > 0
            c16 = cnts[Bm][pi]
            if len(c16):
                sup16[pi, : len(c16)] = c16 > 0
        return dict(cnts=cnts, c_base64=c_base64, c_base48_ref=c_base48_ref,
                    acc1=acc1, FT=FT, MM=MM, sup64=sup64, sup16=sup16)

    sp_main = build_space(layout_only=False)
    sp_layout = build_space(layout_only=True)

    # Restricted subset: base >= 8 correct of 64 seeds (same for main & layout!)
    NB64 = np.array([int(c.sum()) for c in sp_main["c_base64"]])
    sub_all = np.arange(P)
    sub_res = np.where(NB64 >= K)[0]
    assert len(sub_res) == 124, f"Expected 124 restricted prompts, got {len(sub_res)}"

    # MOSAIC selection helper on main_def
    single_bs = [tuple(K if j == i else 0 for j in range(M)) for i in range(M)]
    naive_bs = [tuple(x if j == iL else (K - x if j == iB else 0) for j in range(M)) for x in range(K + 1)]

    def choose_mosaic(sel):
        FT = sp_main["FT"][:, :, sel, :]
        acc = sp_main["acc1"][:, sel]
        Ps, MM = len(sel), sp_main["MM"]
        tA = float(acc[iL].mean()) - ACC_TOL
        acc_m = acc.mean(axis=1)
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
                        denom = FT[i, bi]
                        if (denom == 0).any():
                            newp = np.ones((Ps, MM), dtype=np.float64)
                            for j in range(M):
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
        best_c, best_b = -np.inf, None
        for b in cands:
            prod = np.ones((Ps, MM), dtype=np.float64)
            a_sum = 0.0
            for i, bi in enumerate(b):
                if bi:
                    prod = prod * FT[i, bi]
                    a_sum += bi * acc_m[i]
            cm = float((1.0 - prod).sum(1).mean())
            am = a_sum / K
            if am >= tA - 1e-12 and cm > best_c:
                best_c, best_b = cm, b
        return best_b

    # Precompute 50 halvings for sub_all and sub_res
    halvings = {}
    for sname, sidx in (("all150", sub_all), ("restricted124", sub_res)):
        r0 = np.random.default_rng(1)
        NS = len(sidx)
        hs = []
        for _ in range(N_HALVINGS):
            perm = sidx[r0.permutation(NS)]
            sel, ev = perm[: NS // 2], perm[NS // 2 :]
            hs.append((choose_mosaic(sel), ev))
        halvings[sname] = hs

    fixed_methods = [
        ("base", Bm),
        ("tuned", L),
        ("plain_rewrites", pv),
        ("rewrites@0.75", rw75),
        ("rewrites@0.5", rw50),
        ("colourfree_rewrites", pv3),
    ]

    def analyze_space(sp, def_name):
        pT = sp["acc1"][iL]
        idl64 = np.array([sum(binom.pmf(j, K, pT[pi]) * D_hyp(sp["c_base64"][pi], j) for j in range(K + 1)) for pi in range(P)])
        idl16 = np.array([sum(binom.pmf(j, K, pT[pi]) * D_hyp(sp["cnts"][Bm][pi], j) for j in range(K + 1)) for pi in range(P)])

        def cov_decomp(b, sup_mask):
            prod = np.ones((P, sp["MM"]), dtype=np.float64)
            for mi, bi in enumerate(b):
                if bi:
                    prod = prod * sp["FT"][mi, bi]
            hit = 1.0 - prod  # (P, MM)
            tot = hit.sum(axis=1)
            ins = (hit * sup_mask).sum(axis=1)
            ext = tot - ins
            return tot, ins, ext

        def cond_dist_for_b(b):
            """Conditional distribution over correct modes pi_C(m|x) for a share vector b.
            For a grid with shares s_j = b_j / K, the marginal probability of drawing a correct image
            in mode m is sum_j (b_j/K) * (c_{j,m}/n), so pi_C(m|x) normalizes this over correct mass.
            """
            dists = []
            for pi in range(P):
                v = np.zeros(len(sp["c_base64"][pi]), dtype=np.float64)
                for mi, bi in enumerate(b):
                    if bi:
                        v += (bi / float(K)) * (sp["cnts"][menu[mi]][pi] / float(N_SEEDS))
                s = v.sum()
                dists.append(v / s if s > 0 else None)
            return dists

        # Base conditional distributions (64-seed and 48-seed held-out j=16..63)
        p0_64 = [c / c.sum() if c.sum() > 0 else None for c in sp["c_base64"]]
        p0_48 = [c / c.sum() if c.sum() > 0 else None for c in sp["c_base48_ref"]]

        res_def = {}
        for sname, sidx in (("restricted124", sub_res), ("all150", sub_all)):
            sub_out = {}
            for sup_label, sup_mask, idl_vec in (("base64_support", sp["sup64"], idl64), ("base16_support", sp["sup16"], idl16)):
                # Tuned baseline arrays
                b_tun = single_bs[iL]
                tun_tot, tun_in, tun_ext = cov_decomp(b_tun, sup_mask)
                idl_m = float(idl_vec[sidx].mean())
                tun_tot_m = float(tun_tot[sidx].mean())
                tun_in_m = float(tun_in[sidx].mean())
                debt_tot = idl_m - tun_tot_m
                debt_in = idl_m - tun_in_m

                methods_out = {}
                for mlabel, mname in fixed_methods:
                    bm = single_bs[menu.index(mname)]
                    tot, ins, ext = cov_decomp(bm, sup_mask)
                    tot_m = float(tot[sidx].mean())
                    in_m = float(ins[sidx].mean())
                    ext_m = float(ext[sidx].mean())
                    # Also evaluate paired difference vs tuned (CI)
                    d_in = boot_mean_ci(ins[sidx] - tun_in[sidx])
                    d_tot = boot_mean_ci(tot[sidx] - tun_tot[sidx])
                    gain_tot = tot_m - tun_tot_m
                    gain_in = in_m - tun_in_m
                    # TV / JSD vs 64-seed base (only computed once, using p0_64; for base use p0_48 as held-out floor!)
                    dists = cond_dist_for_b(bm)
                    tvs, jsds, tvs_in_only = [], [], []
                    in_mass = []
                    for pi in sidx:
                        q = p0_48[pi] if mlabel == "base" else p0_64[pi]
                        p = dists[pi]
                        if p is not None and q is not None:
                            tv, jsd = tv_jsd(p, q)
                            tvs.append(tv)
                            jsds.append(jsd)
                            sup_p = q > 0
                            in_mass.append(float(p[sup_p].sum()))
                            if p[sup_p].sum() > 0:
                                tv_in, _ = tv_jsd(p[sup_p] / p[sup_p].sum(), q[sup_p])
                                tvs_in_only.append(tv_in)
                    methods_out[mlabel] = dict(
                        cov8_total=tot_m,
                        cov8_in_support=in_m,
                        cov8_extrinsic=ext_m,
                        in_support_share_of_cov8_pct=float(100.0 * in_m / tot_m) if tot_m > 0 else 0.0,
                        in_support_mode_recall_pct_of_ideal=float(100.0 * in_m / idl_m) if idl_m > 0 else 0.0,
                        total_debt_repaid_pct=float(100.0 * gain_tot / debt_tot) if debt_tot > 0 else None,
                        in_support_debt_repaid_pct=float(100.0 * gain_in / debt_in) if debt_in > 0 else None,
                        in_support_share_of_gain_pct=float(100.0 * gain_in / gain_tot) if abs(gain_tot) > 1e-6 else None,
                        delta_cov8_in_vs_tuned=d_in,
                        delta_cov8_tot_vs_tuned=d_tot,
                        correct_mass_in_base_support_pct=float(100.0 * np.mean(in_mass)) if in_mass else None,
                        tv_vs_base64=boot_mean_ci(tvs) if tvs else None,
                        jsd_bits_vs_base64=boot_mean_ci(jsds) if jsds else None,
                        tv_within_support_vs_base64=boot_mean_ci(tvs_in_only) if tvs_in_only else None,
                        n_prompts_for_div=len(tvs),
                        div_ref=("base_j16_63_heldout_floor" if mlabel == "base" else "base_j0_63"),
                    )

                # MOSAIC (held-out across 50 halvings)
                mos_tot_h, mos_in_h, mos_ext_h = [], [], []
                mos_dtot_h, mos_din_h = [], []
                mos_tv_h, mos_jsd_h, mos_inmass_h = [], [], []
                uniq_b = {b for b, _ in halvings[sname]}
                b_covs = {b: cov_decomp(b, sup_mask) for b in uniq_b}
                b_dists = {b: cond_dist_for_b(b) for b in uniq_b}
                for b, ev in halvings[sname]:
                    tot, ins, ext = b_covs[b]
                    mos_tot_h.append(float(tot[ev].mean()))
                    mos_in_h.append(float(ins[ev].mean()))
                    mos_ext_h.append(float(ext[ev].mean()))
                    mos_dtot_h.append(float((tot[ev] - tun_tot[ev]).mean()))
                    mos_din_h.append(float((ins[ev] - tun_in[ev]).mean()))
                    ds_b = b_dists[b]
                    tvs_e, jsds_e, im_e = [], [], []
                    for pi in ev:
                        if ds_b[pi] is not None and p0_64[pi] is not None:
                            tv, jsd = tv_jsd(ds_b[pi], p0_64[pi])
                            tvs_e.append(tv); jsds_e.append(jsd)
                            im_e.append(float(ds_b[pi][p0_64[pi] > 0].sum()))
                    if tvs_e:
                        mos_tv_h.append(float(np.mean(tvs_e)))
                        mos_jsd_h.append(float(np.mean(jsds_e)))
                        mos_inmass_h.append(float(np.mean(im_e)))

                mtot = float(np.mean(mos_tot_h))
                min_ = float(np.mean(mos_in_h))
                mext = float(np.mean(mos_ext_h))
                mg_tot = float(np.mean(mos_dtot_h))
                mg_in = float(np.mean(mos_din_h))
                methods_out["MOSAIC"] = dict(
                    cov8_total=mtot,
                    cov8_in_support=min_,
                    cov8_extrinsic=mext,
                    in_support_share_of_cov8_pct=float(100.0 * min_ / mtot) if mtot > 0 else 0.0,
                    in_support_mode_recall_pct_of_ideal=float(100.0 * min_ / idl_m) if idl_m > 0 else 0.0,
                    total_debt_repaid_pct=float(100.0 * mg_tot / debt_tot) if debt_tot > 0 else None,
                    in_support_debt_repaid_pct=float(100.0 * mg_in / debt_in) if debt_in > 0 else None,
                    in_support_share_of_gain_pct=float(100.0 * mg_in / mg_tot) if abs(mg_tot) > 1e-6 else None,
                    correct_mass_in_base_support_pct=float(100.0 * np.mean(mos_inmass_h)),
                    tv_vs_base64_halving_mean=float(np.mean(mos_tv_h)),
                    jsd_bits_vs_base64_halving_mean=float(np.mean(mos_jsd_h)),
                )

                sub_out[sup_label] = dict(
                    P=int(len(sidx)),
                    ideal_R8=idl_m,
                    tuned_cov8_total=tun_tot_m,
                    tuned_cov8_in_support=tun_in_m,
                    tuned_cov8_extrinsic=float(tun_ext[sidx].mean()),
                    debt_total=debt_tot,
                    debt_in_support=debt_in,
                    methods=methods_out,
                )
            res_def[sname] = sub_out
        return res_def

    out_defs["main"] = analyze_space(sp_main, "main")
    out_defs["layout"] = analyze_space(sp_layout, "layout")
    return dict(model=L, P_total=P, P_restricted=int(len(sub_res)), definitions=out_defs)


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    res = {}
    for L in ("geneval_nokl", "geneval_kl"):
        print(f"[task2] Running base-support recall & TV/JSD for {L}...", flush=True)
        res[L] = run_model(L)
        r = res[L]["definitions"]["main"]["restricted124"]["base64_support"]
        print(f"  [{L} main, restricted124, base64 support] ideal={r['ideal_R8']:.2f}, debt_tot={r['debt_total']:.2f}, debt_in={r['debt_in_support']:.2f}")
        for m in ("tuned", "plain_rewrites", "rewrites@0.75", "rewrites@0.5", "MOSAIC"):
            x = r["methods"][m]
            tv_s = f"{x['tv_vs_base64']['mean']:.3f}" if "tv_vs_base64" in x and x["tv_vs_base64"] else f"{x.get('tv_vs_base64_halving_mean', float('nan')):.3f}"
            print(
                f"    {m:16s}: tot={x['cov8_total']:.2f} in={x['cov8_in_support']:.2f} ext={x['cov8_extrinsic']:.2f} "
                f"repaid_tot={x['total_debt_repaid_pct']:5.1f}% repaid_in={x['in_support_debt_repaid_pct']:5.1f}% "
                f"in_mass={x['correct_mass_in_base_support_pct']:4.1f}% TV={tv_s}",
                flush=True,
            )
    jp = os.path.join(OUT_DIR, "task2_base_support.json")
    with open(jp, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2)
    print(f"[task2] Wrote {jp}", flush=True)


if __name__ == "__main__":
    main()
