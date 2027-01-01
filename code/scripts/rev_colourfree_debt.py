"""Task 1C: Colour-Free & Perceptual Debt Repaid (SD3.5-M GenEval no-KL & KL).

Evaluates sd35-geneval-nokl and sd35-geneval-kl (uniform menu, k=8, view a = acc >= tuned - 2 pts,
50 halvings, paired prompt bootstrap B=300 x H=2, choices made under the MAIN definition and
scored under each definition — matching analysis_colourfree.py and analysis_final.py).

Definitions evaluated (whenever complete across all uniform-menu members):
  main        GenEval detector, v1 layout x colour key       (base ideal uses nC=64 when available)
  layout      GenEval detector, layout-only key              (base ideal uses nC=64 when available)
  dinov2      GenEval detector, DINOv2 clusters (tau=0.34)   (base ideal uses nC=16 from pooled menu)
  dreamsim    GenEval detector, DreamSim clusters (tau=0.37) (base ideal uses nC=16; skipped if missing)
  st_main     Soft-TIFA judge, v1 layout x colour key        (base ideal uses nC=16)
  st_layout   Soft-TIFA judge, layout-only key               (base ideal uses nC=16)
  st_dinov2   Soft-TIFA judge, DINOv2 clusters (tau=0.34)    (base ideal uses nC=16)
  st_dreamsim Soft-TIFA judge, DreamSim clusters (tau=0.37)  (base ideal uses nC=16; skipped if missing)

Reports on BOTH all 150 prompts AND the restricted prompt subset (base >= 8 correct images under that judge):
  base, tuned, ideal R_8, debt, debt_pct, plain rewrites, rewrites@0.75, MOSAIC,
  MOSAIC - tuned (with SE & 95% CI), MOSAIC - plain rewrites (with SE & 95% CI),
  and % debt repaid (for MOSAIC, plain rewrites, rewrites@0.75).

Sanity-checks main definition numbers against results/debt/se_1105/debt.json and results/gpu_plan_1116/tab2_uniform.json.
"""
import json
import os
import sys
from math import comb

import numpy as np
from scipy.stats import binom

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))

from mosaic import modes as md  # noqa: E402
from mosaic import passk as pk  # noqa: E402
from mosaic.analyze import load_scores  # noqa: E402
from mosaic.embed import load_emb  # noqa: E402
from mosaic.io import load_prompts, read_jsonl  # noqa: E402
from mosaic.metrics.verifier_analysis import load_v  # noqa: E402
from mosaic.paths import RESULTS, run_dir  # noqa: E402
from mosaic.tags import member_tag  # noqa: E402

OUT_DIR = os.path.join(RESULTS, "rev_dec2026", "colourfree")
DEBT_REF_PATH = os.path.join(RESULTS, "debt", "se_1105", "debt.json")
TAB2_REF_PATH = os.path.join(RESULTS, "gpu_plan_1116", "tab2_uniform.json")

FAMILY = "sd35m"
BENCH = "geneval200"
N_SEEDS = 16
K = 8
N_HALVINGS = 50
B_BOOT = 300
H_BOOT = 2
ACC_TOL = 0.02
DINO_TAU = 0.34
DS_TAU = 0.37
LAMS = np.array([0, 0.25, 0.5, 1, 2, 4, 8, 16, 32, 64, 128, 1e6])


def sd35_menu(L, extras):
    ALPHAS = [f"{L}|a={a}" for a in (0.25, 0.5, 0.75, 1.25)]
    FWD = [f"tsw:{L}|tau={t}" for t in (0.2, 0.4, 0.6)]
    REV = [f"tsw:{L}|tau={t},rev=1" for t in (0.2, 0.4, 0.6)]
    KNOBS = [f"{L}|{x}" for x in ("pg=0.02", "pg=0.05", "cads=0.1", "ig=0.2-0.8", "cfg=3", "cfg=7", "eta=0.8")]
    return list(dict.fromkeys([L, "base"] + ALPHAS + FWD + REV + KNOBS + extras))


MODELS = [
    dict(
        name="sd35-geneval-nokl",
        tab2_name="SD3.5-M GenEval (no KL)",
        debt_key="sd35-geneval-nokl|main",
        debt_st_key="sd35-geneval-nokl|softtifa",
        L="geneval_nokl",
        Bm="base",
        pv="pv1-geneval_nokl",
        rw075="pv1-geneval_nokl|a=0.75",
        menu=sd35_menu("geneval_nokl", ["pv1-geneval_nokl", "pv1-geneval_nokl|a=0.75", "pv1-geneval_nokl|a=0.5", "pv3-geneval_nokl"]),
    ),
    dict(
        name="sd35-geneval-kl",
        tab2_name="SD3.5-M GenEval (KL)",
        debt_key="sd35-geneval-kl|main",
        debt_st_key="sd35-geneval-kl|softtifa",
        L="geneval_kl",
        Bm="base",
        pv="pv1-geneval_kl",
        rw075="pv1-geneval_kl|a=0.75",
        menu=sd35_menu("geneval_kl", ["pv1-geneval_kl", "pv1-geneval_kl|a=0.75", "pv1-geneval_kl|a=0.5", "pv3-geneval_kl"]),
    ),
]


def ds_load(m):
    p_ = os.path.join(RESULTS, "metrics", "emb", FAMILY, member_tag(m), BENCH, "emb_dreamsim.npz")
    if not os.path.exists(p_):
        return None
    z = np.load(p_)
    return {(str(i), int(j)): e.astype(np.float32) for i, j, e in zip(z["ids"], z["js"], z["emb"])}


def D_hyp(c, j):
    c = np.asarray(c, int)
    N = int(c.sum())
    j = min(j, N)
    if j <= 0:
        return 0.0
    return float(sum(1.0 - comb(N - int(ci), j) / comb(N, j) for ci in c if ci))


def ideal_pp(cB_list, pT, k):
    return np.array([sum(binom.pmf(j, k, pT[pi]) * D_hyp(cB_list[pi], j) for j in range(k + 1)) for pi in range(len(cB_list))])


def build_def(ids, meta, menu, corf, keyf, emb, tau, n_seeds=N_SEEDS):
    P = len(ids)
    M = len(menu)
    cnts = {m: [] for m in menu}
    acc1 = np.zeros((M, P), dtype=np.float64)
    for pi, pid in enumerate(ids):
        cors = {m: [corf(pid, m, j) for j in range(n_seeds)] for m in menu}
        keys = {m: [keyf(pid, m, j, cors[m][j]) for j in range(n_seeds)] for m in menu}
        E = {m: np.stack([emb[m][(pid, j)] for j in range(n_seeds)]) for m in menu} if emb is not None else None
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
                    FT[mi, b, pi, : len(c)] = pk.fail_all(n_seeds, c, b)
    return dict(cnts=cnts, acc1=acc1, FT=FT, MM=MM)


def cov_pp_from(defn, b):
    FT = defn["FT"]
    P = defn["acc1"].shape[1]
    prod = np.ones((P, defn["MM"]), dtype=np.float64)
    for mi, bi in enumerate(b):
        if bi:
            prod = prod * FT[mi, bi]
    return (1.0 - prod).sum(1)


def choose_main_mosaic(main_def, sel, iL, iB):
    FT = main_def["FT"][:, :, sel, :]
    acc = main_def["acc1"][:, sel]
    M, _, Ps, MM = FT.shape
    tA = float(acc[iL].mean()) - ACC_TOL
    acc_m = acc.mean(axis=1)

    cands = {}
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

    for x in range(K + 1):
        b = [0] * M
        b[iL] += x
        b[iB] += K - x
        cands[tuple(b)] = None
    for i in range(M):
        b = [0] * M
        b[i] = K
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


def run_model(cfg):
    menu, L, Bm, pv, rw075 = cfg["menu"], cfg["L"], cfg["Bm"], cfg["pv"], cfg["rw075"]
    M = len(menu)
    iL, iB, iPV, i75 = menu.index(L), menu.index(Bm), menu.index(pv), menu.index(rw075)
    meta = {p["id"]: p for p in load_prompts(BENCH)}
    det = {m: load_scores(FAMILY, m, BENCH, "geneval") for m in menu}
    ids = sorted(pid for pid in meta if all((pid, j) in det[m] for m in menu for j in range(N_SEEDS)))
    P = len(ids)

    dino = {m: load_emb(FAMILY, m, BENCH, "dinov2") for m in menu}
    ds = {m: ds_load(m) for m in menu}
    st = {m: load_v(FAMILY, m, BENCH, "softtifa_qwen3vl") for m in menu}

    skipped = {}
    miss_dino = [m for m in menu if dino[m] is None or not all((pid, j) in dino[m] for pid in ids for j in range(N_SEEDS))]
    miss_ds = [
        (m, os.path.join(RESULTS, "metrics", "emb", FAMILY, member_tag(m), BENCH, "emb_dreamsim.npz"))
        for m in menu
        if ds[m] is None or not all((pid, j) in ds[m] for pid in ids for j in range(N_SEEDS))
    ]
    miss_st = [m for m in menu if not st[m] or not all((pid, j) in st[m] for pid in ids for j in range(N_SEEDS))]

    def v1key(pid, m, j, correct):
        return md.geneval_mode_key(meta[pid], dict(det[m][(pid, j)], correct=True)) if correct else None

    def layout_only(key):
        return None if key is None else key.split("/")[0]

    cor_det = lambda pid, m, j: bool(det[m][(pid, j)]["correct"])
    cor_st = lambda pid, m, j: bool(st[m][(pid, j)]["correct"])

    def_specs = [
        ("main", "geneval", cor_det, lambda pid, m, j, c: v1key(pid, m, j, c), None, None),
        ("layout", "geneval", cor_det, lambda pid, m, j, c: layout_only(v1key(pid, m, j, c)), None, None),
    ]
    if not miss_dino:
        def_specs.append(("dinov2", "geneval", cor_det, lambda pid, m, j, c: "c" if c else None, dino, DINO_TAU))
    else:
        skipped["dinov2"] = f"missing {len(miss_dino)}/{M} members: {miss_dino}"
    if not miss_ds:
        def_specs.append(("dreamsim", "geneval", cor_det, lambda pid, m, j, c: "c" if c else None, ds, DS_TAU))
    else:
        skipped["dreamsim"] = f"missing {len(miss_ds)}/{M} members"
    if not miss_st:
        def_specs.append(("st_main", "softtifa", cor_st, lambda pid, m, j, c: v1key(pid, m, j, True) if c else None, None, None))
        def_specs.append(("st_layout", "softtifa", cor_st, lambda pid, m, j, c: layout_only(v1key(pid, m, j, True)) if c else None, None, None))
        if not miss_dino:
            def_specs.append(("st_dinov2", "softtifa", cor_st, lambda pid, m, j, c: "c" if c else None, dino, DINO_TAU))
        if not miss_ds:
            def_specs.append(("st_dreamsim", "softtifa", cor_st, lambda pid, m, j, c: "c" if c else None, ds, DS_TAU))
    else:
        skipped["softtifa_variants"] = f"missing {len(miss_st)}/{M} members: {miss_st}"

    print(f"[cf_debt] {cfg['name']}: P={P}, M={M}, building {len(def_specs)} definitions: {[s[0] for s in def_specs]}", flush=True)
    defs = {nm: (judge, build_def(ids, meta, menu, corf, keyf, emb, tau)) for nm, judge, corf, keyf, emb, tau in def_specs}

    # Check 64-seed base pool (geneval150_e2) for discrete GenEval-judge definitions (main, layout)
    ext_path = os.path.join(run_dir("sd35m", "base", "geneval150_e2"), "scores_geneval.jsonl")
    ext_base = {(r["id"], int(r["j"])): r for r in read_jsonl(ext_path)} if os.path.exists(ext_path) else {}
    has_ext64 = all((pid, j) in ext_base for pid in ids for j in range(64))

    # Build base counts & ideal R_8 & restricted masks for each definition
    ideal_info = {}
    for nm, (judge, df) in defs.items():
        pT = df["acc1"][iL]
        if judge == "geneval" and nm in ("main", "layout") and has_ext64:
            nC = 64
            cB_list = []
            for pid in ids:
                lut = {}
                ks_ = []
                for j in range(64):
                    kk = md.geneval_mode_key(meta[pid], ext_base[(pid, j)])
                    if nm == "layout":
                        kk = layout_only(kk)
                    if kk is not None:
                        ks_.append(lut.setdefault(kk, len(lut)))
                cB_list.append(np.bincount(ks_, minlength=len(lut)) if ks_ else np.zeros(0, int))
        else:
            nC = N_SEEDS
            cB_list = df["cnts"][Bm]
        NB = np.array([int(np.sum(c)) for c in cB_list])
        idl = ideal_pp(cB_list, pT, K)
        # Precompute fixed single-member coverage arrays
        b_base = tuple(K if i == iB else 0 for i in range(M))
        b_tun = tuple(K if i == iL else 0 for i in range(M))
        b_pv = tuple(K if i == iPV else 0 for i in range(M))
        b_75 = tuple(K if i == i75 else 0 for i in range(M))
        cov_base = cov_pp_from(df, b_base)
        cov_tun = cov_pp_from(df, b_tun)
        cov_pv = cov_pp_from(df, b_pv)
        cov_75 = cov_pp_from(df, b_75)
        ideal_info[nm] = dict(
            judge=judge,
            nC=nC,
            NB=NB,
            sub_all=np.arange(P),
            sub_res=np.where(NB >= K)[0],
            idl=idl,
            cov_base=cov_base,
            cov_tun=cov_tun,
            cov_pv=cov_pv,
            cov_75=cov_75,
            dd=idl - cov_tun,
        )

    main_def = defs["main"][1]

    def eval_subset(sub_name, sub_idx):
        NS = len(sub_idx)
        # 50 halvings (matching analysis_final.py seed=1)
        r0 = np.random.default_rng(1)
        mos_bs = []
        ev_masks = []
        for _ in range(N_HALVINGS):
            perm = sub_idx[r0.permutation(NS)]
            sel, ev = perm[: NS // 2], perm[NS // 2 :]
            b_m = choose_main_mosaic(main_def, sel, iL, iB)
            mos_bs.append(b_m)
            ev_masks.append(ev)

        # Precompute cov_pp for unique chosen b_m per definition to make bootstrap fast
        uniq_b = set(mos_bs)
        cov_cache = {nm: {b: cov_pp_from(df, b) for b in uniq_b} for nm, (_, df) in defs.items()}

        def get_cov(nm, b):
            if b not in cov_cache[nm]:
                cov_cache[nm][b] = cov_pp_from(defs[nm][1], b)
            return cov_cache[nm][b]

        # Paired prompt bootstrap (B=300 x H=2, seed=0) — choices re-made in each resample!
        rng = np.random.default_rng(0)
        boot = {nm: dict(mos=[], mos_minus_tun=[], mos_minus_pv=[], debt=[], debt_pct=[]) for nm in defs}
        for _ in range(B_BOOT):
            idx = sub_idx[rng.integers(0, NS, NS)]
            rr_b = []
            rr_ev = []
            for _ in range(H_BOOT):
                perm = idx[rng.permutation(NS)]
                sel, ev = perm[: NS // 2], perm[NS // 2 :]
                rr_b.append(choose_main_mosaic(main_def, sel, iL, iB))
                rr_ev.append(ev)
            for nm in defs:
                info = ideal_info[nm]
                boot[nm]["debt"].append(float(info["dd"][idx].mean()))
                idl_m = float(info["idl"][idx].mean())
                boot[nm]["debt_pct"].append(float(100.0 * info["dd"][idx].mean() / idl_m) if idl_m > 0 else 0.0)
                mos_v = [float(get_cov(nm, b)[ev].mean()) for b, ev in zip(rr_b, rr_ev)]
                tun_v = [float(info["cov_tun"][ev].mean()) for ev in rr_ev]
                pv_v = [float(info["cov_pv"][ev].mean()) for ev in rr_ev]
                boot[nm]["mos"].append(float(np.mean(mos_v)))
                boot[nm]["mos_minus_tun"].append(float(np.mean([m - t for m, t in zip(mos_v, tun_v)])))
                boot[nm]["mos_minus_pv"].append(float(np.mean([m - p for m, p in zip(mos_v, pv_v)])))

        def _ci_se(arr):
            return dict(se=float(np.std(arr, ddof=1)), ci=[float(np.quantile(arr, 0.025)), float(np.quantile(arr, 0.975))])

        def fmt_choice(b):
            return ", ".join(f"{(m.replace(L, 'L') if m != pv else 'pv')} x{bi}" for m, bi in zip(menu, b) if bi)

        chs = [fmt_choice(b) for b in mos_bs]
        modal_ch = max(sorted(set(chs)), key=chs.count)

        out = {}
        for nm in defs:
            info = ideal_info[nm]
            idl_m = float(info["idl"][sub_idx].mean())
            tun_m = float(info["cov_tun"][sub_idx].mean())
            base_m = float(info["cov_base"][sub_idx].mean())
            pv_m = float(info["cov_pv"][sub_idx].mean())
            r75_m = float(info["cov_75"][sub_idx].mean())
            debt_m = float(info["dd"][sub_idx].mean())
            debt_pct = float(100.0 * debt_m / idl_m) if idl_m > 0 else 0.0

            mos_vals = [float(get_cov(nm, b)[ev].mean()) for b, ev in zip(mos_bs, ev_masks)]
            tun_vals = [float(info["cov_tun"][ev].mean()) for ev in ev_masks]
            pv_vals = [float(info["cov_pv"][ev].mean()) for ev in ev_masks]
            mos_m = float(np.mean(mos_vals))
            d_mt = float(np.mean([m - t for m, t in zip(mos_vals, tun_vals)]))
            d_mp = float(np.mean([m - p for m, p in zip(mos_vals, pv_vals)]))

            repaid = {}
            if debt_m > 0:
                repaid = dict(
                    mosaic_pct=float(100.0 * (mos_m - tun_m) / debt_m),
                    mosaic_pct_halving_diff=float(100.0 * d_mt / debt_m),
                    plain_rewrites_pct=float(100.0 * (pv_m - tun_m) / debt_m),
                    rewrites_075_pct=float(100.0 * (r75_m - tun_m) / debt_m),
                )
            out[nm] = dict(
                judge=info["judge"],
                nC=info["nC"],
                P=int(NS),
                modal_choice=modal_ch,
                base=base_m,
                tuned=tun_m,
                ideal_R8=idl_m,
                debt=debt_m,
                debt_se=_ci_se(boot[nm]["debt"])["se"],
                debt_ci=_ci_se(boot[nm]["debt"])["ci"],
                debt_pct=debt_pct,
                debt_pct_se=_ci_se(boot[nm]["debt_pct"])["se"],
                debt_pct_ci=_ci_se(boot[nm]["debt_pct"])["ci"],
                plain_rewrites=pv_m,
                rewrites_075=r75_m,
                mosaic=mos_m,
                mosaic_se=_ci_se(boot[nm]["mos"])["se"],
                mosaic_ci=_ci_se(boot[nm]["mos"])["ci"],
                mosaic_minus_tuned=d_mt,
                mosaic_minus_tuned_se=_ci_se(boot[nm]["mos_minus_tun"])["se"],
                mosaic_minus_tuned_ci=_ci_se(boot[nm]["mos_minus_tun"])["ci"],
                mosaic_minus_plain_rewrites=d_mp,
                mosaic_minus_plain_rewrites_se=_ci_se(boot[nm]["mos_minus_pv"])["se"],
                mosaic_minus_plain_rewrites_ci=_ci_se(boot[nm]["mos_minus_pv"])["ci"],
                repaid=repaid,
            )
        return out

    # Evaluate ALL 150 prompts AND RESTRICTED (base >= 8 correct under THAT judge)
    all_out = eval_subset("all", np.arange(P))
    res_out = {}
    # Group definitions by their restricted index set so we run the exact same halvings per judge
    by_sub = {}
    for nm in defs:
        key = tuple(ideal_info[nm]["sub_res"].tolist())
        by_sub.setdefault(key, []).append(nm)
    for key, nms in by_sub.items():
        sub_idx = np.array(key, dtype=int)
        if len(sub_idx) < 10:
            continue
        sub_res = eval_subset(f"res_{len(sub_idx)}", sub_idx)
        for nm in nms:
            res_out[nm] = sub_res[nm]

    # Sanity checks against debt.json and tab2_uniform.json
    sanity = {}
    if os.path.exists(DEBT_REF_PATH):
        dref = json.load(open(DEBT_REF_PATH))["debt"]
        for dkey, our_nm in ((cfg["debt_key"], "main"), (cfg["debt_st_key"], "st_main")):
            if dkey in dref and our_nm in all_out:
                for sub_nm, our_dict in (("all", all_out[our_nm]), ("restricted", res_out.get(our_nm))):
                    if our_dict is None:
                        continue
                    rb = dref[dkey]["per_k"]["8"][sub_nm]
                    sanity[f"debt_json|{dkey}|{sub_nm}"] = dict(
                        ref_P=rb["P"],
                        our_P=our_dict["P"],
                        ref_ideal=rb["ideal"],
                        our_ideal=our_dict["ideal_R8"],
                        diff_ideal=our_dict["ideal_R8"] - rb["ideal"],
                        ref_tuned=rb["tuned"],
                        our_tuned=our_dict["tuned"],
                        diff_tuned=our_dict["tuned"] - rb["tuned"],
                        ref_debt=rb["debt"],
                        our_debt=our_dict["debt"],
                        diff_debt=our_dict["debt"] - rb["debt"],
                    )
    if os.path.exists(TAB2_REF_PATH):
        t2 = json.load(open(TAB2_REF_PATH)).get(cfg["tab2_name"])
        if t2:
            t2m = t2["per_view"]["a"]["mosaic"]
            sanity["tab2_all_mosaic"] = dict(
                ref_cov=t2m["cov"],
                our_cov=all_out["main"]["mosaic"],
                diff_cov=all_out["main"]["mosaic"] - t2m["cov"],
                ref_choice=t2m["choice"],
                our_choice=all_out["main"]["modal_choice"],
            )
            t2db = t2.get("debt_restricted")
            if t2db and "main" in res_out:
                sanity["tab2_restricted_repaid"] = dict(
                    ref_debt=t2db["debt"],
                    our_debt=res_out["main"]["debt"],
                    ref_mosaic_repaid_pct=t2db["repaid_pct_view_a"]["MOSAIC (1x NFE)"],
                    our_mosaic_repaid_pct=res_out["main"]["repaid"].get("mosaic_pct"),
                )

    return dict(
        name=cfg["name"],
        P_total=P,
        menu_size=M,
        definitions=list(defs.keys()),
        skipped=skipped,
        missing_dreamsim=miss_ds,
        sanity=sanity,
        all_prompts=all_out,
        restricted=res_out,
    )


def render_md(results):
    lines = [
        "# Task 1C: Colour-Free & Perceptual Debt Repaid (`k = 8`, uniform menu, view `a`)",
        "",
        "Choices are made on the selection half under the **MAIN** definition (`GenEval detector + layout x colour`, `acc >= tuned - 2 pts`), then scored on the held-out half under each definition (50 halvings; paired prompt bootstrap `B = 300 x 2`, choices re-made).",
        "",
    ]
    for r in results:
        lines += [f"## {r['name']} (`P = {r['P_total']}`, menu = {r['menu_size']})", ""]
        if r["skipped"]:
            lines.append("Skipped definitions: " + "; ".join(f"`{k}` ({v})" for k, v in r["skipped"].items()))
            lines.append("")
        if r["missing_dreamsim"]:
            lines.append(f"Missing `emb_dreamsim.npz` count: **{len(r['missing_dreamsim'])}/{r['menu_size']}**")
            lines.append("")
        if r["sanity"]:
            lines.append("Sanity checks:")
            for k, v in r["sanity"].items():
                if "diff_debt" in v:
                    lines.append(f"- `{k}`: P {v['our_P']} vs {v['ref_P']}, ideal Δ={v['diff_ideal']:+.5f}, tuned Δ={v['diff_tuned']:+.5f}, debt Δ={v['diff_debt']:+.5f}")
                elif "diff_cov" in v:
                    lines.append(f"- `{k}`: MOSAIC {v['our_cov']:.4f} vs {v['ref_cov']:.4f} (Δ={v['diff_cov']:+.4f}), choice `{v['our_choice']}` vs `{v['ref_choice']}`")
                else:
                    lines.append(f"- `{k}`: debt {v['our_debt']:.4f} vs {v['ref_debt']:.4f}, MOSAIC repaid {v['our_mosaic_repaid_pct']:.1f}% vs {v['ref_mosaic_repaid_pct']:.1f}%")
            lines.append("")

        for subset_label, data_dict in (("All 150 prompts", r["all_prompts"]), ("Restricted prompts (base >= 8 correct)", r["restricted"])):
            lines += [
                f"### {subset_label}",
                "",
                "| def | nC | P | base | tuned | ideal R_8 | debt (debt%) | plain RW | RW@0.75 | MOSAIC | MOSAIC − tuned [95% CI] | MOSAIC − plain RW [95% CI] | % repaid (MOSAIC / RW / RW@0.75) |",
                "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
            ]
            for nm, x in data_dict.items():
                rp = x["repaid"]
                rp_str = f"{rp['mosaic_pct']:.0f}% / {rp['plain_rewrites_pct']:.0f}% / {rp['rewrites_075_pct']:.0f}%" if rp else "--"
                lines.append(
                    f"| `{nm}` | {x['nC']} | {x['P']} | {x['base']:.2f} | {x['tuned']:.2f} | {x['ideal_R8']:.2f} | "
                    f"{x['debt']:.2f} ({x['debt_pct']:.0f}%) | {x['plain_rewrites']:.2f} | {x['rewrites_075']:.2f} | {x['mosaic']:.2f} | "
                    f"{x['mosaic_minus_tuned']:+.2f} ± {x['mosaic_minus_tuned_se']:.2f} [{x['mosaic_minus_tuned_ci'][0]:+.2f}, {x['mosaic_minus_tuned_ci'][1]:+.2f}] | "
                    f"{x['mosaic_minus_plain_rewrites']:+.2f} ± {x['mosaic_minus_plain_rewrites_se']:.2f} [{x['mosaic_minus_plain_rewrites_ci'][0]:+.2f}, {x['mosaic_minus_plain_rewrites_ci'][1]:+.2f}] | "
                    f"{rp_str} |"
                )
            lines.append("")
    return "\n".join(lines)


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    all_res = []
    for cfg in MODELS:
        r = run_model(cfg)
        all_res.append(r)
        for k, v in r["sanity"].items():
            print(f"  [sanity {cfg['name']}] {k}: {v}", flush=True)
        for sub_nm, d in (("ALL", r["all_prompts"]), ("RES", r["restricted"])):
            print(f"  [{cfg['name']} {sub_nm}]", flush=True)
            for nm, x in d.items():
                rp = x["repaid"].get("mosaic_pct", float("nan"))
                print(
                    f"    {nm:12s} (nC={x['nC']:2d}, P={x['P']:3d}): tuned={x['tuned']:.2f} ideal={x['ideal_R8']:.2f} debt={x['debt']:.2f} ({x['debt_pct']:.0f}%) "
                    f"mos={x['mosaic']:.2f} d_tun={x['mosaic_minus_tuned']:+.2f} d_pv={x['mosaic_minus_plain_rewrites']:+.2f} repaid={rp:.0f}%",
                    flush=True,
                )

    json.dump(all_res, open(os.path.join(OUT_DIR, "colourfree_debt.json"), "w"), indent=1)
    open(os.path.join(OUT_DIR, "colourfree_debt.md"), "w").write(render_md(all_res) + "\n")
    print(f"[cf_debt] Wrote {OUT_DIR}/colourfree_debt.{{json,md}}", flush=True)


if __name__ == "__main__":
    main()
