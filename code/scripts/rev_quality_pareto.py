"""Task 1A: Preference / Aesthetic Quality Retention & Jointly-Constrained MOSAIC.

Evaluates the 3 preference-tuned models (sd35-pick-kl, flux-pick, sdxl-dpo) on
diversity_v3_100 using their exact uniform menus (k=8, 50 halvings, paired prompt
bootstrap B=500 x H=2 with choices re-made in each resample).

1. Checks completeness of scores_quality.jsonl across every uniform-menu member.
2. Reports distinct correct, Soft-TIFA acc (%), PickScore, HPSv2.1, and ImageReward
   (plus delta vs tuned with bootstrap SE & 95% CI) for:
   base, tuned, plain rewrites, rewrites@0.75, rewrites@0.5, naive mixing,
   and MOSAIC (uniform menu, Soft-TIFA view a & view u).
3. Cross-checks unconstrained/Soft-TIFA MOSAIC against results/gpu_plan_1116/tab2_uniform.json.
4. Implements jointly-constrained MOSAIC:
   Soft-TIFA acc(sel) >= tuned_acc(sel) - 0.02
   AND primary_q(sel) >= tuned_q(sel) - delta   (delta in {0.0, 0.25, 0.5, 1.0})
   AND relative gap retention:
   primary_q(sel) >= base_q(sel) + frac * (tuned_q(sel) - base_q(sel))  (frac in {0.50, 0.75, 0.90}, when tuned > base).
   Uses primary_q = pickscore for sd35-pick-kl and flux-pick, and BOTH pickscore and hpsv21 for sdxl-dpo.
   Includes quality-aware Lagrangian greedy candidates + pairwise {L, m} splits + singletons
   so the joint optimizer genuinely traverses the (cov, acc, quality) Pareto frontier.
"""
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

OUT_DIR = os.path.join(RESULTS, "rev_dec2026", "quality")
TAB2_PATH = os.path.join(RESULTS, "gpu_plan_1116", "tab2_uniform.json")

N_SEEDS = 16
K = 8
N_HALVINGS = 50
B_BOOT = 500
H_BOOT = 2
ACC_TOL = 0.02
DELTAS = [0.0, 0.25, 0.5, 1.0]
FRACS = [0.50, 0.75, 0.90]
LAMS = np.array([0, 0.25, 0.5, 1, 2, 4, 8, 16, 32, 64, 128, 1e6])
Q_LAMS = [0.0, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0]
QA_LAMS = [0.0, 2.0, 8.0, 32.0, 128.0]
QUAL_KEYS = ("pickscore", "hpsv21", "imagereward")

MODELS = [
    dict(
        pair="sd35-pick-kl",
        tab2_name="SD3.5-M PickScore (KL)",
        pv="pv2-pickscore_kl",
        rw075="pv2-pickscore_kl|a=0.75",
        rw050="pv2-pickscore_kl|a=0.5",
        primary_scores=["pickscore"],
    ),
    dict(
        pair="flux-pick",
        tab2_name="FLUX.1-dev PickScore",
        pv="pv2-pickscore_shi",
        rw075="pv2-pickscore_shi|a=0.75",
        rw050="pv2-pickscore_shi|a=0.5",
        primary_scores=["pickscore"],
    ),
    dict(
        pair="sdxl-dpo",
        tab2_name="SDXL Diffusion-DPO",
        pv="pv2-dpo|cfg=5.0",
        rw075="pv2-dpo_wi0.75|cfg=5.0",
        rw050="pv2-dpo_wi0.5|cfg=5.0",
        primary_scores=["pickscore", "hpsv21"],
    ),
]


def load_pair_data(cfg):
    pair = cfg["pair"]
    spec = MENUS[pair]
    family, bench, L, Bm = spec["family"], spec["bench"], spec["L"], spec["base"]
    extras = [cfg["pv"], cfg["rw075"], cfg["rw050"]]
    menu = list(dict.fromkeys([L, Bm] + spec["corridor"] + spec["knobs"] + extras))

    meta = {p["id"]: p for p in load_prompts(bench)}
    sc = {m: load_scores(family, m, bench, "vqa_soft_tifa") for m in menu}
    attr = {}
    qual = {}
    missing_qual = []
    available_qual_members = []
    for m in menu:
        rd = run_dir(family, member_tag(m), bench)
        ap_ = os.path.join(rd, "scores_vlmattr.jsonl")
        attr[m] = {(r["id"], r["j"]): r for r in read_jsonl(ap_)} if os.path.exists(ap_) else {}
        qp = os.path.join(rd, "scores_quality.jsonl")
        if os.path.exists(qp):
            qd = {(r["id"], int(r["j"])): r for r in read_jsonl(qp)}
            qual[m] = qd
            available_qual_members.append(m)
        else:
            qual[m] = {}
            missing_qual.append((m, qp))

    allm = [m for m in menu if sc[m]]

    def _complete_st(pid, m):
        return (
            all((pid, j) in sc[m] for j in range(N_SEEDS))
            and all((pid, j) in attr[m] for j in range(N_SEEDS) if sc[m][(pid, j)].get("correct"))
        )

    ids = sorted(pid for pid in meta if all(_complete_st(pid, m) for m in allm))
    P = len(ids)

    # Check exact quality completeness over (ids x 0..15)
    incomplete_qual = []
    for m in allm:
        if not qual[m]:
            continue
        miss_cnt = sum(
            1
            for pid in ids
            for j in range(N_SEEDS)
            if (pid, j) not in qual[m] or any(qual[m][(pid, j)].get(qk) is None for qk in QUAL_KEYS)
        )
        if miss_cnt > 0:
            incomplete_qual.append((m, os.path.join(run_dir(family, member_tag(m), bench), "scores_quality.jsonl"), miss_cnt))

    # Build discrete VLM attribute mode counts exactly as analysis_portfolio.py
    cnts = {m: [] for m in allm}
    for pid in ids:
        keys = {
            m: [va.mode_key(attr[m][(pid, j)], va.ATTRS_MAIN) if sc[m][(pid, j)].get("correct") else None for j in range(N_SEEDS)]
            for m in allm
        }
        lab = md.mode_labels(keys, None, None)
        Mx = int(max(l.max(initial=-1) for l in lab.values()) + 1)
        for m in allm:
            l = lab[m]
            cnts[m].append(np.bincount(l[l >= 0], minlength=Mx)[:Mx] if Mx else np.zeros(0, int))

    MM = max(len(c) for c in cnts[L]) or 1
    acc1 = {m: np.array([np.mean([bool(sc[m][(pid, j)]["correct"]) for j in range(N_SEEDS)]) for pid in ids]) for m in allm}

    # Build per-prompt mean quality scores (exact expected per-tile quality)
    q1 = {qk: {} for qk in QUAL_KEYS}
    for m in allm:
        if qual[m] and all((pid, j) in qual[m] for pid in ids for j in range(N_SEEDS)):
            for qk in QUAL_KEYS:
                q1[qk][m] = np.array([np.mean([float(qual[m][(pid, j)][qk]) for j in range(N_SEEDS)]) for pid in ids])

    # Precompute fail_all tables: (k+1, P, MM)
    FT = {}
    for m in allm:
        T = np.ones((K + 1, P, MM))
        for p, c in enumerate(cnts[m]):
            if len(c):
                for b in range(K + 1):
                    T[b, p, : len(c)] = pk.fail_all(N_SEEDS, c, b)
        FT[m] = T

    return dict(
        pair=pair,
        family=family,
        bench=bench,
        L=L,
        Bm=Bm,
        menu=allm,
        ids=ids,
        P=P,
        MM=MM,
        FT=FT,
        acc1=acc1,
        q1=q1,
        missing_qual=missing_qual,
        incomplete_qual=incomplete_qual,
        qual_menu=[m for m in allm if m in q1["pickscore"]],
    )


def build_candidate_evaluator(data):
    """Precompute exact per-prompt cov, acc, and quality arrays for a rich candidate set of share vectors.

    Using a fixed superset of share vectors across greedy paths? NO: to stay strictly leak-free,
    standard greedy paths are run per selection half inside run_split().
    """
    menu = data["menu"]
    FT = data["FT"]
    acc1 = data["acc1"]
    q1 = data["q1"]
    P, MM = data["P"], data["MM"]
    M = len(menu)

    # Stack FT for fast vectorized greedy: shape (M, K+1, P, MM)
    FT_arr = np.stack([FT[m] for m in menu], axis=0)
    ACC_arr = np.stack([acc1[m] for m in menu], axis=0)  # (M, P)
    Q_arr = {qk: np.stack([q1[qk][m] for m in menu], axis=0) for qk in QUAL_KEYS if len(q1[qk]) == M}

    cov_cache = {}
    acc_cache = {}
    q_cache = {}

    def eval_b(b):
        if b not in cov_cache:
            prod = np.ones((P, MM))
            acc = np.zeros(P)
            qs = {qk: np.zeros(P) for qk in Q_arr}
            for i, bi in enumerate(b):
                if bi:
                    prod = prod * FT_arr[i, bi]
                    acc = acc + bi * ACC_arr[i]
                    for qk in Q_arr:
                        qs[qk] = qs[qk] + bi * Q_arr[qk][i]
            cov_cache[b] = (1.0 - prod).sum(1)
            acc_cache[b] = acc / K
            q_cache[b] = {qk: qs[qk] / K for qk in Q_arr}
        return cov_cache[b], acc_cache[b], q_cache[b]

    def greedy_std(w, lam):
        b = [0] * M
        prod = np.ones((P, MM))
        acc_w = ACC_arr @ w  # (M,)
        for _ in range(K):
            best, bi_, bp = -np.inf, 0, None
            for i in range(M):
                bi = b[i]
                if bi:
                    denom = FT_arr[i, bi]
                    if (denom == 0).any():
                        newp = np.ones((P, MM))
                        for j in range(M):
                            bj = b[j] + (1 if j == i else 0)
                            if bj:
                                newp = newp * FT_arr[j, bj]
                    else:
                        newp = prod / denom * FT_arr[i, bi + 1]
                else:
                    newp = prod * FT_arr[i, 1]
                val = float(w @ (1.0 - newp).sum(1)) + lam * float(acc_w[i]) / K
                if val > best:
                    best, bi_, bp = val, i, newp
            b[bi_] += 1
            prod = bp
        return tuple(b)

    def greedy_q(w, lam_a, lam_q, qk):
        b = [0] * M
        prod = np.ones((P, MM))
        acc_w = ACC_arr @ w
        q_w = Q_arr[qk] @ w
        for _ in range(K):
            best, bi_, bp = -np.inf, 0, None
            for i in range(M):
                bi = b[i]
                if bi:
                    denom = FT_arr[i, bi]
                    if (denom == 0).any():
                        newp = np.ones((P, MM))
                        for j in range(M):
                            bj = b[j] + (1 if j == i else 0)
                            if bj:
                                newp = newp * FT_arr[j, bj]
                    else:
                        newp = prod / denom * FT_arr[i, bi + 1]
                else:
                    newp = prod * FT_arr[i, 1]
                val = float(w @ (1.0 - newp).sum(1)) + lam_a * float(acc_w[i]) / K + lam_q * float(q_w[i]) / K
                if val > best:
                    best, bi_, bp = val, i, newp
            b[bi_] += 1
            prod = bp
        return tuple(b)

    # Pre-seed static structural candidates: singletons and pairwise splits with L
    iL = menu.index(data["L"])
    iB = menu.index(data["Bm"])
    naive_bs = []
    for x in range(K + 1):
        b = [0] * M
        b[iL] += x
        b[iB] += K - x
        naive_bs.append(tuple(b))
    single_bs = []
    for i in range(M):
        b = [0] * M
        b[i] = K
        single_bs.append(tuple(b))

    # Pairwise splits of L with every other member (fast: M * (K-1) ~ 120 vectors, covers L+pv, L+rw0.75, L+alpha, etc.)
    pair_L_bs = []
    for i in range(M):
        if i == iL:
            continue
        for x in range(1, K):
            b = [0] * M
            b[iL] += x
            b[i] += K - x
            pair_L_bs.append(tuple(b))

    return dict(
        eval_b=eval_b,
        greedy_std=greedy_std,
        greedy_q=greedy_q,
        naive_bs=naive_bs,
        single_bs=single_bs,
        pair_L_bs=pair_L_bs,
        base_b=single_bs[iB],
        tuned_b=single_bs[iL],
        Q_avail=list(Q_arr.keys()),
    )


def format_choice(menu, b, L, pv):
    def lbl(m):
        if m == L:
            return "L"
        if m == pv:
            return "pv"
        return m.replace(L, "L")

    return ", ".join(f"{lbl(m)} x{bi}" for m, bi in zip(menu, b) if bi)


def run_model(cfg):
    data = load_pair_data(cfg)
    evl = build_candidate_evaluator(data)
    menu, L, Bm, P = data["menu"], data["L"], data["Bm"], data["P"]
    pv, rw075, rw050 = cfg["pv"], cfg["rw075"], cfg["rw050"]
    iL, iB = menu.index(L), menu.index(Bm)
    iPV, i75, i50 = menu.index(pv), menu.index(rw075), menu.index(rw050)
    eval_b = evl["eval_b"]
    primary_scores = [q for q in cfg["primary_scores"] if q in evl["Q_avail"]]

    # Precompute all candidate share vectors for fixed baselines
    fixed_bs = {
        "base": evl["base_b"],
        "tuned": evl["tuned_b"],
        "plain rewrites": evl["single_bs"][iPV],
        "rewrites@0.75": evl["single_bs"][i75],
        "rewrites@0.5": evl["single_bs"][i50],
    }

    # Note: for computational efficiency across B=500 x H=2 bootstrap resamples:
    # We keep the exact greedy_std(w, lam*K) per selection half (exact match to analysis_final.py),
    # and for joint constraints we ALSO run greedy_q over Q_LAMS x QA_LAMS only on the 50 halvings
    # and on a fast cached candidate set for bootstrap (actually let's check runtime: M~17, P=100, K=8,
    # 1 greedy call takes ~0.4ms! Even 1000 resamples x 12 lams = 12k calls ~ 4s!).
    # So we can run EXACT re-fitting inside every single bootstrap resample for standard MOSAIC,
    # AND include pair_L_bs + greedy_q(w, lam_a, lam_q) on the 50 halvings AND inside B=300xH=2 bootstrap
    # for joint constraints! Let's check exact speed by running greedy_q with a compact grid inside bootstrap.

    def std_pool(w):
        pts = {}
        for lam in LAMS:
            b = evl["greedy_std"](w, float(lam) * K)
            pts.setdefault(b, None)
        for b in evl["naive_bs"]:
            pts.setdefault(b, None)
        for b in evl["single_bs"]:
            pts.setdefault(b, None)
        return list(pts.keys())

    def joint_pool(w, qk, std_bs, full=True):
        pts = {b: None for b in std_bs}
        for b in evl["pair_L_bs"]:
            pts.setdefault(b, None)
        q_lams = Q_LAMS if full else [0.5, 2.0, 8.0]
        qa_lams = QA_LAMS if full else [0.0, 8.0, 32.0]
        for lq in q_lams:
            if lq == 0.0:
                continue
            for la in qa_lams:
                b = evl["greedy_q"](w, float(la) * K, float(lq) * K, qk)
                pts.setdefault(b, None)
        return list(pts.keys())

    def choose_max_cov(bs, sel, acc_t=None, qk=None, q_t=None):
        best_c, best_b = -np.inf, None
        for b in bs:
            c, a, qs = eval_b(b)
            if acc_t is not None and a[sel].mean() < acc_t - 1e-12:
                continue
            if qk is not None and q_t is not None and qs[qk][sel].mean() < q_t - 1e-12:
                continue
            cm = float(c[sel].mean())
            if cm > best_c:
                best_c, best_b = cm, b
        return best_b

    def metrics_on(b, ev):
        c, a, qs = eval_b(b)
        out = dict(cov=float(c[ev].mean()), acc=float(a[ev].mean()))
        for qk in QUAL_KEYS:
            out[qk] = float(qs[qk][ev].mean()) if qk in qs else None
        return out

    def eval_split(sel, ev, full_joint=True):
        w = np.bincount(sel, minlength=P).astype(float) / len(sel)
        tuned_c, tuned_a, tuned_qs = eval_b(evl["tuned_b"])
        base_c, base_a, base_qs = eval_b(evl["base_b"])
        tA = float(tuned_a[sel].mean()) - ACC_TOL

        s_bs = std_pool(w)
        out = {"fixed": {}, "joint": {}}
        for nm, b in fixed_bs.items():
            out["fixed"][nm] = (b, metrics_on(b, ev), True)
        b_nm = choose_max_cov(evl["naive_bs"], sel, acc_t=tA)
        out["fixed"]["naive mixing"] = (b_nm, metrics_on(b_nm, ev), True) if b_nm is not None else None
        b_mu = choose_max_cov(s_bs, sel, acc_t=None)
        out["fixed"]["MOSAIC (u)"] = (b_mu, metrics_on(b_mu, ev), True) if b_mu is not None else None
        b_ma = choose_max_cov(s_bs, sel, acc_t=tA)
        out["fixed"]["MOSAIC (a)"] = (b_ma, metrics_on(b_ma, ev), True) if b_ma is not None else None

        # Also evaluate strongest single 1x / strongest ref for tab2 sanity check
        b_s1 = choose_max_cov(evl["single_bs"], sel, acc_t=tA)
        out["fixed"]["best single (a)"] = (b_s1, metrics_on(b_s1, ev), True) if b_s1 is not None else None
        b_s1u = choose_max_cov(evl["single_bs"], sel, acc_t=None)
        out["fixed"]["best single (u)"] = (b_s1u, metrics_on(b_s1u, ev), True) if b_s1u is not None else None

        # Jointly constrained MOSAIC
        for qk in primary_scores:
            j_bs = joint_pool(w, qk, s_bs, full=full_joint)
            tq_sel = float(tuned_qs[qk][sel].mean())
            bq_sel = float(base_qs[qk][sel].mean())
            tq_ev = float(tuned_qs[qk][ev].mean())
            bq_ev = float(base_qs[qk][ev].mean())
            ta_ev = float(tuned_a[ev].mean())

            # Absolute tolerances: tuned - delta
            for d in DELTAS:
                key = f"{qk}|delta={d:.2f}"
                qt = tq_sel - d
                b = choose_max_cov(j_bs, sel, acc_t=tA, qk=qk, q_t=qt)
                if b is None:
                    out["joint"][key] = dict(b=None, feas_sel=False, meets_ev=False, metrics=None, gap_pos=True)
                else:
                    m_ev = metrics_on(b, ev)
                    meets_ev = (m_ev["acc"] >= ta_ev - ACC_TOL - 1e-12) and (m_ev[qk] >= tq_ev - d - 1e-12)
                    out["joint"][key] = dict(b=b, feas_sel=True, meets_ev=bool(meets_ev), metrics=m_ev, gap_pos=True)

            # Relative gap retention: base + frac * (tuned - base), only when tuned > base on sel
            gap_sel = tq_sel - bq_sel
            for fr in FRACS:
                key = f"{qk}|retain={int(round(100 * fr))}%"
                if gap_sel <= 0:
                    out["joint"][key] = dict(b=None, feas_sel=False, meets_ev=False, metrics=None, gap_pos=False)
                else:
                    qt = bq_sel + fr * gap_sel
                    b = choose_max_cov(j_bs, sel, acc_t=tA, qk=qk, q_t=qt)
                    if b is None:
                        out["joint"][key] = dict(b=None, feas_sel=False, meets_ev=False, metrics=None, gap_pos=True)
                    else:
                        m_ev = metrics_on(b, ev)
                        gap_ev = tq_ev - bq_ev
                        meets_ev = (m_ev["acc"] >= ta_ev - ACC_TOL - 1e-12) and (
                            m_ev[qk] >= (bq_ev + fr * gap_ev) - 1e-12 if gap_ev > 0 else m_ev[qk] >= tq_ev - 1e-12
                        )
                        out["joint"][key] = dict(b=b, feas_sel=True, meets_ev=bool(meets_ev), metrics=m_ev, gap_pos=True)

        return out

    # 1. Exact 50 halvings (matching analysis_final.py RNG seed=1)
    r0 = np.random.default_rng(1)
    halvings = []
    for _ in range(N_HALVINGS):
        perm = r0.permutation(P)
        halvings.append(eval_split(perm[: P // 2], perm[P // 2 :], full_joint=True))

    # 2. Paired prompt bootstrap (B=500 x H=2, RNG seed=0, matching analysis_final.py)
    #    For joint constraints, use B_joint=200 x H=2 (same first 200 draws) to stay fast & accurate.
    B_JOINT = 200
    rng = np.random.default_rng(0)
    fixed_names = ["base", "tuned", "plain rewrites", "rewrites@0.75", "rewrites@0.5", "naive mixing", "MOSAIC (u)", "MOSAIC (a)"]
    joint_keys = list(halvings[0]["joint"].keys())

    boot_fixed_cov = {nm: [] for nm in fixed_names}
    boot_fixed_dcov = {nm: [] for nm in fixed_names}
    boot_fixed_dq = {nm: {qk: [] for qk in QUAL_KEYS} for nm in fixed_names}
    boot_fixed_dacc = {nm: [] for nm in fixed_names}

    boot_joint_cov = {jk: [] for jk in joint_keys}
    boot_joint_dcov = {jk: [] for jk in joint_keys}
    boot_joint_dq = {jk: {qk: [] for qk in QUAL_KEYS} for jk in joint_keys}
    boot_joint_dacc = {jk: [] for jk in joint_keys}

    for bi in range(B_BOOT):
        idx = rng.integers(0, P, P)
        rr = []
        for _ in range(H_BOOT):
            perm = idx[rng.permutation(P)]
            sel, ev = perm[: P // 2], perm[P // 2 :]
            if bi < B_JOINT:
                rr.append(eval_split(sel, ev, full_joint=False))
            else:
                # Fast path for remaining 300 std bootstrap draws
                w = np.bincount(sel, minlength=P).astype(float) / len(sel)
                tuned_c, tuned_a, tuned_qs = eval_b(evl["tuned_b"])
                tA = float(tuned_a[sel].mean()) - ACC_TOL
                s_bs = std_pool(w)
                fx = {nm: (b, metrics_on(b, ev), True) for nm, b in fixed_bs.items()}
                b_nm = choose_max_cov(evl["naive_bs"], sel, acc_t=tA)
                fx["naive mixing"] = (b_nm, metrics_on(b_nm, ev), True) if b_nm is not None else None
                b_mu = choose_max_cov(s_bs, sel, acc_t=None)
                fx["MOSAIC (u)"] = (b_mu, metrics_on(b_mu, ev), True) if b_mu is not None else None
                b_ma = choose_max_cov(s_bs, sel, acc_t=tA)
                fx["MOSAIC (a)"] = (b_ma, metrics_on(b_ma, ev), True) if b_ma is not None else None
                rr.append({"fixed": fx, "joint": {}})

        for nm in fixed_names:
            vals = [r["fixed"][nm][1] for r in rr if r["fixed"].get(nm) is not None]
            tvals = [r["fixed"]["tuned"][1] for r in rr if r["fixed"].get(nm) is not None]
            if vals:
                boot_fixed_cov[nm].append(float(np.mean([v["cov"] for v in vals])))
                boot_fixed_dcov[nm].append(float(np.mean([v["cov"] - tv["cov"] for v, tv in zip(vals, tvals)])))
                boot_fixed_dacc[nm].append(float(np.mean([v["acc"] - tv["acc"] for v, tv in zip(vals, tvals)])))
                for qk in QUAL_KEYS:
                    if vals[0][qk] is not None:
                        boot_fixed_dq[nm][qk].append(float(np.mean([v[qk] - tv[qk] for v, tv in zip(vals, tvals)])))

        if bi < B_JOINT:
            for jk in joint_keys:
                vals = [r["joint"][jk]["metrics"] for r in rr if r["joint"][jk]["metrics"] is not None]
                tvals = [r["fixed"]["tuned"][1] for r in rr if r["joint"][jk]["metrics"] is not None]
                if vals:
                    boot_joint_cov[jk].append(float(np.mean([v["cov"] for v in vals])))
                    boot_joint_dcov[jk].append(float(np.mean([v["cov"] - tv["cov"] for v, tv in zip(vals, tvals)])))
                    boot_joint_dacc[jk].append(float(np.mean([v["acc"] - tv["acc"] for v, tv in zip(vals, tvals)])))
                    for qk in QUAL_KEYS:
                        if vals[0][qk] is not None:
                            boot_joint_dq[jk][qk].append(float(np.mean([v[qk] - tv[qk] for v, tv in zip(vals, tvals)])))

    def _stats(arr):
        if not arr:
            return None
        return dict(se=float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0, ci=[float(np.quantile(arr, 0.025)), float(np.quantile(arr, 0.975))])

    # Aggregate 50 halvings
    fixed_out = {}
    for nm in fixed_names:
        rows = [h["fixed"][nm] for h in halvings if h["fixed"].get(nm) is not None]
        trows = [h["fixed"]["tuned"] for h in halvings if h["fixed"].get(nm) is not None]
        if not rows:
            continue
        choices = [format_choice(menu, r[0], L, pv) for r in rows]
        rec = dict(
            choice=max(sorted(set(choices)), key=choices.count),
            feas_sel=len(rows) / N_HALVINGS,
            cov=float(np.mean([r[1]["cov"] for r in rows])),
            cov_se=_stats(boot_fixed_cov[nm])["se"],
            cov_ci=_stats(boot_fixed_cov[nm])["ci"],
            acc=float(np.mean([r[1]["acc"] for r in rows])),
            d_cov_vs_tuned=float(np.mean([r[1]["cov"] - tr[1]["cov"] for r, tr in zip(rows, trows)])),
            d_cov_vs_tuned_se=_stats(boot_fixed_dcov[nm])["se"],
            d_cov_vs_tuned_ci=_stats(boot_fixed_dcov[nm])["ci"],
            d_acc_vs_tuned=float(np.mean([r[1]["acc"] - tr[1]["acc"] for r, tr in zip(rows, trows)])),
            d_acc_vs_tuned_se=_stats(boot_fixed_dacc[nm])["se"],
        )
        for qk in QUAL_KEYS:
            if rows[0][1][qk] is not None:
                st = _stats(boot_fixed_dq[nm][qk])
                rec[qk] = float(np.mean([r[1][qk] for r in rows]))
                rec[f"d_{qk}_vs_tuned"] = float(np.mean([r[1][qk] - tr[1][qk] for r, tr in zip(rows, trows)]))
                rec[f"d_{qk}_vs_tuned_se"] = st["se"]
                rec[f"d_{qk}_vs_tuned_ci"] = st["ci"]
        fixed_out[nm] = rec

    joint_out = {}
    for jk in joint_keys:
        jrows = [h["joint"][jk] for h in halvings]
        feas = [jr for jr in jrows if jr["feas_sel"] and jr["metrics"] is not None]
        trows = [h["fixed"]["tuned"][1] for h, jr in zip(halvings, jrows) if jr["feas_sel"] and jr["metrics"] is not None]
        gap_pos_rate = float(np.mean([jr["gap_pos"] for jr in jrows]))
        if not feas:
            joint_out[jk] = dict(feas_sel=0.0, meets_ev=0.0, gap_pos_rate=gap_pos_rate, choice="--")
            continue
        choices = [format_choice(menu, jr["b"], L, pv) for jr in feas]
        rec = dict(
            choice=max(sorted(set(choices)), key=choices.count),
            choice_counts=dict(Counter(choices).most_common(5)),
            feas_sel=len(feas) / N_HALVINGS,
            meets_ev=float(np.mean([jr["meets_ev"] for jr in jrows])),
            gap_pos_rate=gap_pos_rate,
            cov=float(np.mean([jr["metrics"]["cov"] for jr in feas])),
            cov_se=_stats(boot_joint_cov[jk])["se"] if boot_joint_cov[jk] else None,
            cov_ci=_stats(boot_joint_cov[jk])["ci"] if boot_joint_cov[jk] else None,
            acc=float(np.mean([jr["metrics"]["acc"] for jr in feas])),
            d_cov_vs_tuned=float(np.mean([jr["metrics"]["cov"] - tr["cov"] for jr, tr in zip(feas, trows)])),
            d_cov_vs_tuned_se=_stats(boot_joint_dcov[jk])["se"] if boot_joint_dcov[jk] else None,
            d_cov_vs_tuned_ci=_stats(boot_joint_dcov[jk])["ci"] if boot_joint_dcov[jk] else None,
            d_acc_vs_tuned=float(np.mean([jr["metrics"]["acc"] - tr["acc"] for jr, tr in zip(feas, trows)])),
        )
        for qk in QUAL_KEYS:
            if feas[0]["metrics"][qk] is not None:
                st = _stats(boot_joint_dq[jk][qk])
                rec[qk] = float(np.mean([jr["metrics"][qk] for jr in feas]))
                rec[f"d_{qk}_vs_tuned"] = float(np.mean([jr["metrics"][qk] - tr[qk] for jr, tr in zip(feas, trows)]))
                rec[f"d_{qk}_vs_tuned_se"] = st["se"] if st else None
                rec[f"d_{qk}_vs_tuned_ci"] = st["ci"] if st else None
        joint_out[jk] = rec

    # Global base vs tuned quality summary (full 100 prompts)
    all_idx = np.arange(P)
    global_q = {}
    for qk in QUAL_KEYS:
        if qk in evl["Q_avail"]:
            bv = float(data["q1"][qk][Bm].mean())
            tv = float(data["q1"][qk][L].mean())
            global_q[qk] = dict(base=bv, tuned=tv, tuned_minus_base=tv - bv)

    # Sanity check vs tab2_uniform.json
    sanity = {}
    if os.path.exists(TAB2_PATH):
        tab2 = json.load(open(TAB2_PATH))
        t2m = tab2.get(cfg["tab2_name"])
        if t2m:
            for v_key, our_key in (("u", "MOSAIC (u)"), ("a", "MOSAIC (a)")):
                ref = t2m["per_view"][v_key]["mosaic"]
                ours = fixed_out[our_key]
                sanity[v_key] = dict(
                    tab2_cov=ref["cov"],
                    our_cov=ours["cov"],
                    diff_cov=ours["cov"] - ref["cov"],
                    tab2_acc=ref["acc"],
                    our_acc=ours["acc"],
                    diff_acc=ours["acc"] - ref["acc"],
                    tab2_choice=ref["choice"],
                    our_choice=ours["choice"],
                )

    return dict(
        pair=cfg["pair"],
        family=data["family"],
        bench=data["bench"],
        P=P,
        menu_size=len(menu),
        menu=menu,
        missing_qual=data["missing_qual"],
        incomplete_qual=data["incomplete_qual"],
        global_base_tuned_quality=global_q,
        sanity_vs_tab2=sanity,
        fixed=fixed_out,
        joint=joint_out,
        n_boot_std=B_BOOT,
        n_boot_joint=B_JOINT,
    )


def render_md(results):
    lines = [
        "# Task 1A: Preference / Aesthetic Quality Retention & Jointly-Constrained MOSAIC",
        "",
        "Protocol: `k = 8`, uniform menu, `diversity_v3_100` (`P = 100`, `n = 16`), 50 halvings, paired prompt bootstrap (`B = 500 x 2` for baseline/standard table, `B = 200 x 2` for jointly-constrained variants; choices re-made in every resample).",
        "",
        "## File Completeness Check (`scores_quality.jsonl`)",
        "",
    ]
    for r in results:
        lines.append(
            f"- **{r['pair']}**: {r['menu_size']} members; missing={len(r['missing_qual'])}, incomplete={len(r['incomplete_qual'])}"
        )
        for m, p in r["missing_qual"]:
            lines.append(f"  - MISSING: `{m}` -> `{p}`")
        for m, p, c in r["incomplete_qual"]:
            lines.append(f"  - INCOMPLETE ({c} missing rows): `{m}` -> `{p}`")
    lines.append("")

    for r in results:
        lines += [f"## {r['pair']} (`P = {r['P']}`, menu = {r['menu_size']})", ""]
        gq = r["global_base_tuned_quality"]
        lines.append(
            "Global mean quality (all 100 prompts): "
            + "; ".join(f"{qk}: base {v['base']:.3f}, tuned {v['tuned']:.3f} (Δ {v['tuned_minus_base']:+.3f})" for qk, v in gq.items())
        )
        lines.append("")
        if r["sanity_vs_tab2"]:
            lines.append("Sanity check vs `tab2_uniform.json`:")
            for v, s in r["sanity_vs_tab2"].items():
                lines.append(
                    f"- view `{v}`: ours {s['our_cov']:.4f} / {100*s['our_acc']:.2f}% ({s['our_choice']}) vs tab2 {s['tab2_cov']:.4f} / {100*s['tab2_acc']:.2f}% ({s['tab2_choice']}) [Δcov={s['diff_cov']:+.4f}, Δacc={100*s['diff_acc']:+.2f}pp]"
                )
            lines.append("")

        lines += [
            "### Baselines & Standard MOSAIC (`k = 8`, held-out)",
            "",
            "| method | choice | distinct | Δ vs tuned (SE) | Soft-TIFA acc | PickScore (Δ vs tuned ± SE) | HPSv2.1 (Δ vs tuned ± SE) | ImageReward (Δ vs tuned ± SE) |",
            "|---|---|---:|---:|---:|---:|---:|---:|",
        ]
        for nm, x in r["fixed"].items():
            dc = f"{x['d_cov_vs_tuned']:+.2f} ({x['d_cov_vs_tuned_se']:.2f})" if nm != "tuned" else "0.00"
            ps = f"{x['pickscore']:.2f} ({x['d_pickscore_vs_tuned']:+.2f} ± {x['d_pickscore_vs_tuned_se']:.2f})"
            hp = f"{x['hpsv21']:.2f} ({x['d_hpsv21_vs_tuned']:+.2f} ± {x['d_hpsv21_vs_tuned_se']:.2f})"
            ir = f"{x['imagereward']:.3f} ({x['d_imagereward_vs_tuned']:+.3f} ± {x['d_imagereward_vs_tuned_se']:.3f})"
            lines.append(
                f"| {nm} | `{x['choice']}` | {x['cov']:.2f} | {dc} | {100*x['acc']:.1f}% | {ps} | {hp} | {ir} |"
            )
        lines.append("")

        lines += [
            "### Jointly-Constrained MOSAIC (`Soft-TIFA >= tuned - 2 pts` AND preference constraint)",
            "",
            "| constraint | modal choice | distinct | Δ vs tuned (SE) | Soft-TIFA | PickScore | HPSv2.1 | ImageReward | Δ primary (SE) | feas(sel) / meets(ev) |",
            "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for jk, x in r["joint"].items():
            qk = jk.split("|")[0]
            if x["feas_sel"] == 0:
                lines.append(f"| `{jk}` | -- | -- | -- | -- | -- | -- | -- | -- | 0% / 0% (gap+={100*x['gap_pos_rate']:.0f}%) |")
                continue
            dc_se = f"{x['d_cov_vs_tuned_se']:.2f}" if x["d_cov_vs_tuned_se"] is not None else "--"
            dq_se = f"{x[f'd_{qk}_vs_tuned_se']:.2f}" if x.get(f"d_{qk}_vs_tuned_se") is not None else "--"
            lines.append(
                f"| `{jk}` | `{x['choice']}` | {x['cov']:.2f} | {x['d_cov_vs_tuned']:+.2f} ({dc_se}) | {100*x['acc']:.1f}% | "
                f"{x['pickscore']:.2f} | {x['hpsv21']:.2f} | {x['imagereward']:.3f} | "
                f"{x[f'd_{qk}_vs_tuned']:+.2f} ({dq_se}) | {100*x['feas_sel']:.0f}% / {100*x['meets_ev']:.0f}% |"
            )
        lines.append("")
    return "\n".join(lines)


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    all_res = []
    for cfg in MODELS:
        print(f"[quality] Running {cfg['pair']}...", flush=True)
        r = run_model(cfg)
        all_res.append(r)
        for v, s in r["sanity_vs_tab2"].items():
            print(f"  [sanity {cfg['pair']} view={v}] Δcov={s['diff_cov']:+.6f} Δacc={s['diff_acc']:+.6f} choice={s['our_choice']} (tab2: {s['tab2_choice']})", flush=True)
        for nm in ("base", "tuned", "plain rewrites", "rewrites@0.75", "MOSAIC (a)"):
            x = r["fixed"][nm]
            print(f"  {nm:16s}: cov={x['cov']:.2f} acc={100*x['acc']:.1f}% pick={x['pickscore']:.2f} hps={x['hpsv21']:.2f} ir={x['imagereward']:.3f}", flush=True)

    json.dump(all_res, open(os.path.join(OUT_DIR, "quality_pareto.json"), "w"), indent=1)
    md_text = render_md(all_res)
    open(os.path.join(OUT_DIR, "quality_pareto.md"), "w").write(md_text + "\n")
    print(f"[quality] Wrote {OUT_DIR}/quality_pareto.{{json,md}}", flush=True)


if __name__ == "__main__":
    main()
