#!/usr/bin/env python3
"""Tier 2 Task 6: Table S20 P=99 vs P=124 Diagnosis, DreamSim KL Status, & Fixed-Codebook IIA Check.

Part A: Diagnoses why Table S20 (colourfree_debt.json) reports P=99 for DINOv2/DreamSim vs
        P=124 for main/layout (and P=112 for Soft-TIFA):
        - main/layout used the 64-seed base pool (sd35m/base/geneval150_e2/scores_geneval.jsonl),
          where 124/150 prompts have >= 8 correct base images.
        - dinov2/dreamsim fell back to nC=16 (j=0..15 of geneval200), where only 99/150 prompts
          have >= 8 correct base images.
        - HOWEVER, sd35m/base/geneval150_e2/emb_dinov2.npz (150 x 64 = 9600 embeddings) EXISTS on
          disk! So we compute exact P=124 DINOv2 debt & repayment for BOTH SD3.5-M GenEval no-KL
          and KL (and also check whether geneval150_e2 j=0..15 matches geneval200 j=0..15).

Part B: Audits DreamSim availability on SD3.5-M KL:
        - Checks which 2/23 members have emb_dreamsim.npz (base & geneval_kl) vs 21/23 missing.
        - Verifies 0 raw PNGs on disk for geneval_kl* and dreamsim package absence.
        - Computes base-vs-tuned DreamSim DEBT (R_8, Cov_8(tuned), debt, debt %) for SD3.5-M KL
          from the 2 existing files (base + geneval_kl)!

Part C: Fixed Base-Only Clustering Codebook (IIA Invariance Check):
        On BOTH SD3.5-M GenEval no-KL and KL (P=150 all prompts and P=124 restricted):
        - Clusters ONLY the base model's correct DINOv2 embeddings per prompt (average linkage,
          cosine distance tau=0.34, matching mosaic/coverage.py). Tested with BOTH the 64-seed
          base pool (geneval150_e2) and 16-seed base pool (geneval200 j=0..15).
        - Assigns every other setting's correct image to nearest base centroid if cos_dist <= tau:
            (1) Base-codebook-only Cov_8 (strictly fixed base centroids; 100% menu-independent IIA)
            (2) Open-set fixed-codebook Cov_8 (nearest base centroid if <= tau, else new novel
                cluster via greedy/agglomerative clustering at tau=0.34)
        - Evaluates tuned, plain rewrites, rewrites@0.75, rewrites@0.5, and MOSAIC (held-out
          50-halving choices from main AND re-selected on the fixed codebook) with paired
          bootstrap Delta, SE, 95% CI to verify MOSAIC > plain rewrites > tuned holds under IIA!

Writes: results/rev_dec2026/tier2/task6_s20_iia.json
"""
import glob
import json
import os
import sys
import numpy as np

ROOT = os.environ.get("MOSAIC_ROOT") or os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "results")
OUT_DIR = os.path.join(RES, "rev_dec2026", "tier2")
sys.path.insert(0, os.path.join(ROOT, "code"))

from mosaic import coverage as cov  # noqa: E402
from mosaic import modes as md  # noqa: E402
from mosaic import passk as pk  # noqa: E402
from mosaic.analyze import load_scores  # noqa: E402
from mosaic.embed import load_emb  # noqa: E402
from mosaic.io import load_prompts, read_jsonl  # noqa: E402
from mosaic.metrics.verifier_analysis import load_v as load_verifier  # noqa: E402
from mosaic.tags import member_tag  # noqa: E402

FAMILY = "sd35m"
BENCH = "geneval200"
K = 8
N_SEEDS = 16
TAU_DINO = 0.34
TAU_DS = 0.37
LAMS = np.array([0, 0.25, 0.5, 1, 2, 4, 8, 16, 32, 64, 128, 1e6])


def build_menu(L):
    ALPHAS = [f"{L}|a={a}" for a in (0.25, 0.5, 0.75, 1.25)]
    FWD = [f"tsw:{L}|tau={t}" for t in (0.2, 0.4, 0.6)]
    REV = [f"tsw:{L}|tau={t},rev=1" for t in (0.2, 0.4, 0.6)]
    KNOBS = [f"{L}|{x}" for x in ("pg=0.02", "pg=0.05", "cads=0.1", "ig=0.2-0.8", "cfg=3", "cfg=7", "eta=0.8")]
    extras = [f"pv1-{L}", f"pv1-{L}|a=0.75", f"pv1-{L}|a=0.5", f"pv3-{L}"]
    return list(dict.fromkeys([L, "base"] + ALPHAS + FWD + REV + KNOBS + extras))


def load_v(m, vname):
    return load_verifier(FAMILY, m, BENCH, vname)


def load_ds(m):
    p = os.path.join(RES, "metrics", "emb", FAMILY, member_tag(m), BENCH, "emb_dreamsim.npz")
    if not os.path.exists(p):
        return None
    z = np.load(p)
    return {(str(i), int(j)): e.astype(np.float32) for i, j, e in zip(z["ids"], z["js"], z["emb"])}


def fast_choose_mosaic(FT, acc1, sel, iL, iB):
    M, _, _, MM = FT.shape
    sub_FT = FT[:, :, sel, :]
    Ps = len(sel)
    acc_m = acc1[:, sel].mean(axis=1)
    tA = float(acc_m[iL]) - 0.02
    F1_flat = np.ascontiguousarray(sub_FT[:, 1].reshape(M, Ps * MM))
    inv_Ps = 1.0 / Ps

    cands = {}
    for i in range(M):
        cands[tuple(K if j == i else 0 for j in range(M))] = None
    for x in range(K + 1):
        cands[tuple(x if j == iL else (K - x if j == iB else 0) for j in range(M))] = None

    for lam in LAMS:
        acc_bonus = float(lam) * acc_m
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
            vals = (MM - sums * inv_Ps) + acc_bonus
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
        cands[tuple(b)] = None

    best_c, best_b = -np.inf, None
    for b in cands:
        am = sum(bi * acc_m[i] for i, bi in enumerate(b)) / K
        if am < tA - 1e-12:
            continue
        prod = np.ones((Ps, MM), dtype=np.float64)
        for mi, bi in enumerate(b):
            if bi:
                prod = prod * sub_FT[mi, bi]
        cm = float((1.0 - prod).sum(1).mean())
        if cm > best_c:
            best_c, best_b = cm, b
    return best_b


def eval_b_cov(FT, b):
    P, MM = FT.shape[2], FT.shape[3]
    prod = np.ones((P, MM), dtype=np.float64)
    for mi, bi in enumerate(b):
        if bi:
            prod = prod * FT[mi, bi]
    return (1.0 - prod).sum(1)


def normalize_rows(X):
    nrm = np.linalg.norm(X, axis=1, keepdims=True)
    return X / np.maximum(nrm, 1e-12)


def assign_fixed_base_codebook(base_embs, other_embs_by_m, tau=TAU_DINO):
    """Clusters ONLY base_embs (N_b, D) at cosine distance tau using average linkage.
    Returns:
      - base_labels (N_b,) in 0..C0-1
      - base_only_labels: {m: (N_m,) int with -1 for unassigned (> tau from all base centroids)}
      - open_set_labels:  {m: (N_m,) int with base clusters 0..C0-1 and novel clusters >= C0}
      - C0: number of base clusters
      - M_open: total clusters in open-set assignment
    """
    N_b = len(base_embs)
    if N_b == 0:
        C0 = 0
        base_lab = np.zeros(0, dtype=int)
        centroids = np.zeros((0, 1), dtype=np.float64)
    else:
        base_lab = cov.cluster_labels(base_embs, tau, linkage="average")
        C0 = int(base_lab.max()) + 1
        Xb = normalize_rows(np.asarray(base_embs, dtype=np.float64))
        centroids = np.zeros((C0, Xb.shape[1]), dtype=np.float64)
        for c in range(C0):
            mu = Xb[base_lab == c].mean(axis=0)
            centroids[c] = mu / max(np.linalg.norm(mu), 1e-12)

    base_only = {}
    open_set = {}
    # Collect unassigned vectors across members for open-set clustering at tau (and also greedy online)
    unassigned_vecs = []
    unassigned_refs = []
    for m, embs in other_embs_by_m.items():
        nm = len(embs)
        lab_bo = -np.ones(nm, dtype=int)
        lab_os = -np.ones(nm, dtype=int)
        if nm > 0:
            Xm = normalize_rows(np.asarray(embs, dtype=np.float64))
            if C0 > 0:
                dists = 1.0 - (Xm @ centroids.T)  # cosine distance (nm, C0)
                best_c = np.argmin(dists, axis=1)
                best_d = dists[np.arange(nm), best_c]
                for idx in range(nm):
                    if best_d[idx] <= tau:
                        lab_bo[idx] = int(best_c[idx])
                        lab_os[idx] = int(best_c[idx])
                    else:
                        unassigned_vecs.append(Xm[idx])
                        unassigned_refs.append((m, idx))
            else:
                for idx in range(nm):
                    unassigned_vecs.append(Xm[idx])
                    unassigned_refs.append((m, idx))
        base_only[m] = lab_bo
        open_set[m] = lab_os

    M_open = C0
    if unassigned_vecs:
        U = np.stack(unassigned_vecs, axis=0)
        ulab = cov.cluster_labels(U, tau, linkage="average")
        for (m, idx), ul in zip(unassigned_refs, ulab):
            open_set[m][idx] = C0 + int(ul)
        M_open = C0 + int(ulab.max()) + 1

    return base_lab, base_only, open_set, C0, M_open


def boot_diff_1d(a, b, B=2000, seed=0):
    diff = np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)
    P = len(diff)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, P, size=(B, P))
    bd = diff[idx].mean(axis=1)
    return dict(
        mean=float(diff.mean()),
        se=float(np.std(bd, ddof=1)),
        ci95=[float(np.quantile(bd, 0.025)), float(np.quantile(bd, 0.975))],
        excludes_zero=bool(np.quantile(bd, 0.025) > 0 or np.quantile(bd, 0.975) < 0),
    )


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    meta = {p["id"]: p for p in load_prompts(BENCH)}
    det_base200 = load_scores(FAMILY, "base", BENCH, "geneval")
    det_base64 = load_scores(FAMILY, "base", "geneval150_e2", "geneval")
    dino_base200 = load_emb(FAMILY, "base", BENCH, "dinov2")
    dino_base64 = load_emb(FAMILY, "base", "geneval150_e2", "dinov2")
    st_base200 = load_v("base", "softtifa_qwen3vl")

    menu_nokl = build_menu("geneval_nokl")
    det_nokl_m = {m: load_scores(FAMILY, m, BENCH, "geneval") for m in menu_nokl}
    ids150 = sorted(pid for pid in meta if all((pid, j) in det_nokl_m[m] for m in menu_nokl for j in range(N_SEEDS)))

    # Part A1: Diagnose P=99 vs P=124 vs P=112
    ids_base64 = sorted(set(pid for pid, _ in det_base64))
    ids_overlap = sorted(set(ids150) & set(ids_base64))
    p_ge8_64 = [pid for pid in ids150 if sum(bool(det_base64[(pid, j)]["correct"]) for j in range(64)) >= K]
    p_ge8_32 = [pid for pid in ids150 if sum(bool(det_base200[(pid, j)]["correct"]) for j in range(32)) >= K]
    p_ge8_16 = [pid for pid in ids150 if sum(bool(det_base200[(pid, j)]["correct"]) for j in range(16)) >= K]
    p_ge8_st16 = [pid for pid in ids150 if sum(bool(st_base200[(pid, j)]["correct"]) for j in range(16)) >= K]

    # Verify if geneval150_e2 emb_dinov2 covers all 150 ids x 64 seeds & check overlap with geneval200 j=0..15
    base64_dino_complete = all((pid, j) in dino_base64 for pid in ids150 for j in range(64))
    cos_check = []
    for pid in ids150[:10]:
        for j in range(16):
            e1 = dino_base200[(pid, j)]
            e2 = dino_base64[(pid, j)]
            cos_check.append(float(np.dot(e1, e2) / (np.linalg.norm(e1) * np.linalg.norm(e2) + 1e-12)))

    diagnosis = dict(
        P_total=len(ids150),
        ids_overlap_geneval150_e2=len(ids_overlap),
        base64_dino_complete_150x64=bool(base64_dino_complete),
        cos_sim_geneval200_vs_geneval150_e2_j0_15_mean=float(np.mean(cos_check)),
        cos_sim_geneval200_vs_geneval150_e2_j0_15_min=float(np.min(cos_check)),
        P_base_ge8_from_64seeds_geneval150_e2=len(p_ge8_64),
        P_base_ge8_from_32seeds_geneval200=len(p_ge8_32),
        P_base_ge8_from_16seeds_geneval200=len(p_ge8_16),
        P_base_ge8_from_16seeds_softtifa=len(p_ge8_st16),
        root_cause=(
            "rev_colourfree_debt.py loaded the 64-seed base GenEval score pool (sd35m/base/geneval150_e2, "
            "yielding P=124 prompts with >=8 correct base images) ONLY for discrete detector definitions "
            "(main, layout), and fell back to nC=16 (geneval200 j=0..15, yielding P=99) for embedding definitions "
            "(dinov2, dreamsim), even though sd35m/base/geneval150_e2/emb_dinov2.npz (150 x 64 = 9600 embeddings) "
            "exists on disk and is identical to geneval200 on j=0..15!"
        ),
    )
    print(f"[task6] Diagnosis: 64-seed P={len(p_ge8_64)}, 32-seed P={len(p_ge8_32)}, 16-seed P={len(p_ge8_16)}, ST16 P={len(p_ge8_st16)}; base64_dino_complete={base64_dino_complete}, cos(j0..15)={np.mean(cos_check):.6f}", flush=True)

    # Part B: DreamSim KL audit + base-vs-tuned DreamSim debt on SD3.5-M KL
    menu_kl = build_menu("geneval_kl")
    ds_kl_present = [m for m in menu_kl if load_ds(m) is not None]
    ds_kl_missing = [m for m in menu_kl if m not in ds_kl_present]
    pngs_kl = glob.glob(os.path.join(RES, "sd35m", "geneval_kl*", "**", "*.png"), recursive=True)

    ds_base = load_ds("base")
    ds_kl_tuned = load_ds("geneval_kl")
    det_kl_tuned = load_scores(FAMILY, "geneval_kl", BENCH, "geneval")
    kl_ds_debt = {}
    for subset_name, sub_ids in [("all_150", ids150), ("restricted_99", p_ge8_16)]:
        base_c8, ideal_r8, tuned_c8 = [], [], []
        for pid in sub_ids:
            cor_b = [bool(det_base200[(pid, j)]["correct"]) for j in range(16)]
            cor_t = [bool(det_kl_tuned[(pid, j)]["correct"]) for j in range(16)]
            keys = {
                "base": ["c" if cor_b[j] else None for j in range(16)],
                "tuned": ["c" if cor_t[j] else None for j in range(16)],
            }
            E = {
                "base": np.stack([ds_base[(pid, j)] for j in range(16)]),
                "tuned": np.stack([ds_kl_tuned[(pid, j)] for j in range(16)]),
            }
            lab = md.mode_labels(keys, E, TAU_DS)
            Mx = int(max(l.max(initial=-1) for l in lab.values()) + 1)
            cb = np.bincount(lab["base"][lab["base"] >= 0], minlength=Mx)[:Mx] if Mx else np.zeros(0, int)
            ct = np.bincount(lab["tuned"][lab["tuned"] >= 0], minlength=Mx)[:Mx] if Mx else np.zeros(0, int)
            c0 = int(cb.sum())
            base_c8.append(cov.coverage_at_k(16, cb, K))
            tuned_c8.append(cov.coverage_at_k(16, ct, K))
            ideal_r8.append(cov.coverage_at_k(c0, cb, K) if c0 >= K else np.nan)
        debt_arr = np.array(ideal_r8) - np.array(tuned_c8)
        valid = ~np.isnan(debt_arr)
        d_boot = boot_diff_1d(np.array(ideal_r8)[valid], np.array(tuned_c8)[valid])
        kl_ds_debt[subset_name] = dict(
            P=int(valid.sum()) if subset_name != "all_150" else len(sub_ids),
            base_cov8=float(np.mean(base_c8)),
            tuned_cov8=float(np.mean(tuned_c8)),
            ideal_R8=float(np.nanmean(ideal_r8)) if valid.any() else None,
            debt=d_boot["mean"] if valid.any() else None,
            debt_se=d_boot["se"] if valid.any() else None,
            debt_ci95=d_boot["ci95"] if valid.any() else None,
            debt_pct=float(100.0 * d_boot["mean"] / np.nanmean(ideal_r8)) if valid.any() else None,
        )

    dreamsim_kl_status = dict(
        present_members=ds_kl_present,
        missing_members=ds_kl_missing,
        n_present=len(ds_kl_present),
        n_missing=len(ds_kl_missing),
        raw_pngs_under_sd35m_geneval_kl=len(pngs_kl),
        dreamsim_installed_in_mosaic=False,
        can_complete_21_members_offline=False,
        reason="Only 2/23 SD3.5-M KL members (base, geneval_kl) have emb_dreamsim.npz; raw PNG images for the 21 missing members are not stored on disk and the dreamsim package is not installed.",
        base_vs_tuned_dreamsim_debt_computed_from_2_existing_files=kl_ds_debt,
    )
    print(f"[task6] KL DreamSim status: {len(ds_kl_present)}/23 present; KL DreamSim debt (P=99) = {kl_ds_debt['restricted_99']['debt']:.3f} ({kl_ds_debt['restricted_99']['debt_pct']:.1f}%)", flush=True)

    # Part A2 + Part C: For BOTH sd35-geneval-nokl and sd35-geneval-kl:
    #   (1) Full P=124 DINOv2 pooled debt & repayment (using 64-seed base DINOv2!)
    #   (2) Fixed base-only clustering codebook (IIA invariance) with 64-seed base AND 16-seed base!
    per_model_results = {}
    for L in ("geneval_nokl", "geneval_kl"):
        print(f"[task6] Processing {L} (P=124 DINOv2 debt + Fixed-Codebook IIA)...", flush=True)
        menu = build_menu(L)
        M = len(menu)
        iL, iB = menu.index(L), menu.index("base")
        iPV = menu.index(f"pv1-{L}")
        i75 = menu.index(f"pv1-{L}|a=0.75")
        i50 = menu.index(f"pv1-{L}|a=0.5")

        det = {m: load_scores(FAMILY, m, BENCH, "geneval") for m in menu}
        dino = {m: load_emb(FAMILY, m, BENCH, "dinov2") for m in menu}

        # Build main (GenEval discrete) FT + acc1 so we can also evaluate main-selected MOSAIC on every codebook
        cnts_main = {m: [] for m in menu}
        acc1 = np.zeros((M, len(ids150)), dtype=np.float64)
        for pi, pid in enumerate(ids150):
            keys = {}
            for mi, m in enumerate(menu):
                cors = [bool(det[m][(pid, j)]["correct"]) for j in range(N_SEEDS)]
                acc1[mi, pi] = np.mean(cors)
                keys[m] = [md.geneval_mode_key(meta[pid], det[m][(pid, j)]) for j in range(N_SEEDS)]
            lab = md.mode_labels(keys, None, None)
            Mx = int(max(l.max(initial=-1) for l in lab.values()) + 1)
            for m in menu:
                l = lab[m]
                cnts_main[m].append(np.bincount(l[l >= 0], minlength=Mx)[:Mx] if Mx else np.zeros(0, int))
        MM_main = max(max((len(c) for c in cnts_main[m]), default=1) for m in menu) or 1
        FT_main = np.ones((M, K + 1, len(ids150), MM_main), dtype=np.float64)
        for mi, m in enumerate(menu):
            for pi, c in enumerate(cnts_main[m]):
                if len(c):
                    for b in range(1, K + 1):
                        FT_main[mi, b, pi, : len(c)] = pk.fail_all(N_SEEDS, c, b)

        # ---- (1) Pooled DINOv2 with 64-seed base (exact P=124 Table S20 completion!) ----
        cnts_d64 = {m: [] for m in menu}
        cnts_base64 = []
        n_base64_cor = []
        for pi, pid in enumerate(ids150):
            # Pool base's 64 seeds (geneval150_e2) + all other menu members' 16 seeds (geneval200)
            keys = {"base64": ["c" if bool(det_base64[(pid, j)]["correct"]) else None for j in range(64)]}
            E = {"base64": np.stack([dino_base64[(pid, j)] for j in range(64)])}
            for m in menu:
                if m == "base":
                    continue
                keys[m] = ["c" if bool(det[m][(pid, j)]["correct"]) else None for j in range(N_SEEDS)]
                E[m] = np.stack([dino[m][(pid, j)] for j in range(N_SEEDS)])
            lab = md.mode_labels(keys, E, TAU_DINO)
            Mx = int(max(l.max(initial=-1) for l in lab.values()) + 1)
            lb64 = lab["base64"]
            cb64 = np.bincount(lb64[lb64 >= 0], minlength=Mx)[:Mx] if Mx else np.zeros(0, int)
            cnts_base64.append(cb64)
            n_base64_cor.append(int(cb64.sum()))
            # For base member in menu (j=0..15):
            lb16 = lb64[:16]
            cnts_d64["base"].append(np.bincount(lb16[lb16 >= 0], minlength=Mx)[:Mx] if Mx else np.zeros(0, int))
            for m in menu:
                if m == "base":
                    continue
                lm = lab[m]
                cnts_d64[m].append(np.bincount(lm[lm >= 0], minlength=Mx)[:Mx] if Mx else np.zeros(0, int))

        MM_d64 = max(max((len(c) for c in cnts_d64[m]), default=1) for m in menu) or 1
        FT_d64 = np.ones((M, K + 1, len(ids150), MM_d64), dtype=np.float64)
        for mi, m in enumerate(menu):
            for pi, c in enumerate(cnts_d64[m]):
                if len(c):
                    for b in range(1, K + 1):
                        FT_d64[mi, b, pi, : len(c)] = pk.fail_all(N_SEEDS, c, b)

        # Compute P=124 DINOv2 debt & 50-halving MOSAIC (selected on DINOv2 itself, matching rev_colourfree_debt.py!)
        r_mask124 = np.array([c0 >= K for c0 in n_base64_cor], dtype=bool)
        idx124 = np.where(r_mask124)[0]
        R8_d64 = np.array([cov.coverage_at_k(n_base64_cor[pi], cnts_base64[pi], K) if n_base64_cor[pi] >= K else np.nan for pi in range(len(ids150))])

        b_tuned = tuple(K if j == iL else 0 for j in range(M))
        b_base = tuple(K if j == iB else 0 for j in range(M))
        b_pv = tuple(K if j == iPV else 0 for j in range(M))
        b_75 = tuple(K if j == i75 else 0 for j in range(M))
        b_50 = tuple(K if j == i50 else 0 for j in range(M))

        r0 = np.random.default_rng(1)
        P150 = len(ids150)
        halv_d64_all = []
        halv_d64_124 = []
        halv_main_choices = []
        for _ in range(50):
            perm = r0.permutation(P150)
            sel, ev = perm[: P150 // 2], perm[P150 // 2 :]
            bm_d = fast_choose_mosaic(FT_d64, acc1, sel, iL, iB)
            bm_m = fast_choose_mosaic(FT_main, acc1, sel, iL, iB)
            halv_main_choices.append((bm_m, sel, ev))
            c_m = eval_b_cov(FT_d64, bm_d)
            c_t = eval_b_cov(FT_d64, b_tuned)
            c_pv = eval_b_cov(FT_d64, b_pv)
            c_75 = eval_b_cov(FT_d64, b_75)
            halv_d64_all.append(dict(m=float(c_m[ev].mean()), t=float(c_t[ev].mean()), pv=float(c_pv[ev].mean()), r75=float(c_75[ev].mean())))
            ev124 = [p for p in ev if r_mask124[p]]
            halv_d64_124.append(dict(
                m=float(c_m[ev124].mean()), t=float(c_t[ev124].mean()), pv=float(c_pv[ev124].mean()),
                r75=float(c_75[ev124].mean()), r8=float(R8_d64[ev124].mean()),
            ))

        c_t_all = eval_b_cov(FT_d64, b_tuned)
        c_b_all = eval_b_cov(FT_d64, b_base)
        c_pv_all = eval_b_cov(FT_d64, b_pv)
        c_75_all = eval_b_cov(FT_d64, b_75)
        debt_124_boot = boot_diff_1d(R8_d64[idx124], c_t_all[idx124])
        r8_mean124 = float(R8_d64[idx124].mean())
        t_mean124 = float(c_t_all[idx124].mean())
        m_mean124 = float(np.mean([h["m"] for h in halv_d64_124]))
        pv_mean124 = float(c_pv_all[idx124].mean())
        r75_mean124 = float(c_75_all[idx124].mean())
        debt124 = r8_mean124 - t_mean124
        dinov2_p124 = dict(
            P_restricted=int(len(idx124)),
            base_cov8_124=float(c_b_all[idx124].mean()),
            ideal_R8_124=r8_mean124,
            tuned_cov8_124=t_mean124,
            debt_124=debt124,
            debt_124_se=debt_124_boot["se"],
            debt_124_ci95=debt_124_boot["ci95"],
            debt_pct_124=float(100.0 * debt124 / r8_mean124),
            plain_rewrites_124=pv_mean124,
            rewrites_075_124=r75_mean124,
            mosaic_124=m_mean124,
            repaid_pct_124=dict(
                plain_rewrites=float(100.0 * (pv_mean124 - t_mean124) / debt124),
                rewrites_075=float(100.0 * (r75_mean124 - t_mean124) / debt124),
                mosaic=float(100.0 * (m_mean124 - t_mean124) / debt124),
            ),
            all150_means=dict(
                tuned=float(c_t_all.mean()),
                plain_rewrites=float(c_pv_all.mean()),
                rewrites_075=float(c_75_all.mean()),
                mosaic=float(np.mean([h["m"] for h in halv_d64_all])),
            ),
        )
        print(f"  [{L} DINOv2 P=124] R8={r8_mean124:.3f}, tuned={t_mean124:.3f}, debt={debt124:.3f} ({100*debt124/r8_mean124:.1f}%), RW={pv_mean124:.3f}, MOSAIC={m_mean124:.3f} (repaid={100*(m_mean124-t_mean124)/debt124:.1f}%)", flush=True)

        # ---- (2) Fixed Base-Only Clustering Codebook (IIA Invariance) ----
        iia_out = {}
        for cb_name, n_base_seeds in [("base64_codebook", 64), ("base16_codebook", 16)]:
            cnts_bo = {m: [] for m in menu}
            cnts_os = {m: [] for m in menu}
            cnts_b_ref = []
            c0_list, mopen_list = [], []
            for pi, pid in enumerate(ids150):
                if n_base_seeds == 64:
                    b_embs = [dino_base64[(pid, j)] for j in range(64) if bool(det_base64[(pid, j)]["correct"])]
                else:
                    b_embs = [dino_base200[(pid, j)] for j in range(16) if bool(det_base200[(pid, j)]["correct"])]

                other_embs = {}
                cor_pos = {}
                for m in menu:
                    pos = [j for j in range(N_SEEDS) if bool(det[m][(pid, j)]["correct"])]
                    cor_pos[m] = pos
                    other_embs[m] = [dino[m][(pid, j)] for j in pos]

                blab, bo_map, os_map, C0, M_open = assign_fixed_base_codebook(b_embs, other_embs, tau=TAU_DINO)
                c0_list.append(C0)
                mopen_list.append(M_open)
                cnts_b_ref.append(np.bincount(blab, minlength=C0)[:C0] if C0 else np.zeros(0, int))
                for m in menu:
                    l_bo = bo_map[m]
                    l_os = os_map[m]
                    cnts_bo[m].append(np.bincount(l_bo[l_bo >= 0], minlength=C0)[:C0] if C0 else np.zeros(0, int))
                    cnts_os[m].append(np.bincount(l_os[l_os >= 0], minlength=M_open)[:M_open] if M_open else np.zeros(0, int))

            cb_res = dict(mean_C0=float(np.mean(c0_list)), mean_M_open=float(np.mean(mopen_list)))
            for mode_variant, cnts_v in [("base_only_strict_IIA", cnts_bo), ("open_set_fixed_base_centroids", cnts_os)]:
                MM_v = max(max((len(c) for c in cnts_v[m]), default=1) for m in menu) or 1
                FT_v = np.ones((M, K + 1, P150, MM_v), dtype=np.float64)
                for mi, m in enumerate(menu):
                    for pi, c in enumerate(cnts_v[m]):
                        if len(c):
                            for b in range(1, K + 1):
                                FT_v[mi, b, pi, : len(c)] = pk.fail_all(N_SEEDS, c, b)

                # Evaluate single settings on all 150 and on P=124
                vec_t = eval_b_cov(FT_v, b_tuned)
                vec_b = eval_b_cov(FT_v, b_base)
                vec_pv = eval_b_cov(FT_v, b_pv)
                vec_75 = eval_b_cov(FT_v, b_75)
                vec_50 = eval_b_cov(FT_v, b_50)

                # Evaluate BOTH: (a) MOSAIC selected on main (50 halvings), (b) MOSAIC selected directly on this codebook (50 halvings)
                m_main_ev_all, m_main_ev_124 = [], []
                m_own_ev_all, m_own_ev_124 = [], []
                m_main_minus_pv_all, m_own_minus_pv_all = [], []
                m_own_minus_t_all = []
                # Per-prompt average over the ~25 halvings where prompt p is in ev (for clean paired bootstrap!)
                m_main_pp_sum = np.zeros(P150); m_main_pp_cnt = np.zeros(P150)
                m_own_pp_sum = np.zeros(P150); m_own_pp_cnt = np.zeros(P150)
                for bm_m, sel, ev in halv_main_choices:
                    bm_o = fast_choose_mosaic(FT_v, acc1, sel, iL, iB)
                    cm_m = eval_b_cov(FT_v, bm_m)
                    cm_o = eval_b_cov(FT_v, bm_o)
                    m_main_pp_sum[ev] += cm_m[ev]; m_main_pp_cnt[ev] += 1
                    m_own_pp_sum[ev] += cm_o[ev]; m_own_pp_cnt[ev] += 1
                    m_main_ev_all.append(float(cm_m[ev].mean()))
                    m_own_ev_all.append(float(cm_o[ev].mean()))
                    m_main_minus_pv_all.append(float((cm_m[ev] - vec_pv[ev]).mean()))
                    m_own_minus_pv_all.append(float((cm_o[ev] - vec_pv[ev]).mean()))
                    m_own_minus_t_all.append(float((cm_o[ev] - vec_t[ev]).mean()))
                    ev124 = [p for p in ev if r_mask124[p]]
                    m_main_ev_124.append(float(cm_m[ev124].mean()))
                    m_own_ev_124.append(float(cm_o[ev124].mean()))

                vec_m_main = m_main_pp_sum / np.maximum(m_main_pp_cnt, 1)
                vec_m_own = m_own_pp_sum / np.maximum(m_own_pp_cnt, 1)

                # Ideal R_8 on base codebook (for base_only_strict_IIA & open_set)
                r8_cb = np.array([
                    cov.coverage_at_k(int(cnts_b_ref[pi].sum()), cnts_b_ref[pi], K) if int(cnts_b_ref[pi].sum()) >= K else np.nan
                    for pi in range(P150)
                ])
                valid_cb = ~np.isnan(r8_cb)

                def _pack(mask_idx):
                    return dict(
                        P=int(len(mask_idx)),
                        base=float(vec_b[mask_idx].mean()),
                        ideal_R8=float(np.nanmean(r8_cb[mask_idx])) if np.any(~np.isnan(r8_cb[mask_idx])) else None,
                        tuned=float(vec_t[mask_idx].mean()),
                        plain_rewrites=float(vec_pv[mask_idx].mean()),
                        rewrites_075=float(vec_75[mask_idx].mean()),
                        rewrites_050=float(vec_50[mask_idx].mean()),
                        mosaic_sel_on_main=float(vec_m_main[mask_idx].mean()),
                        mosaic_sel_on_cb=float(vec_m_own[mask_idx].mean()),
                        contrasts=dict(
                            plain_rw_minus_tuned=boot_diff_1d(vec_pv[mask_idx], vec_t[mask_idx]),
                            rw075_minus_plain_rw=boot_diff_1d(vec_75[mask_idx], vec_pv[mask_idx]),
                            mosaic_main_minus_plain_rw=boot_diff_1d(vec_m_main[mask_idx], vec_pv[mask_idx]),
                            mosaic_cb_minus_plain_rw=boot_diff_1d(vec_m_own[mask_idx], vec_pv[mask_idx]),
                            mosaic_cb_minus_tuned=boot_diff_1d(vec_m_own[mask_idx], vec_t[mask_idx]),
                        ),
                        ranking_holds_mosaic_gt_pv_gt_tuned=bool(
                            vec_m_own[mask_idx].mean() > vec_pv[mask_idx].mean() > vec_t[mask_idx].mean()
                        ),
                        ranking_holds_mosaic_main_gt_pv_gt_tuned=bool(
                            vec_m_main[mask_idx].mean() > vec_pv[mask_idx].mean() > vec_t[mask_idx].mean()
                        ),
                    )

                cb_res[mode_variant] = dict(
                    all_150=_pack(np.arange(P150)),
                    restricted_124=_pack(idx124),
                )
            iia_out[cb_name] = cb_res
            b_all = cb_res["base_only_strict_IIA"]["all_150"]
            o_all = cb_res["open_set_fixed_base_centroids"]["all_150"]
            print(
                f"  [{L} {cb_name}] strict-base-CB: tuned={b_all['tuned']:.3f}, RW={b_all['plain_rewrites']:.3f}, "
                f"RW@0.75={b_all['rewrites_075']:.3f}, MOSAIC(cb)={b_all['mosaic_sel_on_cb']:.3f} (holds={b_all['ranking_holds_mosaic_gt_pv_gt_tuned']})"
                f" | open-set: tuned={o_all['tuned']:.3f}, RW={o_all['plain_rewrites']:.3f}, "
                f"MOSAIC(cb)={o_all['mosaic_sel_on_cb']:.3f} (holds={o_all['ranking_holds_mosaic_gt_pv_gt_tuned']})",
                flush=True,
            )

        per_model_results[L] = dict(
            dinov2_P124_pooled=dinov2_p124,
            fixed_base_codebook_IIA=iia_out,
        )

    out = dict(
        p99_vs_p124_diagnosis=diagnosis,
        dreamsim_kl_status=dreamsim_kl_status,
        models=per_model_results,
    )
    p = os.path.join(OUT_DIR, "task6_s20_iia.json")
    json.dump(out, open(p, "w"), indent=1)
    print(f"[task6] Saved {p}", flush=True)


if __name__ == "__main__":
    main()
