#!/usr/bin/env python3
"""Quick exact SEs for Tables S21 (P=124 DINOv2) & S23 (P=124 in-support), matching restricted124 halvings."""
import json
import os
import sys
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
    return dict(mean=float(arr.mean()), se=float(bs.std(ddof=1)), ci95=[lo, hi], sig=bool(lo > 0 or hi < 0))


def check_sdxl_819_vs_814():
    d = t5.load_pair_data(t5.MODELS[2])
    iL = d["menu"].index(d["L"])
    print(f"SDXL load_pair_data: P={d['P']}, tuned acc1 mean={d['acc1'][iL].mean()*100:.3f}%")
    qp = json.load(open(os.path.join(RES, "rev_dec2026", "quality", "quality_pareto.json")))
    for r in qp:
        if isinstance(r, dict) and r.get("pair") == "sdxl-dpo":
            print("  qp sdxl-dpo keys:", list(r.keys()))
            print("  qp sdxl-dpo baselines tuned:", r.get("baselines", {}).get("tuned"))
            print("  qp sdxl-dpo P:", r.get("P"))
    fu = json.load(open(os.path.join(RES, "e2b", "sdxl-dpo", "final_uniform.json")))
    print("  fu tuned k8:", {k: fu[k] for k in fu if "8" in str(k) or "base" in str(k) or "tun" in str(k) or "P" == k})


def part2_s21_restricted124():
    print("\n=== Part 2 (restricted124 exact match): Table S21 64-seed DINOv2 (P=124) SEs ===")
    meta = {p["id"]: p for p in load_prompts(t6.BENCH)}
    ext_path = os.path.join(run_dir("sd35m", "base", "geneval150_e2"), "scores_geneval.jsonl")
    ext_base = {(r["id"], int(r["j"])): r for r in read_jsonl(ext_path)}
    z64 = np.load(os.path.join(run_dir("sd35m", "base", "geneval150_e2"), "emb_dinov2.npz"))
    emb64 = {(str(i), int(j)): e.astype(np.float32) for i, j, e in zip(z64["ids"], z64["js"], z64["emb"])}

    out = {}
    for L in ("geneval_nokl", "geneval_kl"):
        menu = t6.build_menu(L)
        M = len(menu)
        iL, iB, iRW = menu.index(L), menu.index("base"), menu.index(f"pv1-{L}")
        det = {m: load_scores(t6.FAMILY, m, t6.BENCH, "geneval") for m in menu}
        emb = {m: load_emb(t6.FAMILY, m, t6.BENCH, "dinov2") for m in menu}
        ids = sorted(pid for pid in meta if all((pid, j) in det[m] for m in menu for j in range(t6.N_SEEDS)))
        # Keep ONLY the 124 restricted prompts!
        ids_r = [pid for pid in ids if sum(bool(ext_base[(pid, j)]["correct"]) for j in range(64)) >= t6.K]
        P = len(ids_r)
        assert P == 124

        cnts_main = {m: [] for m in menu}
        acc1 = np.zeros((M, P), dtype=np.float64)
        for pi, pid in enumerate(ids_r):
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

        cnts_dino = {m: [] for m in menu}
        for pi, pid in enumerate(ids_r):
            b64_cor = [j for j in range(64) if ext_base[(pid, j)]["correct"]]
            embs_list = [emb64[(pid, j)] for j in b64_cor]
            slices = {}
            cur = len(b64_cor)
            for m in menu:
                m_cor = [j for j in range(t6.N_SEEDS) if det[m][(pid, j)]["correct"]]
                embs_list.extend(emb[m][(pid, j)] for j in m_cor)
                slices[m] = (cur, cur + len(m_cor))
                cur += len(m_cor)
            X = np.stack(embs_list, axis=0)
            lab = cov.cluster_labels(X, t6.TAU_DINO, linkage="average")
            Mx = int(lab.max()) + 1
            for m in menu:
                s, e = slices[m]
                l = lab[s:e]
                cnts_dino[m].append(np.bincount(l, minlength=Mx)[:Mx] if len(l) else np.zeros(0, int))
        MM_dino = max(max((len(c) for c in cnts_dino[m]), default=1) for m in menu) or 1
        FT_dino = np.ones((M, t6.K + 1, P, MM_dino), dtype=np.float64)
        for mi, m in enumerate(menu):
            for pi, c in enumerate(cnts_dino[m]):
                if len(c):
                    for b in range(1, t6.K + 1):
                        FT_dino[mi, b, pi, : len(c)] = pk.fail_all(t6.N_SEEDS, c, b)

        b_t = tuple(t6.K if j == iL else 0 for j in range(M))
        b_rw = tuple(t6.K if j == iRW else 0 for j in range(M))
        cov_t = t6.eval_b_cov(FT_dino, b_t)
        cov_rw = t6.eval_b_cov(FT_dino, b_rw)

        r0 = np.random.default_rng(1)
        P_sel = P // 2
        halv_m, halv_t, halv_rw = [], [], []
        for _ in range(50):
            perm = r0.permutation(P)
            sel, ev = perm[:P_sel], perm[P_sel:]
            bm = t6.fast_choose_mosaic(FT_main, acc1, sel, iL, iB)
            cm = t6.eval_b_cov(FT_dino, bm)
            halv_m.append(float(cm[ev].mean()))
            halv_t.append(float(cov_t[ev].mean()))
            halv_rw.append(float(cov_rw[ev].mean()))

        # Leak-free bootstrap B=500 x H=2 (exact match to rev_colourfree_debt.py!)
        rng_b = np.random.default_rng(0)
        B_BOOT, H_BOOT = 500, 2
        d_mt_boot = np.zeros(B_BOOT, dtype=np.float64)
        d_mrw_boot = np.zeros(B_BOOT, dtype=np.float64)
        for bi in range(B_BOOT):
            sample = rng_b.integers(0, P, size=P)
            dt_acc, drw_acc = [], []
            for _ in range(H_BOOT):
                perm = rng_b.permutation(P)
                sel = sample[perm[:P_sel]]
                ev = sample[perm[P_sel:]]
                bm = t6.fast_choose_mosaic(FT_main, acc1, sel, iL, iB)
                cm = t6.eval_b_cov(FT_dino, bm)
                dt_acc.append(float((cm[ev] - cov_t[ev]).mean()))
                drw_acc.append(float((cm[ev] - cov_rw[ev]).mean()))
            d_mt_boot[bi] = np.mean(dt_acc)
            d_mrw_boot[bi] = np.mean(drw_acc)

        rec = dict(
            P=P,
            tuned=float(np.mean(halv_t)),
            mosaic=float(np.mean(halv_m)),
            plain_rw=float(np.mean(halv_rw)),
            delta_vs_tuned=dict(
                mean=float(np.mean(halv_m) - np.mean(halv_t)),
                se=float(d_mt_boot.std(ddof=1)),
                ci95=[float(np.quantile(d_mt_boot, 0.025)), float(np.quantile(d_mt_boot, 0.975))],
                sig=bool(np.quantile(d_mt_boot, 0.025) > 0 or np.quantile(d_mt_boot, 0.975) < 0),
            ),
            delta_vs_rw=dict(
                mean=float(np.mean(halv_m) - np.mean(halv_rw)),
                se=float(d_mrw_boot.std(ddof=1)),
                ci95=[float(np.quantile(d_mrw_boot, 0.025)), float(np.quantile(d_mrw_boot, 0.975))],
                sig=bool(np.quantile(d_mrw_boot, 0.025) > 0 or np.quantile(d_mrw_boot, 0.975) < 0),
            ),
        )
        out[L] = rec
        dt, dr = rec["delta_vs_tuned"], rec["delta_vs_rw"]
        print(
            f"  {L}: tuned={rec['tuned']:.2f}, MOSAIC={rec['mosaic']:.2f}, RW={rec['plain_rw']:.2f} "
            f"| M-T={dt['mean']:+.2f}±{dt['se']:.2f} CI={np.round(dt['ci95'],2).tolist()} sig={dt['sig']} "
            f"| M-RW={dr['mean']:+.2f}±{dr['se']:.2f} CI={np.round(dr['ci95'],2).tolist()} sig={dr['sig']}"
        )
    return out


def part3_s23_restricted124():
    print("\n=== Part 3 (restricted124 exact match): Table S23 In-Support Cov_8^{in} SEs ===")
    meta = {p["id"]: p for p in load_prompts(t6.BENCH)}
    ext_path = os.path.join(run_dir("sd35m", "base", "geneval150_e2"), "scores_geneval.jsonl")
    ext_base = {(r["id"], int(r["j"])): r for r in read_jsonl(ext_path)}

    out = {}
    for L in ("geneval_nokl", "geneval_kl"):
        menu = t6.build_menu(L)
        M = len(menu)
        iL, iB = menu.index(L), menu.index("base")
        iRW, iRW50 = menu.index(f"pv1-{L}"), menu.index(f"pv1-{L}|a=0.5")
        det = {m: load_scores(t6.FAMILY, m, t6.BENCH, "geneval") for m in menu}
        ids = sorted(pid for pid in meta if all((pid, j) in det[m] for m in menu for j in range(t6.N_SEEDS)))
        ids_r = [pid for pid in ids if sum(bool(ext_base[(pid, j)]["correct"]) for j in range(64)) >= t6.K]
        P = len(ids_r)
        assert P == 124

        def build(layout_only=False):
            cnts = {m: [] for m in menu}
            in_masks = []
            acc1 = np.zeros((M, P), dtype=np.float64)
            for pi, pid in enumerate(ids_r):
                b64_keys = []
                for j in range(64):
                    r = ext_base[(pid, j)]
                    if r["correct"]:
                        kk = md.geneval_mode_key(meta[pid], r)
                        if kk is not None:
                            b64_keys.append(kk.split("/")[0] if layout_only else kk)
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
                in_masks.append(b64_cnt > 0)
                for m in menu:
                    l = lab[m]
                    cnts[m].append(np.bincount(l[l >= 0], minlength=Mx)[:Mx] if Mx else np.zeros(0, int))
            MM = max(max((len(c) for c in cnts[m]), default=1) for m in menu) or 1
            FT = np.ones((M, t6.K + 1, P, MM), dtype=np.float64)
            mask = np.zeros((P, MM), dtype=bool)
            for pi, mk in enumerate(in_masks):
                if len(mk):
                    mask[pi, : len(mk)] = mk
            for mi, m in enumerate(menu):
                for pi, c in enumerate(cnts[m]):
                    if len(c):
                        for b in range(1, t6.K + 1):
                            FT[mi, b, pi, : len(c)] = pk.fail_all(t6.N_SEEDS, c, b)
            return FT, acc1, mask

        FT_main, acc1, mask_main = build(False)
        FT_lay, _, mask_lay = build(True)

        # 50 halvings on restricted124 (exact match to tier2_task2_base_support.py!)
        r0 = np.random.default_rng(1)
        P_sel = P // 2
        splits_bm = []
        for _ in range(50):
            perm = r0.permutation(P)
            sel, ev = perm[:P_sel], perm[P_sel:]
            bm = t6.fast_choose_mosaic(FT_main, acc1, sel, iL, iB)
            splits_bm.append((ev, bm))

        def eval_in(FT, mask, b):
            prod = np.ones((P, FT.shape[3]), dtype=np.float64)
            for mi, bi in enumerate(b):
                if bi:
                    prod = prod * FT[mi, bi]
            return ((1.0 - prod) * mask).sum(1)

        out[L] = {}
        for dname, FT_d, mask_d in [("main", FT_main, mask_main), ("layout", FT_lay, mask_lay)]:
            b_t = tuple(t6.K if j == iL else 0 for j in range(M))
            b_rw = tuple(t6.K if j == iRW else 0 for j in range(M))
            b_50 = tuple(t6.K if j == iRW50 else 0 for j in range(M))
            c_t = eval_in(FT_d, mask_d, b_t)
            c_rw = eval_in(FT_d, mask_d, b_rw)
            c_50 = eval_in(FT_d, mask_d, b_50)
            sum_m = np.zeros(P, dtype=np.float64)
            cnt_m = np.zeros(P, dtype=np.int64)
            for ev, bm in splits_bm:
                cm = eval_in(FT_d, mask_d, bm)
                sum_m[ev] += cm[ev]
                cnt_m[ev] += 1
            c_m = sum_m / np.maximum(cnt_m, 1)
            contrasts = {
                "mosaic_minus_tuned": boot_paired(c_m - c_t),
                "mosaic_minus_plain_rw": boot_paired(c_m - c_rw),
                "rw05_minus_tuned": boot_paired(c_50 - c_t),
                "rw05_minus_plain_rw": boot_paired(c_50 - c_rw),
                "plain_rw_minus_tuned": boot_paired(c_rw - c_t),
            }
            out[L][dname] = contrasts
            print(f"  {L} / {dname} (means: T={c_t.mean():.2f}, RW={c_rw.mean():.2f}, @0.5={c_50.mean():.2f}, M={c_m.mean():.2f}):")
            for k, v in contrasts.items():
                print(f"    {k:22s}: {v['mean']:+.2f} ± {v['se']:.2f}  CI={np.round(v['ci95'],2).tolist()} sig={v['sig']}")
    return out


if __name__ == "__main__":
    check_sdxl_819_vs_814()
    prev = json.load(open(OUT))
    prev["s21_dino64_ses_restricted124"] = part2_s21_restricted124()
    prev["s23_insupport_ses_restricted124"] = part3_s23_restricted124()
    with open(OUT, "w") as f:
        json.dump(prev, f, indent=2)
    print("\nUpdated", OUT)
