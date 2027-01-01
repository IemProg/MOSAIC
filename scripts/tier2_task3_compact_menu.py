#!/usr/bin/env python3
"""Tier 2 Task 3: Compact 6-to-8-Setting Fast-Menu Ablation across all 6 Models in Table 4.

Runs MOSAIC's EXACT selection procedure (greedy Lagrangian + singletons + naive {L, B},
k=8, view a tuned-accuracy target acc >= tuned - 2 pts, 50 halvings seed=1, AND paired
prompt bootstrap B=500 x H=2 seed=0 for Delta vs full menu) over:
  - Full uniform menu (23, 23, 19, 18, 17, 15 settings)
  - Compact 8-setting principled menu (7 on SDXL without pg):
      {tuned, base, LoRA 0.75, LoRA 0.5, particle guidance (pg=0.05), plain rewrites, rewrites@0.75, rewrites@0.5}
  - Minimal 6-setting menu (5 on SDXL without pg):
      {tuned, base, LoRA 0.75, particle guidance (pg=0.05), plain rewrites, rewrites@0.75}

Computes exact calibration GPU-hours using per-member measured mean_sec from calib_efficiency.json!
Writes: results/rev_dec2026/tier2/task3_compact_menu.json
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


def sd35_geneval_menu(L):
    ALPHAS = [f"{L}|a={a}" for a in (0.25, 0.5, 0.75, 1.25)]
    FWD = [f"tsw:{L}|tau={t}" for t in (0.2, 0.4, 0.6)]
    REV = [f"tsw:{L}|tau={t},rev=1" for t in (0.2, 0.4, 0.6)]
    KNOBS = [f"{L}|{x}" for x in ("pg=0.02", "pg=0.05", "cads=0.1", "ig=0.2-0.8", "cfg=3", "cfg=7", "eta=0.8")]
    extras = [f"pv1-{L}", f"pv1-{L}|a=0.75", f"pv1-{L}|a=0.5", f"pv3-{L}"]
    return list(dict.fromkeys([L, "base"] + ALPHAS + FWD + REV + KNOBS + extras))


MODELS = [
    dict(
        name="sd35-geneval-nokl",
        family="sd35m", bench="geneval200", score="geneval",
        L="geneval_nokl", Bm="base", pv="pv1-geneval_nokl",
        full_menu=sd35_geneval_menu("geneval_nokl"),
        compact8=["geneval_nokl", "base", "geneval_nokl|a=0.75", "geneval_nokl|a=0.5", "geneval_nokl|pg=0.05",
                  "pv1-geneval_nokl", "pv1-geneval_nokl|a=0.75", "pv1-geneval_nokl|a=0.5"],
        compact6=["geneval_nokl", "base", "geneval_nokl|a=0.75", "geneval_nokl|pg=0.05",
                  "pv1-geneval_nokl", "pv1-geneval_nokl|a=0.75"],
    ),
    dict(
        name="sd35-geneval-kl",
        family="sd35m", bench="geneval200", score="geneval",
        L="geneval_kl", Bm="base", pv="pv1-geneval_kl",
        full_menu=sd35_geneval_menu("geneval_kl"),
        compact8=["geneval_kl", "base", "geneval_kl|a=0.75", "geneval_kl|a=0.5", "geneval_kl|pg=0.05",
                  "pv1-geneval_kl", "pv1-geneval_kl|a=0.75", "pv1-geneval_kl|a=0.5"],
        compact6=["geneval_kl", "base", "geneval_kl|a=0.75", "geneval_kl|pg=0.05",
                  "pv1-geneval_kl", "pv1-geneval_kl|a=0.75"],
    ),
    dict(
        name="flux-geneval",
        family="flux", bench="geneval150_e2", score="geneval",
        L=MENUS["flux-geneval"]["L"], Bm=MENUS["flux-geneval"]["base"], pv="pv1-geneval_shi",
        full_menu=list(dict.fromkeys([MENUS["flux-geneval"]["L"], MENUS["flux-geneval"]["base"]] + MENUS["flux-geneval"]["corridor"] + MENUS["flux-geneval"]["knobs"] + ["pv1-geneval_shi", "pv1-geneval_shi|a=0.75", "pv1-geneval_shi|a=0.5", "pv3-geneval_shi"])),
        compact8=["geneval_shi", "base", "geneval_shi|a=0.75", "geneval_shi|a=0.5", "geneval_shi|pg=0.05",
                  "pv1-geneval_shi", "pv1-geneval_shi|a=0.75", "pv1-geneval_shi|a=0.5"],
        compact6=["geneval_shi", "base", "geneval_shi|a=0.75", "geneval_shi|pg=0.05",
                  "pv1-geneval_shi", "pv1-geneval_shi|a=0.75"],
    ),
    dict(
        name="flux-pick",
        family="flux", bench="diversity_v3_100", score="vqa_soft_tifa",
        L=MENUS["flux-pick"]["L"], Bm=MENUS["flux-pick"]["base"], pv="pv2-pickscore_shi",
        full_menu=list(dict.fromkeys([MENUS["flux-pick"]["L"], MENUS["flux-pick"]["base"]] + MENUS["flux-pick"]["corridor"] + MENUS["flux-pick"]["knobs"] + ["pv2-pickscore_shi", "pv2-pickscore_shi|a=0.75", "pv2-pickscore_shi|a=0.5"])),
        compact8=["pickscore_shi", "base", "pickscore_shi|a=0.75", "pickscore_shi|a=0.5", "pickscore_shi|pg=0.05",
                  "pv2-pickscore_shi", "pv2-pickscore_shi|a=0.75", "pv2-pickscore_shi|a=0.5"],
        compact6=["pickscore_shi", "base", "pickscore_shi|a=0.75", "pickscore_shi|pg=0.05",
                  "pv2-pickscore_shi", "pv2-pickscore_shi|a=0.75"],
    ),
    dict(
        name="sd35-pick-kl",
        family="sd35m", bench="diversity_v3_100", score="vqa_soft_tifa",
        L=MENUS["sd35-pick-kl"]["L"], Bm=MENUS["sd35-pick-kl"]["base"], pv="pv2-pickscore_kl",
        full_menu=list(dict.fromkeys([MENUS["sd35-pick-kl"]["L"], MENUS["sd35-pick-kl"]["base"]] + MENUS["sd35-pick-kl"]["corridor"] + MENUS["sd35-pick-kl"]["knobs"] + ["pv2-pickscore_kl", "pv2-pickscore_kl|a=0.75", "pv2-pickscore_kl|a=0.5"])),
        compact8=["pickscore_kl", "base", "pickscore_kl|a=0.75", "pickscore_kl|a=0.5", "pickscore_kl|pg=0.05",
                  "pv2-pickscore_kl", "pv2-pickscore_kl|a=0.75", "pv2-pickscore_kl|a=0.5"],
        compact6=["pickscore_kl", "base", "pickscore_kl|a=0.75", "pickscore_kl|pg=0.05",
                  "pv2-pickscore_kl", "pv2-pickscore_kl|a=0.75"],
    ),
    dict(
        name="sdxl-dpo",
        family="sdxl", bench="diversity_v3_100", score="vqa_soft_tifa",
        L=MENUS["sdxl-dpo"]["L"], Bm=MENUS["sdxl-dpo"]["base"], pv="pv2-dpo|cfg=5.0",
        full_menu=list(dict.fromkeys([MENUS["sdxl-dpo"]["L"], MENUS["sdxl-dpo"]["base"]] + MENUS["sdxl-dpo"]["corridor"] + MENUS["sdxl-dpo"]["knobs"] + ["pv2-dpo|cfg=5.0", "pv2-dpo_wi0.75|cfg=5.0", "pv2-dpo_wi0.5|cfg=5.0"])),
        compact8=["dpo|cfg=5.0", "base|cfg=5.0", "dpo_wi0.75|cfg=5.0", "dpo_wi0.5|cfg=5.0",
                  "pv2-dpo|cfg=5.0", "pv2-dpo_wi0.75|cfg=5.0", "pv2-dpo_wi0.5|cfg=5.0"],
        compact6=["dpo|cfg=5.0", "base|cfg=5.0", "dpo_wi0.75|cfg=5.0",
                  "pv2-dpo|cfg=5.0", "pv2-dpo_wi0.75|cfg=5.0"],
    ),
]


def load_model_tables(cfg):
    fam, bench, score = cfg["family"], cfg["bench"], cfg["score"]
    menu = cfg["full_menu"]
    meta = {p["id"]: p for p in load_prompts(bench)}
    sc = {m: load_scores(fam, m, bench, score) for m in menu}
    is_vlm = score == "vqa_soft_tifa"
    attr = {}
    if is_vlm:
        for m in menu:
            ap_ = os.path.join(run_dir(fam, member_tag(m), bench), "scores_vlmattr.jsonl")
            attr[m] = {(r["id"], r["j"]): r for r in read_jsonl(ap_)} if os.path.exists(ap_) else {}

    def _ok(pid, m):
        ok = all((pid, j) in sc[m] for j in range(N_SEEDS))
        if is_vlm:
            ok = ok and all((pid, j) in attr[m] for j in range(N_SEEDS) if sc[m][(pid, j)].get("correct"))
        return ok

    ids = sorted(pid for pid in meta if all(_ok(pid, m) for m in menu))
    P, M = len(ids), len(menu)

    cnts = {m: [] for m in menu}
    acc1 = np.zeros((M, P), dtype=np.float64)
    for pi, pid in enumerate(ids):
        keys = {}
        for mi, m in enumerate(menu):
            cors = [bool(sc[m][(pid, j)]["correct"]) for j in range(N_SEEDS)]
            acc1[mi, pi] = np.mean(cors)
            if is_vlm:
                keys[m] = [va.mode_key(attr[m][(pid, j)], va.ATTRS_MAIN) if cors[j] else None for j in range(N_SEEDS)]
            else:
                keys[m] = [md.geneval_mode_key(meta[pid], sc[m][(pid, j)]) for j in range(N_SEEDS)]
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
    return dict(ids=ids, P=P, M=M, MM=MM, FT=FT, acc1=acc1)


def fmt_choice(menu, b, L, pv):
    def lbl(m):
        if m == L:
            return "L"
        if m == pv:
            return "pv"
        return m.replace(L, "L")
    return ", ".join(f"{lbl(m)} x{bi}" for m, bi in zip(menu, b) if bi)


def run_model(cfg, timing_entry):
    data = load_model_tables(cfg)
    menu, L, Bm, pv = cfg["full_menu"], cfg["L"], cfg["Bm"], cfg["pv"]
    P, M, MM, FT, acc1 = data["P"], data["M"], data["MM"], data["FT"], data["acc1"]
    iL_full, iB_full = menu.index(L), menu.index(Bm)
    P_sel = P // 2

    submenus = {
        "full": list(range(M)),
        "compact8": [menu.index(m) for m in cfg["compact8"]],
        "compact6": [menu.index(m) for m in cfg["compact6"]],
    }

    cov_cache = {}
    acc_cache = {}

    def eval_b_full(b_full):
        if b_full not in cov_cache:
            prod = np.ones((P, MM), dtype=np.float64)
            a = np.zeros(P, dtype=np.float64)
            for mi, bi in enumerate(b_full):
                if bi:
                    prod = prod * FT[mi, bi]
                    a = a + bi * acc1[mi]
            cov_cache[b_full] = (1.0 - prod).sum(1)
            acc_cache[b_full] = a / K
        return cov_cache[b_full], acc_cache[b_full]

    def choose_on_submenu(active_idxs, sel):
        A = len(active_idxs)
        sub_FT = FT[active_idxs][:, :, sel, :]
        sub_acc = acc1[active_idxs][:, sel]
        Ps = len(sel)
        iL_a = active_idxs.index(iL_full)
        iB_a = active_idxs.index(iB_full)
        tA = float(sub_acc[iL_a].mean()) - ACC_TOL
        acc_m = sub_acc.mean(axis=1)
        F1_flat = np.ascontiguousarray(sub_FT[:, 1].reshape(A, Ps * MM))
        inv_Ps = 1.0 / Ps

        cands = {}
        for lam in LAMS:
            lk = float(lam) * K
            acc_bonus = (lk / K) * acc_m
            b = [0] * A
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
        for x in range(K + 1):
            b = [0] * A
            b[iL_a] += x
            b[iB_a] += K - x
            cands[tuple(b)] = None
        for i in range(A):
            b = [0] * A
            b[i] = K
            cands[tuple(b)] = None

        best_c, best_bf = -np.inf, None
        for b in cands:
            bf = [0] * M
            a_sum = 0.0
            for ai, bi in enumerate(b):
                if bi:
                    bf[active_idxs[ai]] = bi
                    a_sum += bi * acc_m[ai]
            bf = tuple(bf)
            am = a_sum / K
            if am >= tA - 1e-12:
                c_vec, _ = eval_b_full(bf)
                cm = float(c_vec[sel].mean())
                if cm > best_c:
                    best_c, best_bf = cm, bf
        return best_bf

    # 1. Exact 50 halvings (seed=1)
    r0 = np.random.default_rng(1)
    halv = {sn: [] for sn in submenus}
    for _ in range(N_HALVINGS):
        perm = r0.permutation(P)
        sel, ev = perm[:P_sel], perm[P_sel:]
        for sn, idxs in submenus.items():
            bf = choose_on_submenu(idxs, sel)
            c_vec, a_vec = eval_b_full(bf)
            halv[sn].append(dict(
                b=bf,
                choice=fmt_choice(menu, bf, L, pv),
                cov=float(c_vec[ev].mean()),
                acc=float(a_vec[ev].mean()),
            ))

    # 2. Paired prompt bootstrap (B=500 x H=2, seed=0) for Delta(compact - full)
    rng = np.random.default_rng(0)
    boot_cov = {sn: [] for sn in submenus}
    boot_diff = {sn: [] for sn in ("compact8", "compact6")}
    for _ in range(B_BOOT):
        idx = rng.integers(0, P, P)
        rr = {sn: [] for sn in submenus}
        for _ in range(H_BOOT):
            perm = idx[rng.permutation(P)]
            sel, ev = perm[:P_sel], perm[P_sel:]
            for sn, idxs in submenus.items():
                bf = choose_on_submenu(idxs, sel)
                c_vec, _ = eval_b_full(bf)
                rr[sn].append(float(c_vec[ev].mean()))
        for sn in submenus:
            boot_cov[sn].append(float(np.mean(rr[sn])))
        for sn in ("compact8", "compact6"):
            boot_diff[sn].append(float(np.mean([c - f for c, f in zip(rr[sn], rr["full"])])))

    full_chs = [r["choice"] for r in halv["full"]]
    full_modal = max(sorted(set(full_chs)), key=full_chs.count)
    full_cov = float(np.mean([r["cov"] for r in halv["full"]]))

    per_mem_sec = timing_entry["per_member"]
    full_gpu_h = float(P_sel * N_SEEDS * sum(per_mem_sec[m]["mean_sec"] for m in menu) / 3600.0)

    out_menus = {}
    for sn, idxs in submenus.items():
        m_list = [menu[i] for i in idxs]
        chs = [r["choice"] for r in halv[sn]]
        modal = max(sorted(set(chs)), key=chs.count)
        cov_m = float(np.mean([r["cov"] for r in halv[sn]]))
        acc_m = float(np.mean([r["acc"] for r in halv[sn]]))
        imgs = P_sel * N_SEEDS * len(m_list)
        gpu_h = float(P_sel * N_SEEDS * sum(per_mem_sec[m]["mean_sec"] for m in m_list) / 3600.0)
        entry = dict(
            menu_size=len(m_list),
            members=m_list,
            calib_images=imgs,
            calib_gpu_hours=gpu_h,
            speedup_vs_full=float(full_gpu_h / gpu_h),
            cov8=cov_m,
            cov8_se=float(np.std(boot_cov[sn], ddof=1)),
            acc=acc_m,
            modal_choice=modal,
            modal_choice_count=chs.count(modal),
            agree_with_full_modal_pct=float(100.0 * np.mean([c == full_modal for c in chs])),
            agree_per_halving_pct=float(100.0 * np.mean([c == fc for c, fc in zip(chs, full_chs)])),
            top_choices=dict(Counter(chs).most_common(5)),
        )
        if sn != "full":
            d_m = float(np.mean([r["cov"] - rf["cov"] for r, rf in zip(halv[sn], halv["full"])]))
            entry["delta_vs_full"] = dict(
                mean=d_m,
                se=float(np.std(boot_diff[sn], ddof=1)),
                ci95=[float(np.quantile(boot_diff[sn], 0.025)), float(np.quantile(boot_diff[sn], 0.975))],
            )
        out_menus[sn] = entry

    return dict(name=cfg["name"], P_total=P, P_sel=P_sel, menus=out_menus)


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    ce = json.load(open(os.path.join(RES, "rev_dec2026", "calib", "calib_efficiency.json")))
    t_by_name = {t["name"]: t for t in ce["timings"]}
    results = []
    for cfg in MODELS:
        print(f"[task3] Running compact-menu ablation for {cfg['name']}...", flush=True)
        r = run_model(cfg, t_by_name[cfg["name"]])
        results.append(r)
        mf = r["menus"]["full"]
        m8 = r["menus"]["compact8"]
        m6 = r["menus"]["compact6"]
        print(
            f"  {cfg['name']:18s}: full({mf['menu_size']:2d})={mf['cov8']:.2f} ({mf['calib_gpu_hours']:.1f}h) | "
            f"c8({m8['menu_size']})={m8['cov8']:.2f} (d={m8['delta_vs_full']['mean']:+.2f}±{m8['delta_vs_full']['se']:.2f}, "
            f"{m8['calib_gpu_hours']:.1f}h, {m8['speedup_vs_full']:.1f}x, modal={m8['modal_choice']}, agree={m8['agree_with_full_modal_pct']:.0f}%) | "
            f"c6({m6['menu_size']})={m6['cov8']:.2f} (d={m6['delta_vs_full']['mean']:+.2f}, {m6['calib_gpu_hours']:.1f}h)",
            flush=True,
        )
    jp = os.path.join(OUT_DIR, "task3_compact_menu.json")
    with open(jp, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"[task3] Wrote {jp}", flush=True)


if __name__ == "__main__":
    main()
