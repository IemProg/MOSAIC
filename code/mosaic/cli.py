"""MOSAIC command-line interface.

Subcommands:
  mosaic audit      Compute unbiased pass@k, correct-mode Cov_k, and variety debt from JSONL verdicts/modes.
  mosaic calibrate  Fit MOSAIC grid shares s* over a menu of operating settings (Algorithm 1).
  mosaic sample     Thin wrapper around `python -m mosaic.sample` (sharded GPU image sampling).
  mosaic score      Thin wrapper around `mosaic.score_{geneval,ocr,quality,vqa}`.

Examples:
  mosaic audit --tuned scores_tuned.jsonl --base scores_base.jsonl --ks 1,2,4,8,16
  mosaic calibrate --menu-dir ./menu_scores/ --tuned tuned --base base --k 8 --target-drop 0.02
  mosaic calibrate --setting tuned=t.jsonl --setting base=b.jsonl --setting rw075=r.jsonl --k 8 --margin 0.01
"""
from __future__ import annotations

import argparse
import gzip
import json
import os
import sys
from collections import Counter
from math import comb
from pathlib import Path
from typing import Any

import numpy as np
from scipy.stats import binom

from . import coverage as cv
from . import passk as pk

LAMS_1D = np.array([0.0, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0, 32.0, 64.0, 128.0, 1e6])
LAMS_2D_A = np.array([0.0, 0.5, 2.0, 8.0, 32.0, 1e4])
LAMS_2D_Q = np.array([0.0, 0.5, 2.0, 8.0, 32.0, 1e4])
DEFAULT_QUALITY_KEYS = ("quality", "pickscore", "hpsv21", "imagereward")


# --------------------------------------------------------------------------- I/O helpers
def _open_text(path: str | os.PathLike[str]):
    p = str(path)
    return gzip.open(p, "rt", encoding="utf-8") if p.endswith(".gz") else open(p, "r", encoding="utf-8")


def _extract_mode_key(row: dict[str, Any]) -> Any:
    for field in ("mode", "key", "sig"):
        if field in row:
            val = row[field]
            if isinstance(val, list):
                return tuple(val)
            return val
    return "__single_mode__" if row.get("correct") else None


def load_verdict_jsonl(path: str | os.PathLike[str]) -> dict[str, list[dict[str, Any]]]:
    """Load per-image verdict/mode rows from JSONL (or .jsonl.gz), grouped by prompt `id` and sorted by `j`."""
    by_prompt: dict[str, list[dict[str, Any]]] = {}
    with _open_text(path) as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            pid = str(row["id"])
            by_prompt.setdefault(pid, []).append(row)
    out: dict[str, list[dict[str, Any]]] = {}
    for pid, rows in sorted(by_prompt.items()):
        if all("j" in r for r in rows):
            rows = sorted(rows, key=lambda r: int(r["j"]))
        out[pid] = rows
    return out


def _detect_quality_key(pools: dict[str, dict[str, list[dict[str, Any]]]], requested: str | None) -> str | None:
    if requested:
        return requested
    sample_rows = [r for d in pools.values() for rows in d.values() for r in rows[:2]]
    for cand in DEFAULT_QUALITY_KEYS:
        if sample_rows and all(cand in r and r[cand] is not None for r in sample_rows):
            return cand
    return None


def _bootstrap_mean_ci(values: np.ndarray, n_boot: int, seed: int) -> dict[str, float | list[float]]:
    arr = np.asarray(values, dtype=np.float64)
    mean = float(arr.mean()) if len(arr) else float("nan")
    if n_boot <= 0 or len(arr) == 0:
        return {"mean": mean}
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(arr), size=(n_boot, len(arr)))
    means = arr[idx].mean(axis=1)
    return {
        "mean": mean,
        "se": float(np.std(means, ddof=1)) if n_boot > 1 else 0.0,
        "ci95": [float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))],
    }


# --------------------------------------------------------------------------- Variety debt & audit
def expected_distinct_given_correct(counts: np.ndarray, j: int) -> float:
    """Expected distinct modes among j draws without replacement from a pool with mode counts `counts`."""
    c = np.asarray(counts, dtype=int)
    n_correct = int(c.sum())
    jj = min(int(j), n_correct)
    if jj <= 0:
        return 0.0
    total = 0.0
    denom = comb(n_correct, jj)
    for ci in c:
        if ci > 0:
            rem = n_correct - int(ci)
            miss = comb(rem, jj) / denom if rem >= jj else 0.0
            total += 1.0 - miss
    return float(total)


def ideal_coverage_at_k(base_counts: np.ndarray, p_tuned: float, k: int) -> float:
    """Ideal equal-accuracy variety R_k(L) = E_{N ~ Bin(k, p_L)}[D^B_N] (Eq. 3)."""
    p = float(np.clip(p_tuned, 0.0, 1.0))
    return float(sum(binom.pmf(j, k, p) * expected_distinct_given_correct(base_counts, j) for j in range(k + 1)))


def audit_models(
    tuned_rows: dict[str, list[dict[str, Any]]],
    base_rows: dict[str, list[dict[str, Any]]] | None = None,
    ks: list[int] | tuple[int, ...] = (1, 2, 4, 8, 16),
    n_boot: int = 500,
    seed: int = 0,
) -> dict[str, Any]:
    """Compute unbiased pass@k, correct-mode Cov_k, and (when `base_rows` is given) variety debt."""
    ids = sorted(set(tuned_rows) & set(base_rows)) if base_rows is not None else sorted(tuned_rows)
    if not ids:
        raise ValueError("No overlapping prompt IDs found in input verdict files.")

    n_tuned = min(len(tuned_rows[pid]) for pid in ids)
    n_base = min(len(base_rows[pid]) for pid in ids) if base_rows is not None else n_tuned
    n_max_k = min(n_tuned, n_base)
    valid_ks = [int(k) for k in ks if 1 <= int(k) <= n_max_k]
    if not valid_ks:
        raise ValueError(f"No requested k in {ks} fits within available samples per prompt (min n = {n_max_k}).")

    cor_t = np.zeros((len(ids), n_tuned), dtype=bool)
    cor_b = np.zeros((len(ids), n_base), dtype=bool) if base_rows is not None else None
    cnt_t: list[np.ndarray] = []
    cnt_b: list[np.ndarray] = []

    for pi, pid in enumerate(ids):
        rt = tuned_rows[pid][:n_tuned]
        ct = np.array([bool(r.get("correct", False)) for r in rt], dtype=bool)
        kt = [_extract_mode_key(r) for r in rt]
        cor_t[pi] = ct

        if base_rows is not None:
            rb = base_rows[pid][:n_base]
            cb = np.array([bool(r.get("correct", False)) for r in rb], dtype=bool)
            kb = [_extract_mode_key(r) for r in rb]
            cor_b[pi] = cb
            lab = cv.pooled_modes({"tuned": {"correct": ct, "key": kt}, "base": {"correct": cb, "key": kb}})
            n_modes = int(max(lab["tuned"].max(initial=-1), lab["base"].max(initial=-1)) + 1)
            cnt_t.append(cv.mode_counts(lab["tuned"], n_modes))
            cnt_b.append(cv.mode_counts(lab["base"], n_modes))
        else:
            lab = cv.pooled_modes({"tuned": {"correct": ct, "key": kt}})
            n_modes = int(lab["tuned"].max(initial=-1) + 1)
            cnt_t.append(cv.mode_counts(lab["tuned"], n_modes))

    c_t = cor_t.sum(axis=1)
    acc_t = cor_t.mean(axis=1)
    result: dict[str, Any] = {
        "n_prompts": len(ids),
        "n_samples_tuned": int(n_tuned),
        "ks": valid_ks,
        "accuracy_tuned": _bootstrap_mean_ci(acc_t, n_boot, seed),
        "per_k": {},
    }

    if base_rows is not None and cor_b is not None:
        c_b = cor_b.sum(axis=1)
        acc_b = cor_b.mean(axis=1)
        result["n_samples_base"] = int(n_base)
        result["accuracy_base"] = _bootstrap_mean_ci(acc_b, n_boot, seed)
        collapse_k: int | None = None
        pass_loss_k: int | None = None

        for k in valid_ks:
            pk_t = pk.pass_at_k(n_tuned, c_t, k)
            pk_b = pk.pass_at_k(n_base, c_b, k)
            cov_t = np.array([cv.coverage_at_k(n_tuned, cnt_t[i], k) for i in range(len(ids))], dtype=np.float64)
            cov_b = np.array([cv.coverage_at_k(n_base, cnt_b[i], k) for i in range(len(ids))], dtype=np.float64)
            ideal_all = np.array([ideal_coverage_at_k(cnt_b[i], acc_t[i], k) for i in range(len(ids))], dtype=np.float64)
            debt_all = ideal_all - cov_t

            restricted_mask = c_b >= k
            n_restricted = int(restricted_mask.sum())

            pass_diff = _bootstrap_mean_ci(pk_t - pk_b, n_boot, seed + k)
            cov_diff = _bootstrap_mean_ci(cov_t - cov_b, n_boot, seed + 100 + k)
            if collapse_k is None and "ci95" in cov_diff and cov_diff["ci95"][1] < 0.0:
                collapse_k = k
            if pass_loss_k is None and "ci95" in pass_diff and pass_diff["ci95"][1] < 0.0:
                pass_loss_k = k

            debt_entry: dict[str, Any] = {
                "all_prompts": {
                    "n_prompts": len(ids),
                    "ideal": float(ideal_all.mean()),
                    "tuned": float(cov_t.mean()),
                    "debt": _bootstrap_mean_ci(debt_all, n_boot, seed + 200 + k),
                    "debt_pct": float(100.0 * debt_all.sum() / ideal_all.sum()) if ideal_all.sum() > 0 else 0.0,
                }
            }
            if n_restricted > 0:
                id_r = ideal_all[restricted_mask]
                ct_r = cov_t[restricted_mask]
                db_r = debt_all[restricted_mask]
                debt_entry["restricted"] = {
                    "n_prompts": n_restricted,
                    "ideal": float(id_r.mean()),
                    "tuned": float(ct_r.mean()),
                    "debt": _bootstrap_mean_ci(db_r, n_boot, seed + 300 + k),
                    "debt_pct": float(100.0 * db_r.sum() / id_r.sum()) if id_r.sum() > 0 else 0.0,
                }
            else:
                debt_entry["restricted"] = {"n_prompts": 0}

            result["per_k"][str(k)] = {
                "pass_at_k": {
                    "tuned": float(pk_t.mean()),
                    "base": float(pk_b.mean()),
                    "diff": pass_diff,
                },
                "cov_at_k": {
                    "tuned": float(cov_t.mean()),
                    "base": float(cov_b.mean()),
                    "diff": cov_diff,
                },
                "variety_debt": debt_entry,
            }
        result["collapse_k"] = collapse_k
        result["pass_loss_k"] = pass_loss_k
    else:
        for k in valid_ks:
            pk_t = pk.pass_at_k(n_tuned, c_t, k)
            cov_t = np.array([cv.coverage_at_k(n_tuned, cnt_t[i], k) for i in range(len(ids))], dtype=np.float64)
            result["per_k"][str(k)] = {
                "pass_at_k": _bootstrap_mean_ci(pk_t, n_boot, seed + k),
                "cov_at_k": _bootstrap_mean_ci(cov_t, n_boot, seed + 100 + k),
            }

    return result


# --------------------------------------------------------------------------- MOSAIC calibration (Algorithm 1)
def _build_fail_tables(
    menu: list[str],
    cnts: dict[str, list[np.ndarray]],
    ns: dict[str, np.ndarray],
    k: int,
    n_prompts: int,
) -> dict[str, np.ndarray]:
    max_modes = max((len(c) for m in menu for c in cnts[m]), default=1) or 1
    ftab: dict[str, np.ndarray] = {}
    for m in menu:
        tbl = np.ones((k + 1, n_prompts, max_modes), dtype=np.float64)
        for p, c in enumerate(cnts[m]):
            if len(c):
                n_mp = int(ns[m][p])
                for b in range(k + 1):
                    tbl[b, p, : len(c)] = pk.fail_all(n_mp, c, b)
        ftab[m] = tbl
    return ftab


def _cov_per_prompt(menu: list[str], shares: tuple[int, ...], ftab: dict[str, np.ndarray], n_prompts: int) -> np.ndarray:
    max_modes = next(iter(ftab.values())).shape[2]
    prod = np.ones((n_prompts, max_modes), dtype=np.float64)
    for m, bi in zip(menu, shares):
        if bi:
            prod = prod * ftab[m][bi]
    return (1.0 - prod).sum(axis=1)


def _weighted_per_prompt(menu: list[str], shares: tuple[int, ...], arrs: dict[str, np.ndarray], k: int) -> np.ndarray:
    out = np.zeros_like(next(iter(arrs.values())), dtype=np.float64)
    for m, bi in zip(menu, shares):
        if bi:
            out += (bi / k) * arrs[m]
    return out


def _greedy_shares(
    menu: list[str],
    k: int,
    w: np.ndarray,
    ftab: dict[str, np.ndarray],
    acc1: dict[str, np.ndarray],
    lam_a: float,
    qual1: dict[str, np.ndarray] | None = None,
    lam_q: float = 0.0,
) -> tuple[int, ...]:
    n_prompts, max_modes = next(iter(ftab.values())).shape[1:]
    b = [0] * len(menu)
    prod = np.ones((n_prompts, max_modes), dtype=np.float64)
    for _ in range(k):
        best_val = -np.inf
        best_i = 0
        best_prod = prod
        for i, m in enumerate(menu):
            tbl = ftab[m]
            if b[i] == 0:
                newp = prod * tbl[1]
            elif (tbl[b[i]] == 0.0).any():
                newp = np.ones((n_prompts, max_modes), dtype=np.float64)
                for j, mj in enumerate(menu):
                    bj = b[j] + (1 if j == i else 0)
                    if bj:
                        newp = newp * ftab[mj][bj]
            else:
                newp = prod / tbl[b[i]] * tbl[b[i] + 1]
            val = float(w @ (1.0 - newp).sum(axis=1)) + lam_a * float(w @ acc1[m]) / k
            if qual1 is not None and lam_q != 0.0:
                val += lam_q * float(w @ qual1[m]) / k
            if val > best_val:
                best_val = val
                best_i = i
                best_prod = newp
        b[best_i] += 1
        prod = best_prod
    return tuple(b)


def _select_on_indices(
    menu: list[str],
    tuned: str,
    base: str | None,
    k: int,
    sel: np.ndarray,
    ftab: dict[str, np.ndarray],
    acc1: dict[str, np.ndarray],
    target_drop: float | None,
    margin: float,
    qual1: dict[str, np.ndarray] | None = None,
    quality_retention: float | None = None,
    quality_margin: float = 0.0,
) -> dict[str, Any]:
    n_prompts = len(acc1[tuned])
    w = np.bincount(sel, minlength=n_prompts).astype(np.float64) / len(sel)

    candidates: set[tuple[int, ...]] = set()
    # 1. Single-setting grids
    for i in range(len(menu)):
        s = [0] * len(menu)
        s[i] = k
        candidates.add(tuple(s))
    # 2. Naive {tuned, base} splits
    if base is not None and base in menu and base != tuned:
        it, ib = menu.index(tuned), menu.index(base)
        for a in range(k + 1):
            s = [0] * len(menu)
            s[it] = a
            s[ib] = k - a
            candidates.add(tuple(s))
    # 3. Greedy Lagrangian portfolios (1D accuracy sweep)
    for lam in LAMS_1D:
        candidates.add(_greedy_shares(menu, k, w, ftab, acc1, float(lam * k)))
    # 4. 2D (accuracy, quality) sweep when quality retention is active
    qual_norm = None
    q_star = None
    if quality_retention is not None and qual1 is not None:
        q_tuned = float(qual1[tuned][sel].mean())
        if base is not None and base in qual1:
            q_base = float(qual1[base][sel].mean())
            gap = q_tuned - q_base
            q_star = q_base + quality_retention * gap + quality_margin
            scale = max(abs(gap), 1e-6)
            qual_norm = {m: (qual1[m] - q_base) / scale for m in menu}
        else:
            q_star = quality_retention * q_tuned + quality_margin
            scale = max(abs(q_tuned), 1e-6)
            qual_norm = {m: qual1[m] / scale for m in menu}
        for la in LAMS_2D_A:
            for lq in LAMS_2D_Q:
                candidates.add(_greedy_shares(menu, k, w, ftab, acc1, float(la * k), qual_norm, float(lq * k)))

    a_star = 0.0 if target_drop is None else float(acc1[tuned][sel].mean()) - float(target_drop) + float(margin)

    def _pick(pool: list[tuple[int, ...]]):
        best_s = None
        best_cov = -np.inf
        for s in pool:
            a_val = float(_weighted_per_prompt(menu, s, acc1, k)[sel].mean())
            if a_val < a_star - 1e-12:
                continue
            if q_star is not None and qual1 is not None:
                q_val = float(_weighted_per_prompt(menu, s, qual1, k)[sel].mean())
                if q_val < q_star - 1e-12:
                    continue
            c_val = float(_cov_per_prompt(menu, s, ftab, n_prompts)[sel].mean())
            if c_val > best_cov + 1e-12:
                best_cov = c_val
                best_s = s
        return best_s

    chosen = _pick(sorted(candidates))
    feasible = chosen is not None
    if chosen is None:
        # Fallback: tuned grid
        s_fallback = [0] * len(menu)
        s_fallback[menu.index(tuned)] = k
        chosen = tuple(s_fallback)

    singles = [tuple(k if j == i else 0 for j in range(len(menu))) for i in range(len(menu))]
    best_single = _pick(singles)

    naive_best = None
    if base is not None and base in menu and base != tuned:
        it, ib = menu.index(tuned), menu.index(base)
        naive_pool = []
        for a in range(k + 1):
            s = [0] * len(menu)
            s[it] = a
            s[ib] = k - a
            naive_pool.append(tuple(s))
        naive_best = _pick(naive_pool)

    return {
        "shares": chosen,
        "feasible": feasible,
        "target_acc": a_star,
        "target_quality": q_star,
        "best_single": best_single,
        "naive_best": naive_best,
        "n_candidates": len(candidates),
    }


def _shares_dict(menu: list[str], shares: tuple[int, ...]) -> dict[str, int]:
    return {m: int(b) for m, b in zip(menu, shares) if b > 0}


def calibrate_menu(
    pools: dict[str, dict[str, list[dict[str, Any]]]],
    tuned: str = "tuned",
    base: str | None = "base",
    k: int = 8,
    target_drop: float | None = 0.02,
    margin: float = 0.0,
    quality_retention: float | None = None,
    quality_key: str | None = None,
    quality_margin: float = 0.0,
    eval_halvings: int = 0,
    seed: int = 1,
) -> dict[str, Any]:
    """Run MOSAIC grid calibration (Algorithm 1) over precomputed per-setting verdict/mode pools."""
    menu = list(pools.keys())
    if tuned not in pools:
        raise ValueError(f"--tuned setting '{tuned}' not found in menu {menu}.")
    if base is not None and base not in pools:
        base = None

    ids = sorted(set.intersection(*(set(pools[m].keys()) for m in menu)))
    if not ids:
        raise ValueError("No common prompt IDs across all menu settings.")
    n_prompts = len(ids)

    ns: dict[str, np.ndarray] = {}
    acc1: dict[str, np.ndarray] = {}
    for m in menu:
        n_arr = np.array([len(pools[m][pid]) for pid in ids], dtype=int)
        if int(n_arr.min()) < k:
            raise ValueError(f"Setting '{m}' has min {int(n_arr.min())} samples/prompt, which is < k={k}.")
        ns[m] = n_arr
        acc1[m] = np.array([np.mean([bool(r.get("correct", False)) for r in pools[m][pid]]) for pid in ids], dtype=np.float64)

    q_key = _detect_quality_key(pools, quality_key)
    qual1: dict[str, np.ndarray] | None = None
    if quality_retention is not None:
        if q_key is None:
            raise ValueError(
                "--quality-retention requires a quality score column in the JSONL rows "
                f"(pass --quality-key or include one of {DEFAULT_QUALITY_KEYS})."
            )
        qual1 = {}
        for m in menu:
            vals = []
            for pid in ids:
                q_rows = [r.get(q_key) for r in pools[m][pid]]
                if any(v is None for v in q_rows):
                    raise ValueError(f"Missing quality key '{q_key}' for setting '{m}', prompt '{pid}'.")
                vals.append(float(np.mean(q_rows)))
            qual1[m] = np.array(vals, dtype=np.float64)
    elif q_key is not None:
        try:
            qual1 = {
                m: np.array([float(np.mean([r[q_key] for r in pools[m][pid]])) for pid in ids], dtype=np.float64)
                for m in menu
            }
        except KeyError:
            qual1 = None

    # Pool mode keys across all menu settings per prompt
    cnts: dict[str, list[np.ndarray]] = {m: [] for m in menu}
    for pid in ids:
        members_arg = {
            m: {
                "correct": np.array([bool(r.get("correct", False)) for r in pools[m][pid]], dtype=bool),
                "key": [_extract_mode_key(r) for r in pools[m][pid]],
            }
            for m in menu
        }
        lab = cv.pooled_modes(members_arg)
        n_modes = int(max(l.max(initial=-1) for l in lab.values()) + 1)
        for m in menu:
            cnts[m].append(cv.mode_counts(lab[m], n_modes))

    ftab = _build_fail_tables(menu, cnts, ns, k, n_prompts)

    # Full-dataset calibration fit
    all_idx = np.arange(n_prompts)
    fit = _select_on_indices(
        menu, tuned, base, k, all_idx, ftab, acc1, target_drop, margin, qual1, quality_retention, quality_margin
    )
    chosen = fit["shares"]
    tuned_shares = tuple(k if m == tuned else 0 for m in menu)

    def _eval_shares(shares: tuple[int, ...] | None, idx: np.ndarray) -> dict[str, Any] | None:
        if shares is None:
            return None
        cov_v = float(_cov_per_prompt(menu, shares, ftab, n_prompts)[idx].mean())
        acc_v = float(_weighted_per_prompt(menu, shares, acc1, k)[idx].mean())
        out = {"shares": _shares_dict(menu, shares), "cov_k": cov_v, "grid_acc": acc_v}
        if qual1 is not None:
            out["quality"] = float(_weighted_per_prompt(menu, shares, qual1, k)[idx].mean())
        return out

    mosaic_full = _eval_shares(chosen, all_idx)
    tuned_full = _eval_shares(tuned_shares, all_idx)
    best_single_full = _eval_shares(fit["best_single"], all_idx)
    naive_full = _eval_shares(fit["naive_best"], all_idx)

    gain_pct = (
        float(100.0 * (mosaic_full["cov_k"] - tuned_full["cov_k"]) / tuned_full["cov_k"])
        if tuned_full["cov_k"] > 0
        else 0.0
    )

    out: dict[str, Any] = {
        "k": int(k),
        "n_prompts": int(n_prompts),
        "menu": menu,
        "tuned": tuned,
        "base": base,
        "target_drop": target_drop,
        "margin": float(margin),
        "quality_key": q_key if qual1 is not None else None,
        "quality_retention": quality_retention,
        "quality_margin": float(quality_margin),
        "feasible": bool(fit["feasible"]),
        "target_acc": float(fit["target_acc"]),
        "target_quality": float(fit["target_quality"]) if fit["target_quality"] is not None else None,
        "n_candidates": int(fit["n_candidates"]),
        "recipe": mosaic_full,
        "baselines": {
            "tuned": tuned_full,
            "best_single": best_single_full,
            "naive_mix": naive_full,
        },
        "gain_vs_tuned_pct": gain_pct,
    }

    if eval_halvings > 0:
        if n_prompts < 2:
            raise ValueError("Held-out halving evaluation requires at least 2 prompts.")
        rng = np.random.default_rng(seed)
        covs, accs, met_target, bs_covs = [], [], [], []
        recipe_counts: Counter[tuple[int, ...]] = Counter()
        for _ in range(eval_halvings):
            perm = rng.permutation(n_prompts)
            sel, ev = perm[: n_prompts // 2], perm[n_prompts // 2 :]
            hfit = _select_on_indices(
                menu, tuned, base, k, sel, ftab, acc1, target_drop, margin, qual1, quality_retention, quality_margin
            )
            sh = hfit["shares"]
            recipe_counts[sh] += 1
            ev_cov = float(_cov_per_prompt(menu, sh, ftab, n_prompts)[ev].mean())
            ev_acc = float(_weighted_per_prompt(menu, sh, acc1, k)[ev].mean())
            covs.append(ev_cov)
            accs.append(ev_acc)
            ev_target = 0.0 if target_drop is None else float(acc1[tuned][ev].mean()) - float(target_drop)
            ok = ev_acc >= ev_target - 1e-12
            if quality_retention is not None and qual1 is not None:
                ev_q = float(_weighted_per_prompt(menu, sh, qual1, k)[ev].mean())
                q_t_ev = float(qual1[tuned][ev].mean())
                if base is not None and base in qual1:
                    q_b_ev = float(qual1[base][ev].mean())
                    q_floor_ev = q_b_ev + quality_retention * (q_t_ev - q_b_ev)
                else:
                    q_floor_ev = quality_retention * q_t_ev
                ok = ok and (ev_q >= q_floor_ev - 1e-12)
            met_target.append(ok)
            if hfit["best_single"] is not None:
                bs_covs.append(float(_cov_per_prompt(menu, hfit["best_single"], ftab, n_prompts)[ev].mean()))

        modal_shares, modal_cnt = recipe_counts.most_common(1)[0]
        out["heldout"] = {
            "n_halvings": int(eval_halvings),
            "cov_k": float(np.mean(covs)),
            "grid_acc": float(np.mean(accs)),
            "target_meeting_rate": float(np.mean(met_target)),
            "modal_recipe": _shares_dict(menu, modal_shares),
            "modal_frequency": float(modal_cnt / eval_halvings),
            "best_single_cov_k": float(np.mean(bs_covs)) if bs_covs else None,
        }

    return out


# --------------------------------------------------------------------------- CLI command handlers
def _cmd_audit(args: argparse.Namespace) -> int:
    tuned_rows = load_verdict_jsonl(args.tuned)
    base_rows = load_verdict_jsonl(args.base) if args.base else None
    ks = [int(x.strip()) for x in args.ks.split(",") if x.strip()]
    res = audit_models(tuned_rows, base_rows, ks=ks, n_boot=args.bootstrap, seed=args.seed)

    print(f"MOSAIC Audit  (prompts={res['n_prompts']}, n_tuned={res['n_samples_tuned']}"
          + (f", n_base={res['n_samples_base']}" if "n_samples_base" in res else "") + ")")
    print(f"  Grid accuracy: tuned = {100 * res['accuracy_tuned']['mean']:.1f}%"
          + (f"  |  base = {100 * res['accuracy_base']['mean']:.1f}%" if "accuracy_base" in res else ""))
    if base_rows is not None:
        print(f"  collapse_k = {res['collapse_k']}  |  pass_loss_k = {res['pass_loss_k']}")
        print(f"  {'k':>3} | {'pass@k (T/B)':>15} | {'Cov_k (T/B)':>15} | {'diff Cov_k':>14} | {'debt@k (restr.)':>22}")
        print("  " + "-" * 78)
        for k in res["ks"]:
            row = res["per_k"][str(k)]
            p = row["pass_at_k"]
            c = row["cov_at_k"]
            d = row["variety_debt"]["restricted"]
            if d["n_prompts"] > 0:
                d_str = f"{d['debt']['mean']:+.2f} ({d['debt_pct']:.1f}%, P={d['n_prompts']})"
            else:
                da = row["variety_debt"]["all_prompts"]
                d_str = f"{da['debt']['mean']:+.2f} ({da['debt_pct']:.1f}%, all)"
            se_str = f" +/-{c['diff']['se']:.2f}" if "se" in c["diff"] else ""
            print(f"  {k:>3} | {p['tuned']:6.3f} / {p['base']:6.3f} | {c['tuned']:6.2f} / {c['base']:6.2f} | "
                  f"{c['diff']['mean']:+6.2f}{se_str:<7} | {d_str:>22}")
    else:
        print(f"  {'k':>3} | {'pass@k':>10} | {'Cov_k':>10}")
        print("  " + "-" * 30)
        for k in res["ks"]:
            row = res["per_k"][str(k)]
            print(f"  {k:>3} | {row['pass_at_k']['mean']:10.3f} | {row['cov_at_k']['mean']:10.2f}")

    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
        print(f"Wrote audit report to {args.out}")
    return 0


def _load_menu_from_args(args: argparse.Namespace) -> dict[str, dict[str, list[dict[str, Any]]]]:
    pools: dict[str, dict[str, list[dict[str, Any]]]] = {}
    if args.menu_dir:
        d = Path(args.menu_dir)
        if not d.is_dir():
            raise SystemExit(f"--menu-dir does not exist: {d}")
        for fp in sorted(list(d.glob("*.jsonl")) + list(d.glob("*.jsonl.gz"))):
            stem = fp.name[:-len(".jsonl.gz")] if fp.name.endswith(".jsonl.gz") else fp.stem
            pools[stem] = load_verdict_jsonl(fp)
    for spec in args.setting or []:
        if "=" not in spec:
            raise SystemExit(f"Invalid --setting '{spec}'. Expected format: NAME=PATH.jsonl")
        name, path = spec.split("=", 1)
        pools[name.strip()] = load_verdict_jsonl(path.strip())
    if not pools:
        raise SystemExit("Provide a menu via --menu-dir DIR and/or repeated --setting NAME=PATH.jsonl.")
    return pools


def _cmd_calibrate(args: argparse.Namespace) -> int:
    pools = _load_menu_from_args(args)
    target_drop = None if args.unconstrained else args.target_drop
    res = calibrate_menu(
        pools=pools,
        tuned=args.tuned,
        base=None if args.no_base else args.base,
        k=args.k,
        target_drop=target_drop,
        margin=args.margin,
        quality_retention=args.quality_retention,
        quality_key=args.quality_key,
        quality_margin=args.quality_margin,
        eval_halvings=args.eval_halvings,
        seed=args.seed,
    )

    rec = res["recipe"]
    tun = res["baselines"]["tuned"]
    bs = res["baselines"]["best_single"]
    shares_fmt = ", ".join(f"{m} x{cnt}" for m, cnt in rec["shares"].items())
    print(f"MOSAIC Calibration  (k={res['k']}, menu={len(res['menu'])} settings, prompts={res['n_prompts']})")
    print(f"  Target accuracy : >= {100 * res['target_acc']:.1f}%"
          + (f"  |  Target quality ({res['quality_key']}): >= {res['target_quality']:.3f}"
             if res["target_quality"] is not None else ""))
    print(f"  Selected recipe : {shares_fmt}  (feasible={res['feasible']})")
    print(f"  MOSAIC          : Cov_{res['k']} = {rec['cov_k']:.2f}  |  acc = {100 * rec['grid_acc']:.1f}%"
          + (f"  |  {res['quality_key']} = {rec['quality']:.3f}" if "quality" in rec else "")
          + f"  ({res['gain_vs_tuned_pct']:+.1f}% vs tuned)")
    print(f"  Tuned alone     : Cov_{res['k']} = {tun['cov_k']:.2f}  |  acc = {100 * tun['grid_acc']:.1f}%")
    if bs is not None:
        bs_fmt = ", ".join(f"{m} x{cnt}" for m, cnt in bs["shares"].items())
        print(f"  Best single     : Cov_{res['k']} = {bs['cov_k']:.2f}  |  acc = {100 * bs['grid_acc']:.1f}%  ({bs_fmt})")
    if "heldout" in res:
        ho = res["heldout"]
        m_fmt = ", ".join(f"{m} x{cnt}" for m, cnt in ho["modal_recipe"].items())
        print(f"  Held-out ({ho['n_halvings']}x)  : Cov_{res['k']} = {ho['cov_k']:.2f}  |  acc = {100 * ho['grid_acc']:.1f}%"
              f"  |  target met = {100 * ho['target_meeting_rate']:.1f}%  |  modal = {m_fmt} ({100 * ho['modal_frequency']:.0f}%)")

    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
        print(f"Wrote calibration recipe to {args.out}")
    return 0


def _cmd_sample(args: argparse.Namespace) -> int:
    rest = list(args.args)
    if rest and rest[0] == "--":
        rest = rest[1:]
    if not rest:
        print("Thin dispatcher to `python -m mosaic.sample` (sharded GPU sampling).")
        print("Example:\n  mosaic sample --family sd35m --members base,geneval_kl --bench geneval200 --n 16 --batch 8")
        print("\nRun `mosaic sample --help` to inspect all sampling flags.")
        return 0
    from . import sample as sample_mod

    return int(sample_mod.main(rest) or 0)


def _cmd_score(args: argparse.Namespace) -> int:
    scorer_map = {
        "geneval": "mosaic.score_geneval",
        "ocr": "mosaic.score_ocr",
        "quality": "mosaic.score_quality",
        "vqa": "mosaic.score_vqa",
    }
    mod_name = scorer_map[args.scorer]
    rest = list(args.args)
    if rest and rest[0] == "--":
        rest = rest[1:]
    if not rest:
        print(f"Thin dispatcher to `python -m {mod_name}`.")
        print(f"Run `mosaic score {args.scorer} -- --help` or `python -m {mod_name} --help` for full options.")
        print("See code/ENV.md for scorer environment details (e.g., geneval/PaddleOCR vs mosaic env).")
        return 0
    import importlib

    mod = importlib.import_module(mod_name)
    return int(mod.main(rest) or 0)


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="mosaic",
        description="MOSAIC: audit variety debt and calibrate training-free sampling grids for reward-tuned T2I models.",
    )
    sub = ap.add_subparsers(dest="cmd", required=True)

    # ---- mosaic audit
    pa = sub.add_parser(
        "audit",
        help="Compute unbiased pass@k, correct-mode Cov_k, and variety debt from per-prompt verdict/mode JSONL files.",
    )
    pa.add_argument("--tuned", "--scores", dest="tuned", required=True, help="JSONL(.gz) of tuned model verdicts/modes")
    pa.add_argument("--base", default=None, help="Optional JSONL(.gz) of base model verdicts/modes (enables paired diff & debt)")
    pa.add_argument("--ks", default="1,2,4,8,16", help="Comma-separated grid sizes k (default: 1,2,4,8,16)")
    pa.add_argument("-B", "--bootstrap", type=int, default=500, help="Bootstrap resamples over prompts (0 disables; default: 500)")
    pa.add_argument("--seed", type=int, default=0, help="RNG seed (default: 0)")
    pa.add_argument("--out", default=None, help="Optional output JSON path")
    pa.set_defaults(func=_cmd_audit)

    # ---- mosaic calibrate
    pc = sub.add_parser(
        "calibrate",
        help="Fit MOSAIC grid shares s* over precomputed per-setting score tables (Algorithm 1).",
    )
    pc.add_argument("--menu-dir", default=None, help="Directory of <setting>.jsonl[.gz] files forming the candidate menu")
    pc.add_argument("--setting", action="append", default=[], help="Explicit menu entry NAME=PATH.jsonl (repeatable)")
    pc.add_argument("--tuned", default="tuned", help="Name of the reward-tuned reference setting (default: tuned)")
    pc.add_argument("--base", default="base", help="Name of the base model setting if present (default: base)")
    pc.add_argument("--no-base", action="store_true", help="Do not use a base setting reference")
    pc.add_argument("--k", type=int, default=8, help="Target grid size k (default: 8)")
    pc.add_argument("--target-drop", type=float, default=0.02, help="Allowed accuracy drop below tuned (default: 0.02 = 2 pts)")
    pc.add_argument("--unconstrained", action="store_true", help="Disable accuracy constraint (maximize Cov_k freely)")
    pc.add_argument("--margin", type=float, default=0.0, help="Safety margin added to calibration accuracy floor (e.g. 0.01)")
    pc.add_argument("--quality-retention", type=float, default=None,
                    help="Minimum fraction of tuned-base quality gain to retain (e.g. 0.75 for >=75%% retention)")
    pc.add_argument("--quality-key", default=None, help="JSONL score field for quality constraint (default: auto-detect)")
    pc.add_argument("--quality-margin", type=float, default=0.0, help="Safety margin added to calibration quality floor")
    pc.add_argument("--eval-halvings", type=int, default=0, help="Run N held-out 50/50 prompt halvings (default: 0)")
    pc.add_argument("--seed", type=int, default=1, help="RNG seed for held-out halvings (default: 1)")
    pc.add_argument("--out", default=None, help="Optional output JSON recipe path")
    pc.set_defaults(func=_cmd_calibrate)

    # ---- mosaic sample
    ps = sub.add_parser(
        "sample",
        help="Thin dispatch wrapper to `mosaic.sample` (sharded GPU image sampling).",
        add_help=False,
    )
    ps.add_argument("args", nargs=argparse.REMAINDER)
    ps.set_defaults(func=_cmd_sample)

    # ---- mosaic score
    psc = sub.add_parser(
        "score",
        help="Thin dispatch wrapper to `mosaic.score_{geneval,ocr,quality,vqa}`.",
    )
    psc.add_argument("scorer", choices=["geneval", "ocr", "quality", "vqa"], help="Scorer module to invoke")
    psc.add_argument("args", nargs=argparse.REMAINDER, help="Arguments forwarded to the scorer (prefix with --)")
    psc.set_defaults(func=_cmd_score)

    return ap


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
