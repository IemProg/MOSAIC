"""Public API: correct-mode coverage@k and pass@k for (reward-tuned) text-to-image models.

Two entry points:

* ``evaluate_verdicts(correct, keys=..., emb=..., reference=...)``: CPU-only statistics from per-image verdicts and
  mode features you already have. This is the exact code path of the audit table (it calls the audit's
  ``summarize_tables`` with tables built from the unbiased estimators of ``_core.passk`` / ``_core.coverage``), so
  numbers are identical to the paper's ``summary.json`` files (tools/reproduce_audit.py checks this, tolerance 0).
* ``evaluate(images_by_prompt, prompts, verifier="softtifa", modes="auto", reference=None)``: end-to-end; runs the
  frozen held-out verifier and the mode featurizers (GPU, via the vendored entry points, unchanged) and then calls
  ``evaluate_verdicts``.

Definitions (frozen protocol, protocol/configs/modes.yaml and protocol/results/audit/PROTOCOL.md):
  pass@k        P(at least one of k images is correct), unbiased estimator 1 - C(n-c, k)/C(n, k) (Chen et al. 2021).
  coverage@k    expected number of distinct CORRECT modes hit by k images, unbiased estimator
                sum_m [1 - C(n - n_m, k)/C(n, k)]; modes are computed on the pooled correct images of all compared
                models of a prompt (so a reference and a tuned model share one mode vocabulary).
  grid accuracy expected fraction of correct images in a k-grid (= per-image accuracy for a single model; for a
                MOSAIC split a/(k-a) it is (a acc_S + (k-a) acc_C)/k).
  collapse k    smallest k at which the 95% paired-bootstrap CI of coverage_S - coverage_C lies entirely below 0.
  pass-loss k   the same for pass@k.
"""
from __future__ import annotations

import json
import os
from typing import Any, Callable, Iterable, Mapping, Sequence

import numpy as np

from ._core import coverage as cv
from ._core import modes as md
from ._core import passk as pk
from ._core.backbones import audit as _audit

TAU_DINO = _audit.TAU_DINO      # 0.34, frozen GenEval calibration (protocol/configs/modes_calibrated.json)
TAU_OCR = _audit.TAU_OCR        # 0.26

__all__ = ["evaluate", "evaluate_verdicts", "mode_counts_per_prompt", "TAU_DINO", "TAU_OCR"]


# ----------------------------------------------------------------------------------------------- helpers
def _as_keys(correct: np.ndarray, keys) -> list:
    """keys None -> every correct image has the same discrete key 'c' (pure embedding clustering / pass@k)."""
    if keys is None:
        return [["c" if c else None for c in row] for row in correct]
    out = []
    for i, row in enumerate(keys):
        out.append([(k if correct[i, j] else None) for j, k in enumerate(row)])
    return out


def mode_counts_per_prompt(correct: Mapping[str, np.ndarray], keys: Mapping[str, list] | None = None,
                           emb: Mapping[str, np.ndarray] | None = None, tau: float | None = None,
                           ids: Sequence[str] | None = None) -> list[dict]:
    """Pooled correct-mode labels per prompt -> list of dict(id, n_<member>, cnt_<member>, n_modes).

    correct[m] (P, n) bool; keys[m] P lists of n hashable discrete keys (ignored for incorrect images);
    emb[m] (P, n, d) L2-normalised embeddings (then a mode is (key, agglomerative cluster at cosine distance tau of
    the pooled correct images), exactly mosaic.modes.mode_labels).
    """
    mem = list(correct)
    P = next(iter(correct.values())).shape[0]
    K = {m: _as_keys(np.asarray(correct[m], bool), None if keys is None else keys.get(m)) for m in mem}
    out = []
    for i in range(P):
        kb = {m: K[m][i] for m in mem}
        eb = {m: np.asarray(emb[m][i]) for m in mem} if emb is not None else None
        lab = md.mode_labels(kb, eb, tau)
        M = int(max(lab[m].max(initial=-1) for m in mem) + 1)
        row = dict(id=(ids[i] if ids is not None else i), n_modes=M)
        for m in mem:
            row["n_" + m] = len(kb[m])
            row["cnt_" + m] = cv.mode_counts(lab[m], M)
        out.append(row)
    return out


def _q(v):
    return [float(np.quantile(v, 0.025)), float(np.quantile(v, 0.975))]


def _single_model(correct, pm, K, B, seed):
    """No reference: pass@k / coverage@k of one model with paired prompt-bootstrap CIs."""
    P, n = correct.shape
    c = correct.sum(1)
    Tp = {k: pk.pass_at_k(n, c, k) for k in K}
    Tc = {k: np.array([cv.coverage_at_k(p["n_S"], p["cnt_S"], k) for p in pm]) for k in K}
    acc = correct.mean(1)
    rng = np.random.default_rng(seed)
    bp, bc, ba = {k: [] for k in K}, {k: [] for k in K}, []
    for _ in range(B):
        idx = rng.integers(0, P, P)
        for k in K:
            bp[k].append(Tp[k][idx].mean()); bc[k].append(Tc[k][idx].mean())
        ba.append(acc[idx].mean())
    return dict(
        accuracy=float(acc.mean()), accuracy_ci=_q(ba),
        pass_at_k={k: dict(value=float(Tp[k].mean()), ci=_q(bp[k])) for k in K},
        coverage_at_k={k: dict(value=float(Tc[k].mean()), ci=_q(bc[k])) for k in K},
    )


# ----------------------------------------------------------------------------------------------- main API (CPU)
def evaluate_verdicts(correct, keys=None, emb=None, tau: float | None = None, *, reference: Mapping | None = None,
                      ids: Sequence[str] | None = None, k_max: int | None = None, B: int = 1000, H: int = 10,
                      seed: int = 0, grid_acc: bool = True) -> dict:
    """Statistics from per-image verdicts.

    correct : (P, n) bool, image j of prompt i judged correct by the verifier.
    keys    : optional P x n discrete mode keys (e.g. VLM attribute tuples, GenEval layout signatures).
    emb     : optional (P, n, d) image embeddings (DINOv2-base CLS, L2-normalised) clustered at cosine distance tau.
    reference : optional dict(correct=..., keys=..., emb=...) for the base model with the SAME prompts and paired
              seeds; then modes are pooled over both models, and the result has S - C differences with paired
              bootstrap CIs, collapse k, pass-loss k, MOSAIC held-out gain and grid accuracies (audit protocol).
    grid_acc : with a reference, also report grid accuracies of the held-out MOSAIC split. NOTE: as in the audit
              code, this draws extra halvings from the same bootstrap RNG, so CIs of the other quantities differ in
              bootstrap resampling noise between grid_acc=True (audit main rows) and False (audit held-out-verifier block).
    Returns a JSON-serialisable dict.
    """
    S = np.asarray(correct, bool)
    P, n = S.shape
    if emb is not None and tau is None:
        raise ValueError("tau is required with embeddings (protocol: TAU_DINO=0.34, TAU_OCR=0.26)")
    k_max = k_max or n
    K = list(range(1, k_max + 1))
    base = dict(P=P, n=n, K=K, B=B, H=H, seed=seed, tau=tau, mode_features=("keys" if keys is not None else "") +
                ("+emb" if emb is not None else "") or "none (all correct images one mode = pass@k)")
    if reference is None:
        pm = mode_counts_per_prompt({"S": S}, None if keys is None else {"S": keys},
                                    None if emb is None else {"S": np.asarray(emb)}, tau, ids)
        out = _single_model(S, pm, K, B, seed)
        out["n_modes_pooled"] = float(np.mean([p["n_modes"] for p in pm]))
        return {**base, **out}

    C = np.asarray(reference["correct"], bool)
    if C.shape[0] != P:
        raise ValueError("reference must cover the same prompts in the same order")
    nC = C.shape[1]
    if k_max > min(n, nC):
        raise ValueError(f"k_max={k_max} exceeds images per prompt ({n}, {nC})")
    kk = None if keys is None else {"S": keys, "C": reference.get("keys")}
    if kk is not None and kk["C"] is None:
        raise ValueError("reference needs keys too")
    ee = None if emb is None else {"S": np.asarray(emb), "C": np.asarray(reference["emb"])}
    pm = mode_counts_per_prompt({"S": S, "C": C}, kk, ee, tau, ids)
    # tables: column a = a images from S and k - a from C (mosaic.coverage.coverage_table / audit.pass_tables)
    Tp = {k: np.stack([pk.portfolio_pass(n, S.sum(1), a, nC, C.sum(1), k - a) for a in range(k + 1)], 1) for k in K}
    Tc = {k: np.stack([[cv.portfolio_coverage([p["n_S"], p["n_C"]], [p["cnt_S"], p["cnt_C"]], [a, k - a])
                        for a in range(k + 1)] for p in pm]) for k in K}
    A = _audit.acc_tables(S.mean(1), C.mean(1), K) if grid_acc else None
    pas = _audit.summarize_tables(Tp, K, B, H, seed)
    cov = _audit.summarize_tables(Tc, K, B, H, seed, A=A)
    gk = [k for k in K if cov[k]["mosaic_gain_ci"][0] > 0]
    return {**base, "accuracy": dict(S=float(S.mean()), C=float(C.mean())),
            "pass": pas, "pass_loss_k": _audit.collapse_k(pas, K), "pass_gain_k": _audit.gain_k(pas, K),
            "coverage": cov, "collapse_k": _audit.collapse_k(cov, K), "mosaic_gain_k": min(gk) if gk else None,
            "n_modes_pooled": float(np.mean([p["n_modes"] for p in pm]))}


# ----------------------------------------------------------------------------------------------- end-to-end (GPU)
def evaluate(images_by_prompt: Mapping[str, Sequence[Any]], prompts="geneval150", verifier: str | Callable = "softtifa",
             modes: str = "auto", reference: Mapping[str, Sequence[Any]] | None = None, workdir: str | None = None,
             k_max: int | None = None, B: int = 1000, H: int = 10, seed: int = 0, python: str | None = None) -> dict:
    """End-to-end evaluation of a model (and optionally its base model) on a frozen prompt set.

    images_by_prompt : {prompt_id: [image path or PIL.Image, ...]} with the same number n >= k_max of images per
                       prompt (n = 16 in the paper; paired seeds with the reference recommended).
    prompts          : "geneval150" | "diversity_v3" | "diversity_v3_100" | "ocr150" | path to a .jsonl.
    verifier         : "softtifa" (frozen Qwen3-VL-8B Soft-TIFA, held-out; default), "vqascore_blip2", or a callable
                       f(image_path, prompt_row) -> bool.
    modes            : "auto" (diversity prompts -> "vlm_attr", otherwise "dino"), "dino", "vlm_attr",
                       "vlm_attr_coarse", or "none" (pass@k only).
    Returns the dict of evaluate_verdicts plus provenance (verifier, modes, prompt-set sha256, core code sha).
    """
    from . import pipeline
    return pipeline.run(images_by_prompt, prompts, verifier, modes, reference, workdir, k_max, B, H, seed, python)
