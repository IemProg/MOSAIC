"""Unbiased pass@k estimators for single policies and multi-member portfolios, plus held-out split,
cross-fitted oracle, and the f*(k) fit.

Unbiased pass@k estimators for single policies and two-policy portfolios.

A portfolio with budget (a, b) draws a samples from policy S and b from policy C.
Its pass rate on one prompt is 1 - F_S^a F_C^b. Given n_S samples from S with c_S
correct (and likewise for C), each factor F^a has the unbiased estimator
C(n - c, a) / C(n, a) (Chen et al., 2021), valid for a <= n. The two factors use
disjoint samples, so their product is unbiased too.
"""
from __future__ import annotations

import numpy as np
from scipy.special import gammaln


def _log_comb(n, r):
    n = np.asarray(n, dtype=np.float64)
    r = np.asarray(r, dtype=np.float64)
    return gammaln(n + 1) - gammaln(r + 1) - gammaln(n - r + 1)


def fail_all(n, c, a):
    """Unbiased estimate of F^a = P(all a samples fail) from c correct out of n.

    Vectorised over n, c; a is an int with 0 <= a <= min(n).
    """
    n = np.asarray(n, dtype=np.int64)
    c = np.asarray(c, dtype=np.int64)
    if a == 0:
        return np.ones(np.broadcast(n, c).shape)
    if np.any(a > n):
        raise ValueError(f"budget a={a} exceeds samples n={n.min()}")
    out = np.zeros(np.broadcast(n, c).shape)
    ok = (n - c) >= a
    if np.any(ok):
        nn = np.broadcast_to(n, out.shape)[ok]
        cc = np.broadcast_to(c, out.shape)[ok]
        out[ok] = np.exp(_log_comb(nn - cc, a) - _log_comb(nn, a))
    return out


def pass_at_k(n, c, k):
    """Per-prompt unbiased pass@k."""
    return 1.0 - fail_all(n, c, k)


def portfolio_pass(nS, cS, a, nC, cC, b):
    """Per-prompt unbiased pass rate of a portfolio with a samples from S, b from C."""
    return 1.0 - fail_all(nS, cS, a) * fail_all(nC, cC, b)


def portfolio_curve(nS, cS, nC, cC, k):
    """Population pass@k for every integer split a = 0..k (a from S).

    Returns array of shape (k + 1,), entry a = mean over prompts.
    """
    return np.array([portfolio_pass(nS, cS, a, nC, cC, k - a).mean() for a in range(k + 1)])


def best_split(nS, cS, nC, cC, k):
    """(best population pass@k, best a) over integer splits."""
    curve = portfolio_curve(nS, cS, nC, cC, k)
    a = int(np.argmax(curve))
    return float(curve[a]), a


def oracle_best_of_two(nS, cS, nC, cC, k):
    """Per-prompt oracle: each prompt gets its own best split.

    For one prompt 1 - F_S^a F_C^(k-a) is monotone in a (log-linear), so the
    per-prompt optimum is an endpoint: max(pass_S@k, pass_C@k).
    """
    return float(np.maximum(pass_at_k(nS, cS, k), pass_at_k(nC, cC, k)).mean())


def bootstrap_ci(per_prompt_fn, n_prompts, n_boot=1000, seed=0, alpha=0.05):
    """Percentile CI over prompts. per_prompt_fn(idx) -> scalar statistic on resampled idx."""
    rng = np.random.default_rng(seed)
    stats = np.array([per_prompt_fn(rng.integers(0, n_prompts, n_prompts)) for _ in range(n_boot)])
    return float(np.quantile(stats, alpha / 2)), float(np.quantile(stats, 1 - alpha / 2))


def dyadic(kmax):
    ks, k = [], 1
    while k <= kmax:
        ks.append(k)
        k *= 2
    return ks


def auc_logk(values, ks):
    """Area under pass@k vs log2 k (trapezoid), normalised by the log2 range."""
    x = np.log2(np.asarray(ks, dtype=float))
    if len(x) < 2:
        return float(values[0])
    return float(np.trapz(values, x) / (x[-1] - x[0]))


def portfolio_pass_multi(ns, cs, budgets):
    """Per-prompt unbiased pass rate with budgets[m] samples from member m (disjoint pools)."""
    f = 1.0
    for n, c, b in zip(ns, cs, budgets):
        f = f * fail_all(n, c, b)
    return 1.0 - f


def compositions(k, m):
    """All m-tuples of non-negative ints summing to k."""
    if m == 1:
        yield (k,)
        return
    for a in range(k + 1):
        for rest in compositions(k - a, m - 1):
            yield (a,) + rest


def best_split_multi(ns, cs, k):
    """(best population pass@k, best budget tuple) over all integer splits among m members."""
    best, arg = -1.0, None
    for bud in compositions(k, len(ns)):
        v = float(np.mean(portfolio_pass_multi(ns, cs, bud)))
        if v > best:
            best, arg = v, bud
    return best, arg


def heldout_split(nS, cS, nC, cC, k, n_rep=50, seed=0):
    """Choose the split a on a random half of the prompts, evaluate it on the other half.

    Returns dict(gain=mean over reps of [pass(a_hat) - max(pass_S@k, pass_C@k)] on the eval half,
    value=mean pass(a_hat), a=list of chosen a, best_endpoint=mean best endpoint on eval half).
    The best endpoint is also chosen on the selection half (so the comparison is fair).
    """
    nS, cS, nC, cC = map(np.asarray, (nS, cS, nC, cC))
    P = len(cS)
    rng = np.random.default_rng(seed)
    table = np.stack([portfolio_pass(nS, cS, a, nC, cC, k - a) for a in range(k + 1)], 1)  # (P, k+1)
    gains, vals, As, ends = [], [], [], []
    for _ in range(n_rep):
        perm = rng.permutation(P)
        sel, ev = perm[: P // 2], perm[P // 2:]
        a_hat = int(np.argmax(table[sel].mean(0)))
        end_hat = k if table[sel, k].mean() >= table[sel, 0].mean() else 0
        v = table[ev, a_hat].mean()
        e = table[ev, end_hat].mean()
        gains.append(v - e); vals.append(v); As.append(a_hat); ends.append(e)
    return dict(gain=float(np.mean(gains)), gain_sd=float(np.std(gains)), value=float(np.mean(vals)),
                best_endpoint=float(np.mean(ends)), a=As)


def crossfit_oracle(corS, corC, k, n_rep=20, seed=0):
    """Cross-fitted per-prompt oracle from per-image correctness matrices (P, n) for S and C.

    Each prompt's images are split in halves; the member with higher pass@k on half A (ties -> S) is
    evaluated with pass@k on half B, and vice versa. Requires k <= n/2. Returns the mean value.
    """
    corS = np.asarray(corS, bool); corC = np.asarray(corC, bool)
    P, n = corS.shape
    h = n // 2
    if k > h:
        raise ValueError(f"k={k} > n/2={h}")
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n_rep):
        pi = np.argsort(rng.random((P, n)), 1)
        S = np.take_along_axis(corS, pi, 1); C = np.take_along_axis(corC, pi, 1)
        v = 0.0
        for A, B in ((slice(0, h), slice(h, 2 * h)), (slice(h, 2 * h), slice(0, h))):
            sA = pass_at_k(h, S[:, A].sum(1), k); cA = pass_at_k(h, C[:, A].sum(1), k)
            sB = pass_at_k(h, S[:, B].sum(1), k); cB = pass_at_k(h, C[:, B].sum(1), k)
            v += np.where(sA >= cA, sB, cB).mean() / 2
        vals.append(v)
    return float(np.mean(vals))


def fit_finf_c(ks, fstar):
    """Least-squares fit f*(k) = f_inf + c / k over the given ks. Returns (f_inf, c)."""
    ks = np.asarray(ks, float); f = np.asarray(fstar, float)
    X = np.stack([np.ones_like(ks), 1.0 / ks], 1)
    coef, *_ = np.linalg.lstsq(X, f, rcond=None)
    return float(coef[0]), float(coef[1])


def _selftest():
    rng = np.random.default_rng(0)
    pS, pC, n = 0.3, 0.05, 32
    trials = 200000
    cS = rng.binomial(n, pS, trials)
    cC = rng.binomial(n, pC, trials)
    for a, b in [(1, 0), (4, 4), (8, 0), (2, 14), (0, 16)]:
        est = portfolio_pass(n, cS, a, n, cC, b).mean()
        true = 1 - (1 - pS) ** a * (1 - pC) ** b
        assert abs(est - true) < 3e-3, (a, b, est, true)
    print("passk self-test OK")


if __name__ == "__main__":
    _selftest()
