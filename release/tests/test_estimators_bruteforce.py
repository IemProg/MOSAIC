"""Unbiased estimators vs brute force: the estimators equal the average over ALL k-subsets (U-statistics), and are
unbiased for the population quantities (Monte Carlo)."""
import itertools

import numpy as np
import pytest

from modecov import evaluate_verdicts
from modecov._core import coverage as cv
from modecov._core import passk as pk


def brute_pass(correct, k):
    subs = list(itertools.combinations(range(len(correct)), k))
    return np.mean([any(correct[i] for i in s) for s in subs])


def brute_cov(labels, k):
    """labels: per image mode id, -1 = incorrect. Mean number of distinct modes in a k-subset."""
    subs = list(itertools.combinations(range(len(labels)), k))
    return np.mean([len({labels[i] for i in s if labels[i] >= 0}) for s in subs])


def brute_portfolio(labS, labC, a, b):
    vals = []
    for s in itertools.combinations(range(len(labS)), a):
        for t in itertools.combinations(range(len(labC)), b):
            vals.append(len({labS[i] for i in s if labS[i] >= 0} | {labC[i] for i in t if labC[i] >= 0}))
    return np.mean(vals)


@pytest.mark.parametrize("seed", range(6))
def test_pass_and_coverage_equal_subset_average(seed):
    rng = np.random.default_rng(seed)
    n = 9
    lab = rng.integers(-1, 4, n)                   # 4 modes, some incorrect images
    cnt = np.bincount(lab[lab >= 0], minlength=4)
    for k in range(1, n + 1):
        assert np.isclose(pk.pass_at_k(n, int((lab >= 0).sum()), k), brute_pass(lab >= 0, k), atol=1e-12)
        assert np.isclose(cv.coverage_at_k(n, cnt, k), brute_cov(lab, k), atol=1e-12)


@pytest.mark.parametrize("seed", range(4))
def test_portfolio_equals_subset_average(seed):
    rng = np.random.default_rng(100 + seed)
    nS, nC = 7, 6
    labS, labC = rng.integers(-1, 5, nS), rng.integers(-1, 5, nC)
    cS, cC = np.bincount(labS[labS >= 0], minlength=5), np.bincount(labC[labC >= 0], minlength=5)
    for a in range(0, 5):
        for b in range(0, 5):
            if a + b == 0:
                continue
            assert np.isclose(cv.portfolio_coverage([nS, nC], [cS, cC], [a, b]), brute_portfolio(labS, labC, a, b), atol=1e-12)
            pS, pC = int((labS >= 0).sum()), int((labC >= 0).sum())
            want = brute_portfolio(np.where(labS >= 0, 0, -1), np.where(labC >= 0, 0, -1), a, b)
            assert np.isclose(pk.portfolio_pass(nS, pS, a, nC, pC, b), want, atol=1e-12)


def test_coverage_unbiased_monte_carlo():
    rng = np.random.default_rng(7)
    q = np.array([0.4, 0.2, 0.1, 0.05])           # mode hit probabilities; 0.25 incorrect
    n, k, T = 16, 8, 40000
    truth = float(np.sum(1 - (1 - q) ** k))
    p = np.append(q, 1 - q.sum())
    est = []
    for _ in range(T):
        cnt = rng.multinomial(n, p)[:4]
        est.append(cv.coverage_at_k(n, cnt, k))
    se = np.std(est) / np.sqrt(T)
    assert abs(np.mean(est) - truth) < 4 * se, (np.mean(est), truth, se)


def test_evaluate_verdicts_matches_bruteforce():
    rng = np.random.default_rng(3)
    P, n = 12, 8
    correct = rng.random((P, n)) < 0.7
    keys = rng.integers(0, 3, (P, n)).astype(str).tolist()
    res = evaluate_verdicts(correct, keys, B=50, seed=0)
    for k in (1, 3, 8):
        bp = np.mean([brute_pass(correct[i], k) for i in range(P)])
        lab = [[(int(keys[i][j]) if correct[i, j] else -1) for j in range(n)] for i in range(P)]
        bc = np.mean([brute_cov(lab[i], k) for i in range(P)])
        assert np.isclose(res["pass_at_k"][k]["value"], bp, atol=1e-12)
        assert np.isclose(res["coverage_at_k"][k]["value"], bc, atol=1e-12)
        lo, hi = res["coverage_at_k"][k]["ci"]
        assert lo <= res["coverage_at_k"][k]["value"] + 1e-9 and hi >= res["coverage_at_k"][k]["value"] - 1e-9


def test_evaluate_verdicts_pair_endpoints_and_collapse():
    """With a reference: S/C endpoints equal the single-model estimates; a collapsed model is flagged."""
    rng = np.random.default_rng(5)
    P, n = 60, 16
    cS = np.ones((P, n), bool); cC = rng.random((P, n)) < 0.8
    kS = [["m0"] * n for _ in range(P)]                         # tuned: always the same correct mode
    kC = rng.integers(0, 4, (P, n)).astype(str).tolist()        # base: 4 modes
    kC = [["m" + x for x in row] for row in kC]
    res = evaluate_verdicts(cS, kS, reference=dict(correct=cC, keys=kC), B=200, H=3, seed=0)
    one = evaluate_verdicts(cC, kC, B=10, seed=0)
    for k in (1, 4, 16):
        assert np.isclose(res["pass"][k]["C"], one["pass_at_k"][k]["value"], atol=1e-12)
        assert np.isclose(res["coverage"][k]["C"], one["coverage_at_k"][k]["value"], atol=1e-12)
        assert np.isclose(res["coverage"][k]["S"], 1.0)
    assert res["collapse_k"] is not None and res["collapse_k"] <= 3
    assert res["pass_loss_k"] is None


def test_pass_at_k_is_coverage_with_one_mode():
    rng = np.random.default_rng(11)
    correct = rng.random((20, 10)) < 0.4
    r = evaluate_verdicts(correct, None, B=10)
    for k in range(1, 11):
        assert np.isclose(r["pass_at_k"][k]["value"], r["coverage_at_k"][k]["value"], atol=1e-12)
