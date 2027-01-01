import numpy as np
import pytest

from mosaic import coverage as cv
from mosaic import passk as pk


def test_passk_matches_mc():
    pk._selftest()


def test_pass_at_k_edge_cases():
    assert pk.pass_at_k(10, 0, 3) == 0
    assert pk.pass_at_k(10, 10, 1) == 1
    assert np.isclose(pk.pass_at_k(10, 3, 1), 0.3)
    assert pk.pass_at_k(10, 8, 3) == 1   # n - c < k -> always pass
    with pytest.raises(ValueError):
        pk.fail_all(4, 1, 5)


def test_multi_portfolio_reduces_to_two():
    rng = np.random.default_rng(1)
    cS, cC = rng.integers(0, 17, 50), rng.integers(0, 17, 50)
    a = pk.portfolio_pass(16, cS, 3, 16, cC, 5)
    b = pk.portfolio_pass_multi([16, 16], [cS, cC], [3, 5])
    assert np.allclose(a, b)
    v, bud = pk.best_split_multi([16, 16], [cS, cC], 8)
    v2, a2 = pk.best_split(16, cS, 16, cC, 8)
    assert np.isclose(v, v2) and bud[0] == a2


def test_heldout_and_oracle_sane():
    rng = np.random.default_rng(2)
    P, n = 200, 32
    pS = rng.beta(2, 1, P); pC = rng.beta(1, 2, P)
    corS = rng.random((P, n)) < pS[:, None]; corC = rng.random((P, n)) < pC[:, None]
    cS, cC = corS.sum(1), corC.sum(1)
    for k in (1, 4, 16):
        h = pk.heldout_split(n, cS, n, cC, k, n_rep=20)
        best, _ = pk.best_split(n, cS, n, cC, k)
        assert h["value"] <= best + 0.02
        orc = pk.crossfit_oracle(corS, corC, k, n_rep=5)
        assert orc <= pk.oracle_best_of_two(n, cS, n, cC, k) + 0.03


def test_fit_finf_c():
    ks = np.array([2, 4, 8, 16, 32])
    f = 0.4 + 1.2 / ks
    a, c = pk.fit_finf_c(ks, f)
    assert np.isclose(a, 0.4) and np.isclose(c, 1.2)


def test_coverage_unbiased_mc():
    """Cov_hat_k is unbiased for sum_m 1 - (1 - q_m)^k; portfolio version too."""
    rng = np.random.default_rng(3)
    qS = np.array([0.5, 0.1, 0.0, 0.05])     # last entry of the simplex = "no mode"
    qC = np.array([0.1, 0.1, 0.2, 0.05])
    n, trials = 16, 40000
    for k, (a, b) in [(4, (4, 0)), (8, (3, 5)), (8, (0, 8))]:
        est = []
        for _ in range(trials // 100):
            mS = rng.multinomial(n, np.append(qS, 1 - qS.sum()), 100)[:, :4]
            mC = rng.multinomial(n, np.append(qC, 1 - qC.sum()), 100)[:, :4]
            est += [cv.portfolio_coverage([n, n], [mS[i], mC[i]], [a, b]) for i in range(100)]
        true = np.sum(1 - (1 - qS) ** a * (1 - qC) ** b)
        assert abs(np.mean(est) - true) < 0.02, (k, a, b, np.mean(est), true)
    # single member equals coverage_at_k
    cnt = np.array([3, 0, 5])
    assert np.isclose(cv.coverage_at_k(16, cnt, 4), cv.portfolio_coverage([16, 16], [cnt, np.zeros(3, int)], [4, 0]))


def test_coverage_single_mode_is_passk():
    cnt = np.array([5])
    assert np.isclose(cv.coverage_at_k(16, cnt, 4), pk.pass_at_k(16, 5, 4))


def test_pooled_modes_shared_labels():
    S = dict(correct=np.array([1, 1, 0, 1], bool), key=["a", "b", "z", "a"])
    C = dict(correct=np.array([1, 0, 1], bool), key=["c", "a", "a"])
    lab = cv.pooled_modes({"S": S, "C": C})
    assert lab["S"][2] == -1 and lab["C"][1] == -1
    assert lab["S"][0] == lab["S"][3] == lab["C"][2]
    assert len({lab["S"][0], lab["S"][1], lab["C"][0]}) == 3


def test_cluster_labels_threshold():
    e = np.array([[1, 0], [0.99, 0.05], [0, 1], [0.02, 1]], float)
    lab = cv.cluster_labels(e, 0.1)
    assert lab[0] == lab[1] and lab[2] == lab[3] and lab[0] != lab[2]
    assert len(set(cv.cluster_labels(e, 1.5))) == 1


def test_vendi_and_selection():
    from mosaic.selection import best_of_n_grid
    e = np.eye(4)
    assert np.isclose(cv.vendi(e), 4.0)
    assert np.isclose(cv.vendi(np.ones((3, 2)) / np.sqrt(2)), 1.0)
    assert cv.vendi(np.zeros((0, 2))) == 0.0
    cor = np.array([1, 1, 0, 1], bool); rew = np.array([3.0, 2.0, 5.0, 1.0]); modes = np.array([0, 0, -1, 1])
    s, c = best_of_n_grid(cor, rew, modes, 1, 4)
    assert s == 0 and c == 0               # top reward image is wrong
    s, c = best_of_n_grid(cor, rew, modes, 3, 4)
    assert s == 1 and c == 1               # picks 2, 0, 1 -> one mode
    emb = np.array([[1, 0, 0], [1, 0, 0], [0, 0, 1], [0, 1, 0]], float)
    s, c = best_of_n_grid(cor, rew, modes, 3, 4, mode="diverse", emb=emb, tau=0.5)
    assert c == 2                          # diversity picks image 3 (mode 1) instead of the near-copy 1
