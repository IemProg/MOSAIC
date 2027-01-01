import numpy as np

from mosaic import passk as pk
from mosaic import schedule as sch
from mosaic.analyze import best_of_n


def _pool(rng, n, p, ncl):
    cor = rng.random(n) < p
    cid = rng.integers(0, ncl, n)
    return dict(cid=cid, cor=cor, mode=np.where(cor, cid, -1))


def test_alt_equals_even_split():
    """'alt' with blocks of 2 at k=4 is the fixed split a=2: matches the unbiased estimator."""
    rng = np.random.default_rng(0)
    n = 16
    vals, est = [], []
    for i in range(30):
        S, C = _pool(rng, n, 0.3, 5), _pool(rng, n, 0.2, 8)
        r = sch.replay_prompt(S, C, [4], "alt", bsz=2, R=4000, seed=i)
        vals.append(r["succ"][0]); est.append(pk.portfolio_pass(n, S["cor"].sum(), 2, n, C["cor"].sum(), 2))
        assert np.isclose(r["fracS"][0], 0.5)
    assert abs(np.mean(vals) - np.mean(est)) < 0.01


def test_rules_run_and_respect_budget():
    rng = np.random.default_rng(1)
    prompts = [(_pool(rng, 16, 0.5, 3), _pool(rng, 16, 0.3, 10)) for _ in range(5)]
    out = sch.replay(prompts, [4, 8, 16], bsz=4, R=50)
    for rn, d in out.items():
        assert d["succ"].shape == (3,) and np.all(np.diff(d["succ"]) >= -1e-12)
        assert np.all((d["fracS"] >= 0) & (d["fracS"] <= 1))
    # novelty rules should move draws toward the more diverse member (C has 10 clusters vs 3)
    assert out["gt_w1.0"]["fracS"][-1] < 0.5


def test_best_of_n_exact():
    cor = np.array([1, 0, 0, 1, 0])
    rew = np.array([0.1, 0.9, 0.2, 0.5, 0.3])
    assert np.isclose(best_of_n(cor, rew, 1), cor.mean())
    assert np.isclose(best_of_n(cor, rew, 5), 0.0)       # top reward image (0.9) is wrong
    rng = np.random.default_rng(0)
    mc = np.mean([cor[max(s, key=lambda i: rew[i])] for s in (rng.choice(5, 3, replace=False) for _ in range(20000))])
    assert abs(best_of_n(cor, rew, 3) - mc) < 0.01
