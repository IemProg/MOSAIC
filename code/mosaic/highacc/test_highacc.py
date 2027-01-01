"""CPU unit tests for workstream H.  cd code; PYTHONPATH=. python -m pytest -q mosaic/highacc/test_highacc.py

GPU identities (online sampler with m = 1 == plain sampling bit-exactly, preview capture does not change the images,
preview-only == the first p steps of the pool run) are checked by mosaic.highacc.smoke on the GPU.
"""
import numpy as np
import pytest

from mosaic.highacc import select as S


# ---------------------------------------------------------------- selection
def test_online_candidates_m1_is_plain_seeds():
    assert S.online_candidates(1) == [[0, 1, 2, 3], [4, 5, 6, 7], list(range(8, 16))]
    c2 = S.online_candidates(2)
    assert c2[0] == [0, 1, 2, 3, 16, 17, 18, 19] and len(c2[2]) == 16
    assert sorted(sum(S.online_candidates(4), [])) == list(range(64))


def test_select_m1_returns_every_candidate_in_order():
    rng = np.random.default_rng(0)
    E = rng.normal(size=(16, 8))
    blocks = S.online_candidates(1)
    for meth in ("fps", "dpp", "euclid"):
        assert S.select_blocks(E, blocks, meth) == list(range(16))


def test_fps_picks_far_point_and_respects_reference():
    E = np.array([[1, 0], [0.99, 0.14], [0, 1], [-1, 0.01]], float)
    assert S.fps_pick(E, 2) == [0, 3]                     # start at index 0, then the opposite direction
    assert S.fps_pick(E, 1, ref_emb=np.array([[1.0, 0.0]]))[0] == 3
    picks = S.fps_pick(np.random.default_rng(1).normal(size=(20, 5)), 7)
    assert len(set(picks)) == 7


def test_block_prefix_property():
    rng = np.random.default_rng(2)
    E = rng.normal(size=(64, 6))
    blocks = S.online_candidates(4)
    ch = S.select_blocks(E, blocks, "fps")
    assert len(ch) == 16
    # first 4 come from block 1 candidates only, next 4 from block 2, last 8 from block 3
    assert set(ch[:4]) <= set(blocks[0]) and set(ch[4:8]) <= set(blocks[1]) and set(ch[8:]) <= set(blocks[2])
    # block 1 choice does not depend on later blocks
    ch1 = S.select_blocks(E, blocks[:1], "fps")
    assert ch1 == ch[:4]


def test_nfe_formulas():
    assert S.nfe_grid(4, 1, 6) == 320
    assert S.nfe_grid(4, 2, 6) == 2 * (6 * 2 * 4 + 34 * 4) == 320 + 2 * 6 * 1 * 4
    assert S.nfe_grid(8, 4, 4, f=2) == 2 * (4 * 4 * 8 + 36 * 2 * 8)
    from mosaic.highacc import sim
    for m, p in ((1, 4), (2, 4), (4, 8)):
        for k in (4, 8, 16):
            pt = dict(method="sel", feat=f"dino@{p}", m=m)
            assert sim.part_nfe(pt, k) == S.nfe_grid(k, m, p)
    assert sim.part_nfe(dict(method="filt", m=3), 4) == 3 * 320
    assert sim.part_nfe(dict(method="sel", feat="dinoF", m=2), 4) == 2 * 320
    assert sim.part_nfe(dict(method="selfilt", feat="owl@8", m=4, f=2), 4) == 2 * (8 * 4 * 4 + 32 * 2 * 4)


def test_layout_feature_shapes():
    meta = {"include": [{"class": "cup", "count": 1}, {"class": "couch", "count": 1, "color": "red"}], "tag": "color_attr"}
    v = S.layout_feature(meta, {"cup": [0, 0, 256, 256, 0.9]}, {"cup": "blue"})
    assert v.shape == (4 + 10 + 4,)
    assert v[3] == 1.0 and v[4 + 10 + 3] == 0.0 and v[4 + S.GENEVAL_COLORS.index("blue")] == pytest.approx(0.7)


# ---------------------------------------------------------------- simulation: m = 1 selection == plain sampling
class _X:
    pass


def _fake_member(n=32, seed=0):
    rng = np.random.default_rng(seed)
    x = _X()
    x.js = np.arange(n)
    x.prev = {4: {"dino": rng.normal(size=(n, 8)), "owl": rng.normal(size=(n, 5)), "owlq": rng.random(n)}}
    x.dinoF = rng.normal(size=(n, 8))
    x.owlF = rng.normal(size=(n, 5))
    x.owl_soft = rng.random(n)
    return x


def test_sim_sel_m1_equals_plain():
    from mosaic.highacc import sim
    x = _fake_member()
    for b in (4, 8):
        a = sim.run_part(x, dict(method="plain"), b, {}, set(), np.random.default_rng(5))
        s = sim.run_part(x, dict(method="sel", feat="dino@4", m=1), b, {}, set(), np.random.default_rng(5))
        f = sim.run_part(x, dict(method="filt", m=1, beta=1.0), b, {}, set(), np.random.default_rng(5))
        assert sorted(a) == sorted(s) == sorted(f)


def test_sim_disjoint_seeds_and_filter_picks_best():
    from mosaic.highacc import sim
    x = _fake_member()
    used = set(range(0, 30))
    assert sim.run_part(x, dict(method="plain"), 4, {}, used, np.random.default_rng(0)) is None
    out = sim.run_part(x, dict(method="plain"), 2, {}, used, np.random.default_rng(0))
    assert set(out) == {30, 31}
    rng = np.random.default_rng(3)
    cand = np.random.default_rng(3).permutation(32)[:4]
    pick = sim.run_part(x, dict(method="filt", m=4, beta=0.0), 1, {}, set(), rng)
    assert pick == [int(cand[np.argmax(x.owl_soft[cand])])]


# ---------------------------------------------------------------- independent verifier rules
def test_judge_rules():
    from mosaic.highacc.verifier_owl import judge
    col = lambda c, asked: ("red", 0.9)
    m_cnt = {"tag": "counting", "include": [{"class": "cup", "count": 3}]}
    three = {"cup": [[0, 0, 10, 10, .9]] * 3}
    assert judge(m_cnt, three, col)[0] and not judge(m_cnt, {"cup": [[0, 0, 10, 10, .9]] * 4}, col)[0]
    m_pos = {"tag": "position", "include": [{"class": "cup", "count": 1}, {"class": "couch", "count": 1, "position": ["below", 0]}]}
    d = {"cup": [[100, 0, 200, 100, .9]], "couch": [[100, 300, 200, 400, .8]]}
    assert judge(m_pos, d, col)[0]
    d2 = {"cup": [[100, 300, 200, 400, .9]], "couch": [[100, 0, 200, 100, .8]]}
    assert not judge(m_pos, d2, col)[0]
    m_col = {"tag": "colors", "include": [{"class": "cup", "count": 1, "color": "red"}]}
    assert judge(m_col, {"cup": [[0, 0, 9, 9, .5]]}, col)[0]
    assert not judge(m_col, {"cup": [[0, 0, 9, 9, .5]]}, lambda c, a: ("blue", 0.1))[0]
    assert not judge(m_col, {}, col)[0]


# ---------------------------------------------------------------- prompt variants
def test_validate_suffix():
    from mosaic.highacc.variants import validate_suffix
    two = {"tag": "two_object", "include": [{"class": "bench", "count": 1}, {"class": "sports ball", "count": 1}]}
    cnt = {"tag": "counting", "include": [{"class": "handbag", "count": 4}]}
    col = {"tag": "colors", "include": [{"class": "cup", "count": 1, "color": "purple"}]}
    assert validate_suffix(two, "against a plain studio backdrop, film photograph") is None
    assert validate_suffix(two, "the bench is bright yellow, soft morning light") is None
    assert validate_suffix(two, "with a dog") is not None
    assert validate_suffix(two, "two benches at dusk") is not None
    assert validate_suffix(cnt, "in a store") is not None
    assert validate_suffix(cnt, "outdoors at dusk, close-up shot") is None
    assert validate_suffix(col, "under a blue sky") is not None
    assert validate_suffix(col, "high-key lighting, macro shot") is None
    assert validate_suffix(col, "no background") is not None
    assert validate_suffix(two, "on the left side") is not None
    assert validate_suffix(cnt, "in a bustling cityscape, close-up shot") is not None


# ---------------------------------------------------------------- early window controller
def test_early_window_and_translate():
    from mosaic.highacc.early import translate
    assert translate("ew0.2-geneval_nokl|eta=1.5") == ("geneval_nokl|eta=1.5", 0.2, None)
    assert translate("pv1-geneval_nokl") == ("geneval_nokl", 1.0, "1")
    assert translate("geneval_nokl|cads=0.1,cads_t1=0.8,cads_t2=1.0") == ("geneval_nokl|cads=0.1,cads_t1=0.8,cads_t2=1.0", 1.0, None)
    from mosaic.members import MemberSpec
    assert MemberSpec.parse("ew0.2-geneval_nokl|eta=1.5").tag == "ew0.2-geneval_nokl__eta1.5"


def test_early_controller_sde_only_in_window():
    torch = pytest.importorskip("torch")
    pytest.importorskip("peft")
    from diffusers import FlowMatchEulerDiscreteScheduler
    from mosaic.highacc.early import EarlyController
    from mosaic.members import MemberSpec
    sch = FlowMatchEulerDiscreteScheduler(shift=3.0)
    sch.set_timesteps(10)
    den = torch.nn.Linear(2, 2)
    ctrl = EarlyController(den, sch, cfg_batched=True, flow=True)
    ctrl.window = 0.3
    ctrl.begin(MemberSpec.parse("x|eta=1.0"), 10, [1, 2])
    x = torch.randn(2, 4, 8, 8)
    v = torch.randn(2, 4, 8, 8)
    outs = []
    for i, t in enumerate(sch.timesteps):
        sch_ref = FlowMatchEulerDiscreteScheduler(shift=3.0)
        sch_ref.set_timesteps(10)
        sch_ref._step_index = i
        det = sch_ref.step(v, t, x, return_dict=False)[0]
        got = sch.step(v, t, x, return_dict=False)[0]
        outs.append(bool(torch.allclose(det, got)))
    ctrl.end()
    assert outs == [False, False, False] + [True] * 7     # stochastic for steps 0-2 (< 0.3 * 10), Euler after


def test_capture_x0_and_stop():
    torch = pytest.importorskip("torch")
    from diffusers import FlowMatchEulerDiscreteScheduler
    from mosaic.highacc.preview import Capture, StopSampling
    sch = FlowMatchEulerDiscreteScheduler(shift=3.0)
    sch.set_timesteps(8)
    cap = Capture(sch, [2, 4], stop_after=4)
    cap.install()
    x = torch.randn(3, 4, 8, 8)
    stopped = False
    try:
        for i, t in enumerate(sch.timesteps):
            v = torch.randn_like(x)
            x_prev = x
            x = sch.step(v, t, x, return_dict=False)[0]
            if i == 1:
                assert torch.allclose(cap.x0[2], x_prev - float(sch.sigmas[1]) * v)
    except StopSampling:
        stopped = True
    cap.remove()
    assert stopped and set(cap.x0) == {2, 4} and cap.rows == 4 * 2 * 3
