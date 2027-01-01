"""CPU unit tests for workstream C (tiny SD3 transformer).  Run:
cd code; PYTHONPATH=. PYTHONNOUSERSITE=1 python -m pytest -q mosaic/compose/test_compose.py
"""
import copy
import os
import sys

import pytest
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "tests"))

from mosaic.compose import guidance as G  # noqa: E402
from mosaic.compose.joint import JointHook  # noqa: E402
from mosaic.compose.methods import Method, roles_from_schedule  # noqa: E402
from mosaic.members import Controller, MemberSpec  # noqa: E402
from mosaic.seeding import initial_noise  # noqa: E402

pytest.importorskip("diffusers")
pytest.importorskip("peft")
from test_members import add_random_lora, tiny_transformer  # noqa: E402

CFG = 4.5


def make(steps=6):
    from diffusers import FlowMatchEulerDiscreteScheduler
    tr = tiny_transformer()
    add_random_lora(tr, "a", 1)
    sch = FlowMatchEulerDiscreteScheduler(shift=3.0)
    sch.set_timesteps(steps)
    return tr, sch, Controller(tr, sch, cfg_batched=True, flow=True)


def text(B):
    g = torch.Generator().manual_seed(1)
    ec, eu = torch.randn(1, 5, 16, generator=g), torch.randn(1, 5, 16, generator=g)
    pc, pu = torch.randn(1, 8, generator=g), torch.randn(1, 8, generator=g)
    e = torch.cat([eu.expand(B, 5, 16), ec.expand(B, 5, 16)]).clone()     # [uncond x B, cond x B]
    p = torch.cat([pu.expand(B, 8), pc.expand(B, 8)]).clone()
    return e, p


def loop(tr, sch, seeds, steps=6):
    """Minimal SD3-style sampling loop (CFG batched) over whatever forward is installed."""
    sch.set_timesteps(steps)
    x = initial_noise(list(seeds), (4, 8, 8))
    e, p = text(len(seeds))
    for t in sch.timesteps:
        v = tr(hidden_states=torch.cat([x, x]), timestep=t.expand(2 * len(seeds)), encoder_hidden_states=e,
               pooled_projections=p, return_dict=False)[0]
        vu, vc = v.chunk(2)
        x = sch.step(vu + CFG * (vc - vu), t, x, return_dict=False)[0]
    return x


@torch.no_grad()
def run_member(tr, sch, ctrl, spec, seeds, steps=6):
    ctrl.begin(MemberSpec.parse(spec), steps, list(seeds))
    x = loop(tr, sch, seeds, steps)
    ctrl.end()
    return x


@torch.no_grad()
def run_joint(tr, sch, ctrl, method, seeds, steps=6, log=None):
    m = Method.parse(method)
    ctrl.end()
    hook = JointHook(tr, ctrl, sch, m, m.item_specs(len(seeds)), list(seeds), steps, CFG, cfg_batched=True, log=log)
    with hook:
        x = loop(tr, sch, seeds, steps)
    return x, hook


# ------------------------------------------------------------------ specs
def test_method_parse_and_roles():
    m = Method.parse("cmg-geneval_nokl__lam0.2_wa1_wm0.5_sp8_u0.4-1_sch2.3.4")
    assert (m.kind, m.sharp, m.opts["lam"], m.opts["wm"], m.opts["u"], m.opts["sch"]) == ("cmg", "geneval_nokl", 0.2, 0.5, (0.4, 1.0), (2, 3, 4))
    r = m.roles(16)
    assert [r[:k].count("L") for k in (4, 8, 16)] == [2, 3, 4]
    assert roles_from_schedule((4, 8, 16)) == ["L"] * 16
    assert [roles_from_schedule((4, 6, 9))[:k].count("L") for k in (4, 8, 16)] == [4, 6, 9]
    with pytest.raises(ValueError):
        roles_from_schedule((5, 6, 9))
    with pytest.raises(ValueError):
        Method.parse("cmg-geneval_nokl|lam=0.1")
    a = Method.parse("apg-geneval_kl__w7_beta-0.5_r0")
    assert a.opts["w"] == 7 and a.opts["beta"] == -0.5
    o = Method.parse("oscar-geneval_kl__g0.12_gate0.05-0.4")
    assert o.opts["gate"] == (0.05, 0.4) and o.opts["sp"] == "clip"
    t = Method.parse("tiles-geneval_kl__t0.2.0.4.0.6")
    assert t.item_specs(4) == ["tsw:geneval_kl|tau=0.2", "tsw:geneval_kl|tau=0.4", "tsw:geneval_kl|tau=0.6", "tsw:geneval_kl|tau=0.2"]
    from mosaic.tags import member_tag
    assert member_tag(m.raw) == m.raw          # scorers / embedder find the pool under the spec itself


# ------------------------------------------------------------------ field
def test_cmg_field_repel_attract_and_causality():
    torch.manual_seed(0)
    f = torch.randn(8, 5)
    anchor = torch.tensor([True, True, False, False, True, False, False, False])
    vis = G.block_visibility(8, 4)
    F, m, _ = G.cmg_field(f, anchor, vis, 1.0, 1.0)
    assert torch.all(F[anchor] == 0) and torch.all(m[anchor] == 0)
    # moving a particle along its repulsion field increases its kernel-weighted distance to the others
    i = 2
    d_before = (f[i] - f[[0, 1, 3]]).norm(dim=1).min()
    d_after = (f[i] + 0.05 * F[i] / F[i].norm() - f[[0, 1, 3]]).norm(dim=1).min()
    assert d_after > d_before
    # block causality: changing block-2 items does not change block-1 fields
    f2 = f.clone()
    f2[4:] += 3.0
    F2, m2, _ = G.cmg_field(f2, anchor, vis, 1.0, 1.0)
    assert torch.allclose(F2[:4], F[:4]) and torch.allclose(m2[:4], m[:4])
    Fa, _, _ = G.cmg_field(f2, anchor, vis, 1.0, 1.0, attract=True)
    assert torch.allclose(Fa[:4], G.cmg_field(f, anchor, vis, 1.0, 1.0, attract=True)[0][:4])
    # attract with no mutual term moves the lone particle toward the anchors
    f3 = torch.tensor([[0.0, 0.0], [4.0, 0.0], [1.0, 1.0]])
    a3 = torch.tensor([True, True, False])
    Fa3, _, _ = G.cmg_field(f3, a3, torch.ones(3, 3, dtype=torch.bool), 1.0, 0.0, attract=True)
    Fr3, _, _ = G.cmg_field(f3, a3, torch.ones(3, 3, dtype=torch.bool), 1.0, 0.0)
    assert torch.dot(Fa3[2], Fr3[2]) < 0


def test_scale_shift_and_window():
    g = torch.randn(3, 4, 2, 2)
    x0 = torch.randn(3, 4, 2, 2)
    m = torch.tensor([1.0, 0.5, 0.0])
    d = G.scale_shift(g, x0, m, 0.1)
    r = d.flatten(1).norm(dim=1) / x0.flatten(1).norm(dim=1)
    assert torch.allclose(r, torch.tensor([0.1, 0.05, 0.0]), atol=1e-5)
    v = torch.randn(3, 4, 2, 2)
    dp = G.scale_shift(g, x0, m, 0.1, v=v, perp=1.0)
    assert torch.allclose((dp.flatten(1) * v.flatten(1)).sum(1), torch.zeros(3), atol=1e-5)
    assert G.window_weight(0.7, 0.5, 1.0) == 1 and G.window_weight(0.3, 0.5, 1.0) == 0
    assert abs(G.window_weight(0.75, 0.5, 1.0, "cos2") - 1) < 1e-9


def test_apg_reduces_to_cfg():
    Dc, Du = torch.randn(2, 4, 3, 3), torch.randn(2, 4, 3, 3)
    st = G.APGState(eta=1.0, r=0.0, beta=0.0)
    assert torch.allclose(st.guided_x0(Dc, Du, 4.5), Dc + 3.5 * (Dc - Du), atol=1e-5)   # eta=1, no momentum = CFG
    st0 = G.APGState(eta=0.0, r=0.0, beta=0.0)
    out = st0.guided_x0(Dc, Du, 4.5) - Dc
    assert torch.allclose((out.flatten(1) * Dc.flatten(1)).sum(1), torch.zeros(2), atol=1e-3)  # update orthogonal to D


def test_oscar_grad_increases_volume():
    torch.manual_seed(0)
    Z = torch.nn.functional.normalize(torch.randn(6, 10), dim=1)
    Z[1] = Z[0] + 0.01 * torch.randn(10)
    g, w = G.oscar_energy_grad_Z(Z)
    assert w[0] > w[2] or w[1] > w[2]          # redundant pair gets more weight ("push weak")
    E = lambda Z: -0.5 * torch.logdet(torch.eye(6) + Z @ Z.T)
    assert E(Z - 0.01 * g) < E(Z)
    v = torch.randn(6, 10)
    c = G.oscar_control(g, v, p_perp=1.0, cap_ratio=0.3, gamma=100.0)
    assert torch.all(c.norm(dim=1) <= 0.3 * v.norm(dim=1) + 1e-5)
    c2 = G.oscar_control(g * 1e-9, v, p_perp=1.0, cap_ratio=0.3, gamma=0.12)     # scale-free in g
    assert torch.allclose(c2.norm(dim=1), 0.12 * v.norm(dim=1), rtol=1e-3)
    assert torch.allclose((c * v).sum(1), torch.zeros(6), atol=1e-4)


# ------------------------------------------------------------------ joint sampler on a tiny transformer
def test_joint_lam0_equals_separate_members():
    tr, sch, ctrl = make()
    seeds = list(range(100, 108))
    xb = run_member(tr, sch, ctrl, "base", seeds)
    xa = run_member(tr, sch, ctrl, "a", seeds)
    xj, hook = run_joint(tr, sch, ctrl, "cmg-a__lam0_sch2.3.4", seeds)
    roles = hook.roles
    for j, r in enumerate(roles):
        assert torch.allclose(xj[j], (xb if r == "B" else xa)[j], atol=1e-4), (j, r)
    assert hook.nfe == 2 * 8 * 6            # every item once per CFG branch per step
    assert tr.forward == ctrl.forward       # hook restored


def test_joint_cmg_moves_only_particles_and_is_prefix_exact():
    tr, sch, ctrl = make()
    seeds = list(range(200, 208))
    spec = "cmg-a__lam0.3_wa1_wm1_sp0_u0-1_sch2.3.4"
    x0, _ = run_joint(tr, sch, ctrl, "cmg-a__lam0_sch2.3.4", seeds)
    log = []
    x1, hook = run_joint(tr, sch, ctrl, spec, seeds, log=log)
    anchor = hook.is_anchor
    assert torch.allclose(x1[anchor], x0[anchor], atol=1e-4)                  # base anchors untouched
    assert (x1[~anchor] - x0[~anchor]).flatten(1).norm(dim=1).min() > 1e-3     # every particle guided
    assert log and all(0 < e["rel_shift"] <= 0.3 + 1e-6 for e in log)
    # prefix exactness: the first block generated alone equals the first block of the 8-item run
    x4, _ = run_joint(tr, sch, ctrl, spec, seeds[:4])
    assert torch.allclose(x4, x1[:4], atol=1e-4)
    # pooled-latent space and attract variant run and differ from repel
    xp, _ = run_joint(tr, sch, ctrl, "cmg-a__lam0.3_sp2_u0-1_sch2.3.4", seeds)
    xt, _ = run_joint(tr, sch, ctrl, "cmg-a__lam0.3_att1_sp0_u0-1_sch2.3.4", seeds)
    assert not torch.allclose(xp, x1, atol=1e-4) and not torch.allclose(xt, x1, atol=1e-4)
    # window outside the trajectory = no guidance
    xw, _ = run_joint(tr, sch, ctrl, "cmg-a__lam0.3_sp0_u2-3_sch2.3.4", seeds)
    assert torch.allclose(xw, x0, atol=1e-5)


def test_joint_apg_matches_cfg_limit_and_tiles():
    tr, sch, ctrl = make()
    seeds = [7, 8]
    xa = run_member(tr, sch, ctrl, "a", seeds)
    xg, _ = run_joint(tr, sch, ctrl, "apg-a__w4.5_eta1_r0_beta0", seeds)
    assert torch.allclose(xg, xa, atol=1e-4)        # eta=1, no rescale, no momentum = plain CFG
    xg2, _ = run_joint(tr, sch, ctrl, "apg-a__w4.5", seeds)
    assert not torch.allclose(xg2, xa, atol=1e-4)
    # per-tile time switch in one batch equals the members run separately
    xt, _ = run_joint(tr, sch, ctrl, "tiles-a__t0.5.0.0", [1, 2, 3, 4])
    for j, tau in zip(range(4), (0.5, 0.0, 0.5, 0.0)):
        ref = run_member(tr, sch, ctrl, f"tsw:a|tau={tau}", [1, 2, 3, 4])
        assert torch.allclose(xt[j], ref[j], atol=1e-4)


def test_joint_lam0_pure_lora_is_bit_exact_and_nfe():
    """Zero strength, no anchors: the joint sampler reproduces the plain LoRA member bit for bit (same seeds)."""
    tr, sch, ctrl = make()
    seeds = list(range(300, 304))
    xa = run_member(tr, sch, ctrl, "a", seeds)
    for spec in ("cmg-a__lam0_sch4.8.16", "cmg-a__lam0.5_sp0_u2-3_sch4.8.16"):
        xj, hook = run_joint(tr, sch, ctrl, spec, seeds)
        assert torch.equal(xj, xa), spec
        assert hook.nfe == 2 * len(seeds) * 6 and hook.extra["guided_steps"] == 0
    xb = run_member(tr, sch, ctrl, "base", seeds)
    xj, _ = run_joint(tr, sch, ctrl, "cmg-a__lam0_sch0.0.0", seeds)
    assert torch.equal(xj, xb)
    # vmix-like plans inside the joint hook also count one NFE per term (tsw: exactly one per step)
    _, hook = run_joint(tr, sch, ctrl, "tiles-a__t0.5", seeds)
    assert hook.nfe == 2 * len(seeds) * 6


def test_anchor_scale_option():
    tr, sch, ctrl = make()
    seeds = list(range(400, 404))
    m = Method.parse("cmg-a__lam0_anc0.5_sch2.2.3")
    assert m.item_specs(4) == ["a|a=0.5", "a|a=0.5", "a", "a"]
    xh = run_member(tr, sch, ctrl, "a|a=0.5", seeds)
    xa = run_member(tr, sch, ctrl, "a", seeds)
    xj, hook = run_joint(tr, sch, ctrl, "cmg-a__lam0_anc0.5_sch2.2.3", seeds)
    assert torch.allclose(xj[:2], xh[:2], atol=1e-4) and torch.allclose(xj[2:], xa[2:], atol=1e-4)
    x1, hook = run_joint(tr, sch, ctrl, "cmg-a__lam0.3_sp0_u0-1_anc0.5_sch2.2.3", seeds)
    assert torch.allclose(x1[:2], xh[:2], atol=1e-4) and not torch.allclose(x1[2:], xa[2:], atol=1e-3)
