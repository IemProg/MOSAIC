"""Member switching on a tiny SD3 transformer (CPU): base/LoRA/scale/vmix/tsw, loader, SDE, CADS."""
import copy

import pytest
import torch

from mosaic.members import Controller, LoraSwitch, MemberSpec, cads_gamma, load_peft_lora
from mosaic.seeding import image_seed, initial_noise, prompt_hash

diffusers = pytest.importorskip("diffusers")
peft = pytest.importorskip("peft")


def tiny_transformer():
    from diffusers import SD3Transformer2DModel
    torch.manual_seed(0)
    return SD3Transformer2DModel(sample_size=8, patch_size=2, in_channels=4, num_layers=2, attention_head_dim=8,
                                 num_attention_heads=2, joint_attention_dim=16, caption_projection_dim=16,
                                 pooled_projection_dim=8, out_channels=4).eval()


def add_random_lora(model, name, seed):
    from peft import LoraConfig
    model.add_adapter(LoraConfig(r=4, lora_alpha=8, target_modules=["to_q", "to_k", "to_v", "to_out.0"],
                                 init_lora_weights=True), adapter_name=name)
    g = torch.Generator().manual_seed(seed)
    for n, p in model.named_parameters():
        if f"lora_B.{name}" in n:
            p.data = torch.randn(p.shape, generator=g) * 0.5


def inputs(B=2, cfg_batched=True):
    g = torch.Generator().manual_seed(1)
    BB = 2 * B if cfg_batched else B
    return dict(hidden_states=torch.randn(BB, 4, 8, 8, generator=g),
                encoder_hidden_states=torch.randn(BB, 5, 16, generator=g),
                pooled_projections=torch.randn(BB, 8, generator=g))


def make():
    from diffusers import FlowMatchEulerDiscreteScheduler
    tr = tiny_transformer()
    add_random_lora(tr, "a", 1)
    add_random_lora(tr, "b", 2)
    sch = FlowMatchEulerDiscreteScheduler(shift=3.0)
    sch.set_timesteps(4)
    return tr, sch


@torch.no_grad()
def test_switching_endpoints_and_corridors():
    tr, sch = make()
    ref = copy.deepcopy(tr)
    sw_ref = LoraSwitch(ref)
    ctrl = Controller(tr, sch, cfg_batched=True, flow=True)
    kw = inputs()
    t = sch.timesteps[0].expand(4)

    def direct(name, alpha=1.0):
        sw_ref.use(name, alpha)
        return ref(timestep=t, return_dict=False, **kw)[0]

    def member(spec):
        ctrl.begin(MemberSpec.parse(spec), 4, [1, 2])
        o = tr(timestep=t, return_dict=False, **kw)[0]
        ctrl.end()
        return o

    base, la, lb = direct(None), direct("a"), direct("b")
    assert not torch.allclose(base, la, atol=1e-4) and not torch.allclose(la, lb, atol=1e-4)
    assert torch.allclose(member("base"), base, atol=1e-5)
    assert torch.allclose(member("a"), la, atol=1e-5)
    assert torch.allclose(member("b"), lb, atol=1e-5)
    assert torch.allclose(member("a|a=0"), base, atol=1e-5)
    assert torch.allclose(member("a|a=0.5"), direct("a", 0.5), atol=1e-5)
    assert torch.allclose(member("vmix:a|a=1"), la, atol=1e-5)
    assert torch.allclose(member("vmix:a|a=0"), base, atol=1e-5)
    assert torch.allclose(member("vmix:a|a=0.25"), 0.25 * la + 0.75 * base, atol=1e-5)
    assert torch.allclose(member("vmix:a|a=1.4"), base + 1.4 * (la - base), atol=1e-4)
    assert torch.allclose(member("a|a=1.25"), direct("a", 1.25), atol=1e-5)
    # switching back and forth leaves no state behind
    assert torch.allclose(member("base"), base, atol=1e-5)
    assert torch.allclose(member("a"), la, atol=1e-5)
    # return_dict=True path
    ctrl.begin(MemberSpec.parse("a"), 4, [1, 2])
    o = tr(timestep=t, **kw).sample
    ctrl.end()
    assert torch.allclose(o, la, atol=1e-5)


@torch.no_grad()
def test_time_switch_schedule_and_loop():
    tr, sch = make()
    ctrl = Controller(tr, sch, cfg_batched=True, flow=True)
    kw = inputs()

    def run(spec, seeds=(1, 2), steps=4):
        sch.set_timesteps(steps)
        ctrl.begin(MemberSpec.parse(spec), steps, list(seeds))
        x = initial_noise(list(seeds), (4, 8, 8))
        for t in sch.timesteps:
            xx = torch.cat([x, x])
            v = tr(hidden_states=xx, timestep=t.expand(4), encoder_hidden_states=kw["encoder_hidden_states"],
                   pooled_projections=kw["pooled_projections"], return_dict=False)[0]
            vu, vc = v.chunk(2)
            x = sch.step(vu + 4.5 * (vc - vu), t, x, return_dict=False)[0]
        trace = ctrl.trace
        ctrl.end()
        return x, trace

    _, tr_ = run("tsw:a|s=2")
    assert [p[0][1] for _, p in tr_] == [None, None, "a", "a"]
    assert [s for s, _ in tr_] == [0, 1, 2, 3]
    _, tr_ = run("tsw:a|s=1,rev=1")
    assert [p[0][1] for _, p in tr_] == ["a", None, None, None]
    _, tr_ = run("tsw:a|tau=0.75")
    assert [p[0][1] for _, p in tr_] == [None, None, None, "a"]
    _, tr_ = run("tsw:a|tau=0.25,rev=1")
    assert [p[0][1] for _, p in tr_] == ["a", None, None, None]
    xb, _ = run("base"); xa, _ = run("a")
    x0, _ = run("tsw:a|s=0"); x4, _ = run("tsw:a|s=4")
    assert torch.allclose(x0, xa, atol=1e-5) and torch.allclose(x4, xb, atol=1e-5)
    # SDE: deterministic given seeds, differs from ODE, tiny eta ~ ODE
    s1, _ = run("a|eta=0.7"); s2, _ = run("a|eta=0.7")
    assert torch.allclose(s1, s2) and not torch.allclose(s1, xa, atol=1e-3)
    s3, _ = run("a|eta=0.0001")
    assert torch.allclose(s3, xa, atol=1e-2)
    s4, _ = run("a|eta=0.7", seeds=(3, 4))
    assert not torch.allclose(s4, s1, atol=1e-3)
    # scheduler step restored after an SDE member
    assert sch.step == ctrl._orig_step
    # CADS / interval guidance / particle guidance run and change the result
    c1, _ = run("a|cads=0.5"); assert not torch.allclose(c1, xa, atol=1e-4)
    i1, _ = run("a|ig=0.0-0.5"); assert not torch.allclose(i1, xa, atol=1e-4)
    i2, _ = run("a|ig=0.0-1.0"); assert torch.allclose(i2, xa, atol=1e-5)
    p1, _ = run("a|pg=0.5"); assert not torch.allclose(p1, xa, atol=1e-4)
    # temp scales the initial latents in Family.generate (tested in the GPU smoke test)


@torch.no_grad()
def test_peft_format_loader(tmp_path):
    """A Flow-GRPO-style PEFT dir (PeftModel.save_pretrained) loads with identical outputs."""
    from peft import LoraConfig, PeftModel, get_peft_model
    tr = tiny_transformer()
    pm = get_peft_model(copy.deepcopy(tr), LoraConfig(r=4, lora_alpha=16, target_modules=["to_q", "to_k", "to_v", "to_out.0", "proj_out"],
                                                      init_lora_weights=True))
    g = torch.Generator().manual_seed(5)
    for n, p in pm.named_parameters():
        if "lora_B" in n:
            p.data = torch.randn(p.shape, generator=g) * 0.3
    pm.save_pretrained(tmp_path / "lora")
    kw = inputs(cfg_batched=False)
    t = torch.tensor([500.0, 500.0])
    want = pm(timestep=t, return_dict=False, **kw)[0]
    fresh = tiny_transformer()
    n = load_peft_lora(fresh, str(tmp_path / "lora"), "gx")
    assert n > 0
    sw = LoraSwitch(fresh)
    sw.use("gx", 1.0)
    got = fresh(timestep=t, return_dict=False, **kw)[0]
    assert torch.allclose(got, want, atol=1e-5)
    sw.use(None)
    base = fresh(timestep=t, return_dict=False, **kw)[0]
    assert torch.allclose(base, tr(timestep=t, return_dict=False, **kw)[0], atol=1e-5)


def test_spec_parse_and_tags():
    m = MemberSpec.parse("vmix:geneval_kl|a=0.25,cfg=3")
    assert (m.kind, m.sharp, m.a, m.cfg) == ("vmix", "geneval_kl", 0.25, 3.0)
    assert m.tag == "vmix-geneval_kl__a0.25_cfg3"
    assert MemberSpec.parse("geneval_kl").kind == "lora"
    assert MemberSpec.parse("base|ig=0.2-0.8").ig == (0.2, 0.8)
    with pytest.raises(ValueError):
        MemberSpec.parse("foo:bar")
    with pytest.raises(ValueError):
        MemberSpec.parse("base|zzz=1")
    assert cads_gamma(0.5, 0.6, 0.9) == 1 and cads_gamma(0.95, 0.6, 0.9) == 0 and abs(cads_gamma(0.75, 0.6, 0.9) - 0.5) < 1e-9


def test_seeding_determinism():
    assert image_seed("geneval_0000", 3) == prompt_hash("geneval_0000") * 1000 + 3
    import hashlib
    assert prompt_hash("geneval_0000") == int(hashlib.sha256(b"geneval_0000").hexdigest()[:8], 16) % 2 ** 31
    a = initial_noise([image_seed("p", 0), image_seed("p", 1)], (4, 8, 8))
    b = initial_noise([image_seed("p", 1)], (4, 8, 8))
    assert torch.equal(a[1], b[0])          # independent of batch composition
    assert not torch.equal(a[0], a[1])
    assert image_seed("p", 0) != image_seed("q", 0)
