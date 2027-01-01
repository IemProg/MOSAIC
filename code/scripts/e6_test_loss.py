"""Unit tests of the E6 trained-corridor loss (patch #5, flow_grpo/mosaic_geneval.py). CPU, ~10 s.

PYTHONNOUSERSITE=1 python code/scripts/e6_test_loss.py
Checks: (1) sign of the clipped surrogate; (2) 1/alpha weighting makes LoRA gradients scale-invariant;
(3) the novelty bonus is paid only to correct alpha-half images at small alpha whose mode the group's other
correct images (incl. all alpha = 1 images) do not have; (4) paired seeds; (5) sub-group advantages;
(6) per-sample LoRA scaling (LoraScaler) == peft scalar scaling, outputs and gradients.
"""
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "third_party", "flow_grpo")))
from flow_grpo import mosaic_geneval as e6  # noqa: E402

LAM = {0.25: 1.0, 0.5: 0.5, 0.75: 0.0, 1.0: 0.0}
failures = []


def check(name, cond):
    print(("PASS " if cond else "FAIL ") + name)
    if not cond:
        failures.append(name)


# (1) sign: positive advantage -> descending the loss raises the log-prob, negative lowers it
for A in (1.0, -1.0):
    lp = torch.zeros(4, requires_grad=True)
    old = torch.zeros(4)
    loss = e6.policy_loss(torch.full((4,), A), torch.exp(lp - old), 1e-4, torch.ones(4))
    loss.backward()
    check(f"sign: A={A:+.0f} -> dL/dlogp has sign {-A:+.0f}", bool(torch.all(torch.sign(lp.grad) == -np.sign(A))))
# clipping: once the ratio is outside the trust region in the advantage direction the gradient vanishes
lp = torch.full((2,), 0.01, requires_grad=True)
e6.policy_loss(torch.ones(2), torch.exp(lp), 1e-4, torch.ones(2)).backward()
check("clip: ratio>1+eps with A>0 has zero gradient", bool(torch.all(lp.grad == 0)))
# weight: 1/alpha multiplies each image's loss
lp = torch.zeros(2, requires_grad=True)
e6.policy_loss(torch.ones(2), torch.exp(lp), 1e-4, torch.tensor([0.25, 1.0])).backward()
check("weight: image at alpha=0.25 gets 4x the gradient of alpha=1", bool(torch.isclose(lp.grad[0], 4 * lp.grad[1])))

# (2) 1/alpha makes the LoRA gradient scale-invariant: y = W x + alpha * B A x, with B chosen so that alpha*B is
# the same function at every alpha; the weighted loss then gives the same gradient w.r.t. alpha*B (i.e. the update
# of the effective LoRA alpha*B*A per unit learning rate is alpha^2 * dL/dB / alpha = alpha * ... see below).
torch.manual_seed(0)
d, r = 6, 2
W, Am = torch.randn(d, d), torch.randn(r, d)
B1 = torch.randn(d, r)
x, target = torch.randn(5, d), torch.randn(5, d)
grads = {}
for a in (0.25, 0.5, 1.0):
    B = (B1 / a).clone().requires_grad_(True)
    y = x @ W.T + a * (x @ Am.T) @ B.T
    logp = -((y - target) ** 2).mean(1)
    loss = e6.policy_loss(torch.ones(5), torch.exp(logp - logp.detach()), 1e9, torch.full((5,), a))
    loss.backward()
    grads[a] = B.grad.clone()
# without the weight dL/dB(alpha) = alpha * g; with it = g for every alpha (g = gradient w.r.t. the product)
check("1/alpha: weighted LoRA gradient identical at alpha=0.25, 0.5, 1",
      all(torch.allclose(grads[a], grads[1.0], atol=1e-5) for a in grads))

# (3) novelty bonus
P = ["p"] * 8
alphas = [0.25] * 4 + [1.0] * 4
correct = [True, True, True, False, True, True, True, True]
keys = ["m1", "m2", "m2", None, "m3", "m3", "m1", "m4"]
b = e6.novelty_bonus(P, alphas, correct, keys, LAM)
check("bonus: mode shared with an alpha=1 image -> 0", b[0] == 0.0)
check("bonus: mode repeated within the alpha half -> 0", b[1] == 0.0 and b[2] == 0.0)
check("bonus: incorrect image -> 0", b[3] == 0.0)
check("bonus: alpha=1 images never get the bonus (even singleton m4)", np.all(b[4:] == 0.0))
keys2 = ["m9", "m2", "m2", None, "m3", "m3", "m1", "m4"]
b2 = e6.novelty_bonus(P, alphas, correct, keys2, LAM)
check("bonus: new singleton mode at alpha=0.25 -> 1.0", b2[0] == 1.0 and b2[1:].sum() == 0)
b3 = e6.novelty_bonus(P, [0.5] * 4 + [1.0] * 4, correct, keys2, LAM)
check("bonus: same at alpha=0.5 -> lambda(0.5)=0.5", b3[0] == 0.5)
b4 = e6.novelty_bonus(P, [0.75] * 4 + [1.0] * 4, correct, keys2, LAM)
check("bonus: alpha=0.75 -> 0 (lambda>0 only at small alpha)", b4.sum() == 0)
check("bonus: lambda grid default = 1,0.5,0,0", e6.grid()[1] == LAM)
two = ["p"] * 4 + ["q"] * 4
b5 = e6.novelty_bonus(two, [0.25, 0.25, 1, 1, 0.25, 0.25, 1, 1], [True] * 8, ["a", "b", "b", "c", "a", "z", "a", "a"], LAM)
check("bonus: computed per prompt group", list(b5) == [1.0, 0, 0, 0, 0, 1.0, 0, 0])

# (4) paired seeds
rng = np.random.default_rng(0)
seen = set()
for t in range(40):
    al, sd = e6.assign_alphas_paired(["p"] * 16, rng, base_seed=t)
    a = al.min()
    seen.add(a)
    if a < 1:
        ok = (al[:8] == a).all() and (al[8:] == 1).all() and (sd[:8] == sd[8:]).all() and len(set(sd[:8])) == 8
    else:
        ok = (al == 1).all() and len(set(sd)) == 16
    if not ok:
        break
check("seeds: alpha half = first 8 at alpha, partner r shares seed r; alpha=1 groups 16 distinct seeds", ok)
check("seeds: all four alphas drawn", seen == {0.25, 0.5, 0.75, 1.0})

# (5) sub-group advantages
R = np.array([1, 0.5, 0.5, 0, 1, 1, 1, 0.8])
adv = e6.subgroup_advantages(P, alphas, R)
check("advantages: zero mean within each (prompt, alpha) sub-group",
      abs(adv[:4].mean()) < 1e-9 and abs(adv[4:].mean()) < 1e-9)
check("advantages: global std", np.allclose(adv[:4], (R[:4] - R[:4].mean()) / (R.std() + 1e-4)))

# (6) per-sample LoRA scale == peft scalar scale (forward + gradients), on a tiny attention-like module
try:
    from peft import LoraConfig, get_peft_model
    from flow_grpo.mosaic_alpha import LoraScaler

    class Tiny(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.to_q = torch.nn.Linear(8, 8)

        def forward(self, h):
            return self.to_q(h)

    torch.manual_seed(1)
    m = get_peft_model(Tiny(), LoraConfig(r=4, lora_alpha=8, target_modules=["to_q"], init_lora_weights="gaussian"))
    for n_, p in m.named_parameters():
        if "lora_B" in n_:
            torch.nn.init.normal_(p)
    h = torch.randn(3, 5, 8)
    sc = LoraScaler(m)
    al = np.array([0.25, 0.5, 1.0])
    sc.set(al)
    out = m(h)
    out.sum().backward()
    g_ps = [p.grad.clone() for n_, p in m.named_parameters() if "lora" in n_]
    m.zero_grad()
    sc.reset()
    ref, g_ref = [], None
    for i, a in enumerate(al):
        sc.set(np.array([a]))
        o = m(h[i:i + 1])
        o.sum().backward()
        ref.append(o.detach())
    g_ref = [p.grad.clone() for n_, p in m.named_parameters() if "lora" in n_]
    sc.reset()
    check("LoraScaler: per-sample outputs == per-alpha outputs", torch.allclose(out.detach(), torch.cat(ref), atol=1e-5))
    check("LoraScaler: per-sample gradients == sum of per-alpha gradients",
          all(torch.allclose(a_, b_, atol=1e-5) for a_, b_ in zip(g_ps, g_ref)))
except ImportError as ex:
    print("SKIP LoraScaler test:", ex)

print(f"\n{'ALL PASS' if not failures else 'FAILURES: ' + ', '.join(failures)}")
sys.exit(1 if failures else 0)
