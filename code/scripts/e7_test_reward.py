"""Unit tests of the E7 reward (revised: LOO block credit, eps on every correct image) and of the corridor merge. CPU.

PYTHONNOUSERSITE=1 python code/scripts/e7_test_reward.py
(1) exact enumeration: the score-function gradient with the per-image reward equals the gradient of the block objective
    (G/c) * sum_m W_m [1 - (1 - q_m)^c] + eps * G * P(correct)   (THEORY E2(iii)), for c in {1, 2, 4}, random policies;
(2) I2: copying the tuned modes never beats a new mode; reward is monotone in novelty;
(3) binomial pool weight, per-prompt pools, incorrect -> 0; (4) corridor merge and fresh adapter at the anchor.
"""
import itertools
import os
import sys
from math import comb

import numpy as np
import torch

_ROOT = os.environ.get("MOSAIC_ROOT", os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
sys.path.insert(0, os.path.join(_ROOT, "code", "third_party", "flow_grpo"))
from flow_grpo import mosaic_e7 as e7  # noqa: E402

fails = []


def check(name, cond):
    print(("PASS " if cond else "FAIL ") + name)
    if not cond:
        fails.append(name)


D = 8
E = np.eye(D)
TAU = 0.34

# ---------------- (1) unbiased gradient by exact enumeration
# categorical policy over outcomes {mode 0..M-1 (correct), wrong}; mode m <-> embedding E[m]; pool: N = 4 images,
# counts of correct pool images per mode given (W_m = C(N - n_m, rho) / C(N, rho)).
rng = np.random.default_rng(0)
M, N = 3, 4
ok_all = True
worst = 0.0
for trial in range(6):
    G = 4
    c = [1, 2, 4][trial % 3]
    rho = [1, 2][trial % 2]
    eps = [0.0, 0.1][trial // 3]
    n_pool = rng.integers(0, 3, M)                       # correct pool images in each mode
    pool_E = np.stack([E[m] for m in range(M) for _ in range(n_pool[m])]) if n_pool.sum() else np.zeros((0, D))
    pool = {"p": (pool_E, N)}
    z = rng.normal(size=M + 1)
    q = np.exp(z) / np.exp(z).sum()
    # exact E[sum_i r_i grad log p(y_i)] over all G-tuples
    grad_sf = np.zeros(M + 1)
    for tup in itertools.product(range(M + 1), repeat=G):
        p = np.prod([q[t] for t in tup])
        cor = [t < M for t in tup]
        emb = np.stack([E[t] if t < M else E[D - 1] for t in tup])
        r, _ = e7.marginal_gain_rewards(["p"] * G, cor, emb, pool, TAU, eps, rho, c)
        for i, t in enumerate(tup):
            g = -q.copy(); g[t] += 1                        # grad_z log softmax_t
            grad_sf += p * r[i] * g
    W = np.array([comb(N - n_pool[m], rho) / comb(N, rho) for m in range(M)])

    def J(zz):
        qq = np.exp(zz) / np.exp(zz).sum()
        return (G / c) * np.sum(W * (1 - (1 - qq[:M]) ** c)) + eps * G * qq[:M].sum()

    h = 1e-6
    grad_J = np.array([(J(z + h * np.eye(M + 1)[j]) - J(z - h * np.eye(M + 1)[j])) / (2 * h) for j in range(M + 1)])
    err = np.abs(grad_sf - grad_J).max()
    worst = max(worst, err)
    ok_all &= err < 1e-6
check(f"exact enumeration: per-image reward gradient == grad of block objective (c=1,2,4; rho=1,2; eps=0,0.1), max err {worst:.1e}", ok_all)

# ---------------- (2) I2 and monotonicity
pool = {"p": (np.stack([E[0], E[1]]), 16)}
G = 16
copies = np.stack([E[0]] * G)                     # all copies of a tuned mode
newone = np.stack([E[3]] * G)                     # all in one new mode
spread = np.stack([E[2 + (i % 4)] for i in range(G)])   # 4 new modes x 4
rc, _ = e7.marginal_gain_rewards(["p"] * G, [True] * G, copies, pool, TAU, 0.1, 4, 4)
rn, _ = e7.marginal_gain_rewards(["p"] * G, [True] * G, newone, pool, TAU, 0.1, 4, 4)
rs, _ = e7.marginal_gain_rewards(["p"] * G, [True] * G, spread, pool, TAU, 0.1, 4, 4)
check("I2: all-new-mode group never earns less than all-copies-of-tuned group", rn.sum() >= rc.sum() - 1e-12)
check("spreading over new modes earns more than one new mode", rs.sum() > rn.sum())
two = np.stack([E[0], E[3]] + [E[6]] * 14)
r2, info = e7.marginal_gain_rewards(["p"] * 16, [True, True] + [False] * 14, two, pool, TAU, 0.1, 4, 4)
check("per-image monotone: a new-mode image earns more than a covered one (same group)", r2[1] > r2[0])
check("eps paid to every correct image (covered one gets >= eps)", r2[0] >= 0.1 - 1e-12)
check("incorrect -> 0", np.all(r2[2:] == 0))
# binomial pool weight: n correct pool images in the mode, N = 16, rho = 4
p3 = {"p": (np.stack([E[0]] * 13), 16)}
r3, i3 = e7.marginal_gain_rewards(["p"], [True], E[0][None], p3, TAU, 0.0, 4, 1)
check("W = C(16-13,4)/C(16,4) = 0 when 13 of 16 tuned images are in the mode", np.isclose(i3["W"][0], 0.0))
p4 = {"p": (np.stack([E[0]] * 2), 16)}
r4, i4 = e7.marginal_gain_rewards(["p"], [True], E[0][None], p4, TAU, 0.0, 4, 1)
check("W = C(14,4)/C(16,4) when 2 of 16 tuned images are in the mode", np.isclose(i4["W"][0], comb(14, 4) / comb(16, 4)))
r5, _ = e7.marginal_gain_rewards(["p", "q"], [True, True], np.stack([E[0], E[0]]), {"p": (np.stack([E[0]] * 16), 16)}, TAU, 0.0, 4, 1)
check("pool is per prompt (missing prompt -> empty pool, W = 1)", np.isclose(r5[0], 0) and np.isclose(r5[1], 1.0))
check("threshold: distance 0.36 > tau novel, 0.04 < tau covered",
      e7.marginal_gain_rewards(["p"], [True], (lambda v: v / np.linalg.norm(v))(E[0] + 1.2 * E[2])[None], pool, TAU, 0.1, 4, 4)[1]["novel"][0]
      and e7.marginal_gain_rewards(["p"], [True], (lambda v: v / np.linalg.norm(v))(E[0] + 0.3 * E[2])[None], pool, TAU, 0.1, 4, 4)[1]["covered"][0])

# ---------------- (3b) the module default is the calibrated tau_train and is the one actually used
import json as _json  # noqa: E402
cal = _json.load(open(os.path.join(_ROOT, "results", "e7", "pool", "tau_calib.json")))
check(f"module default TAU == tau_calib.json tau_train ({e7.TAU} == {cal['tau_train']})", abs(e7.TAU - cal["tau_train"]) < 1e-12)
v = E[0] * np.cos(np.arccos(1 - 0.25)) + E[2] * np.sin(np.arccos(1 - 0.25))      # cosine distance 0.25 from E[0]
rd, idd = e7.marginal_gain_rewards(["p"], [True], v[None], {"p": (E[0][None], 16)})   # all defaults
check("default threshold: distance 0.25 (0.16 < d < 0.34) is novel under the default", bool(idd["novel"][0]))
v2 = E[0] * np.cos(np.arccos(1 - 0.10)) + E[2] * np.sin(np.arccos(1 - 0.10))
rd2, idd2 = e7.marginal_gain_rewards(["p"], [True], v2[None], {"p": (E[0][None], 16)})
check("default threshold: distance 0.10 is covered under the default", bool(idd2["covered"][0]))

# ---------------- (4) corridor merge and fresh adapter
from peft import LoraConfig, get_peft_model  # noqa: E402
from peft.tuners.lora import LoraLayer  # noqa: E402


class Tiny(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.to_q = torch.nn.Linear(8, 8)

    def forward(self, h):
        return self.to_q(h)


torch.manual_seed(0)
m = get_peft_model(Tiny(), LoraConfig(r=4, lora_alpha=8, target_modules=["to_q"], init_lora_weights="gaussian"))
W0 = m.base_model.model.to_q.base_layer.weight.detach().clone()
for n_, p in m.named_parameters():
    if "lora_B" in n_:
        torch.nn.init.normal_(p)
lay = m.base_model.model.to_q
full = (lay.lora_B["default"].weight @ lay.lora_A["default"].weight * lay.scaling["default"]).detach()
for mod in m.modules():
    if isinstance(mod, LoraLayer):
        mod.scaling["default"] = mod.scaling["default"] * 0.5
merged = m.merge_and_unload()
check("corridor merge: W = W0 + 0.5 * scaling * B A", torch.allclose(merged.to_q.weight, W0 + 0.5 * full, atol=1e-5))
ref = merged.to_q.weight.detach().clone(); bias = merged.to_q.bias.detach().clone()
g = get_peft_model(merged, LoraConfig(r=4, lora_alpha=8, target_modules=["to_q"], init_lora_weights="gaussian"))
h = torch.randn(2, 8)
check("new adapter starts at the anchor (output unchanged)", torch.allclose(g(h), h @ ref.T + bias, atol=1e-5))
check("new adapter trainable params fp32", all(p.dtype == torch.float32 for p in g.parameters() if p.requires_grad))

print("\nALL PASS" if not fails else "\nFAILURES: " + ", ".join(fails))
sys.exit(1 if fails else 0)
