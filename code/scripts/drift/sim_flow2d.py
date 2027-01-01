"""B1 simulation (b): a 2-D conditional flow-matching model tuned with a Flow-GRPO-style update.  CPU, torch.

Data: P = 4 "prompts" (one-hot condition).  Each prompt has the same 4 correct mode locations (shared "layouts"; centres
on a circle of radius 2) with prompt-specific shares, plus wrong mass (a centre blob and blobs between the correct
modes, i.e. near-misses).  Binary reward: 1 iff the sample is within R_OK of a correct centre (mode = nearest centre).
Scenarios (share of correct mass per mode):
  cyclic  p_c = roll([.4,.3,.2,.1], c): every prompt has its own majority, the cross-prompt average is uniform.
  global  prompt 0 = [.1,.4,.3,.2] (own majority = mode 1); prompts 1-3 = [.5,.2,.2,.1] (global majority = mode 0).
Base: flow matching MLP (shared parameters across prompts), trained once per scenario (fixed base for all RL seeds).
Tuning: Flow-GRPO (Liu et al. 2025) SDE sampler (noise level a, T steps, per-step Gaussian log-probs), per-prompt group
advantages (r - mean)/(std + 1e-4), PPO clip on per-step ratios, 2 inner updates per batch, per-step KL to the base
(beta), Adam.  Variant modebal: correct samples' advantages scaled by K / (M_present n_m) per group (PLAN_v4 B3).
Evaluation: ODE (deterministic, T_eval steps) and SDE, 2000 samples per prompt: accuracy, correct-mode shares,
D8 (expected distinct modes among 8 correct), cross-seed correlation of the share increments (drift 0, deterministic 1),
fraction of (seed, prompt) whose final top mode is the prompt's own base-majority / the global majority.

python3 code/scripts/drift/sim_flow2d.py [--quick] [--only NAME] -> results/ideas/drift/sim_flow2d.{json,md}
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import time

import numpy as np
import torch
import torch.nn as nn

ROOT = os.environ.get("MOSAIC_ROOT", os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..")))
ap = argparse.ArgumentParser()
ap.add_argument("--quick", action="store_true")
ap.add_argument("--out", default=os.path.join(ROOT, "results/ideas/drift"))
ap.add_argument("--only", default="")
ap.add_argument("--threads", type=int, default=6)
args = ap.parse_args()
torch.set_num_threads(args.threads)
CODE_SHA = hashlib.sha256(open(__file__, "rb").read()).hexdigest()[:16]

P, M = 4, 4
ANG = np.deg2rad([45, 135, 225, 315])
CENT = np.stack([2 * np.cos(ANG), 2 * np.sin(ANG)], 1)
WRONG = np.concatenate([[[0.0, 0.0]], 2 * np.stack([np.cos(ANG + np.pi / 4), np.sin(ANG + np.pi / 4)], 1)])
SD_OK, SD_W, R_OK = 0.25, 0.35, 0.75
P_CORRECT = 0.55
SCEN = {"cyclic": np.stack([np.roll([.4, .3, .2, .1], c) for c in range(P)]),
        "global": np.array([[.1, .4, .3, .2]] + [[.5, .2, .2, .1]] * 3)}
T_TRAIN, T_EVAL, NOISE = 10, 20, 0.7


def sample_data(scen, c, n, rng):
    rho = SCEN[scen][c]
    k = rng.random(n) < P_CORRECT
    out = np.empty((n, 2))
    m = rng.choice(M, k.sum(), p=rho)
    out[k] = CENT[m] + SD_OK * rng.standard_normal((k.sum(), 2))
    w = rng.integers(0, len(WRONG), (~k).sum())
    out[~k] = WRONG[w] + SD_W * rng.standard_normal(((~k).sum(), 2))
    return out


def reward_mode(x):
    d = np.linalg.norm(x[:, None, :] - CENT[None], axis=2)
    m = d.argmin(1)
    ok = d.min(1) < R_OK
    return ok.astype(float), np.where(ok, m, -1)


class Net(nn.Module):
    def __init__(self, h=256):
        super().__init__()
        self.f = nn.Sequential(nn.Linear(2 + 1 + P, h), nn.SiLU(), nn.Linear(h, h), nn.SiLU(), nn.Linear(h, h), nn.SiLU(), nn.Linear(h, 2))

    def forward(self, x, s, c):
        return self.f(torch.cat([x, s[:, None], nn.functional.one_hot(c, P).float()], 1))


def train_base(scen, steps, seed=0):
    torch.manual_seed(seed); rng = np.random.default_rng(seed)
    net = Net()
    opt = torch.optim.Adam(net.parameters(), 1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    for it in range(steps):
        c = rng.integers(0, P, 1024)
        x0 = np.empty((1024, 2))
        for ci in range(P):
            idx = np.nonzero(c == ci)[0]
            x0[idx] = sample_data(scen, ci, len(idx), rng)
        x0 = torch.tensor(x0, dtype=torch.float32); ct = torch.tensor(c)
        eps = torch.randn_like(x0); s = torch.rand(1024)
        xs = (1 - s[:, None]) * x0 + s[:, None] * eps
        loss = ((net(xs, s, ct) - (eps - x0)) ** 2).mean()
        opt.zero_grad(); loss.backward(); opt.step(); sched.step()
    return net


SIG = torch.linspace(1, 0, T_TRAIN + 1)


def sde_step(net, x, i, c, noise=NOISE, z=None):
    s, sp = SIG[i], SIG[i + 1]
    dt = sp - s
    v = net(x, s.expand(len(x)), c)
    den = 1 - (SIG[1] if s >= 1 else s)
    std = torch.sqrt(s / den) * noise
    mean = x * (1 + std ** 2 / (2 * s) * dt) + v * (1 + std ** 2 * (1 - s) / (2 * s)) * dt
    sd = std * torch.sqrt(-dt)
    return mean, sd


@torch.no_grad()
def rollout(net, c, gen):
    """SDE trajectories: returns xs list (T+1 states), final x."""
    x = torch.randn(len(c), 2, generator=gen)
    xs = [x]
    for i in range(T_TRAIN):
        mean, sd = sde_step(net, x, i, c)
        x = mean + sd * torch.randn(x.shape, generator=gen)
        xs.append(x)
    return xs


@torch.no_grad()
def sample_eval(net, c, n, ode=True, seed=0):
    gen = torch.Generator().manual_seed(seed)
    ct = torch.full((n,), c, dtype=torch.long)
    x = torch.randn(n, 2, generator=gen)
    if ode:
        sig = torch.linspace(1, 0, T_EVAL + 1)
        for i in range(T_EVAL):
            v = net(x, sig[i].expand(n), ct)
            x = x + v * (sig[i + 1] - sig[i])
        return x.numpy()
    for i in range(T_TRAIN):
        mean, sd = sde_step(net, x, i, ct)
        x = mean + sd * torch.randn(x.shape, generator=gen)
    return x.numpy()


def stats(net, ode=True, n=2000, seed=123):
    out = []
    for c in range(P):
        r, m = reward_mode(sample_eval(net, c, n, ode, seed + c))
        cnt = np.bincount(m[m >= 0], minlength=M)
        out.append(dict(acc=float(r.mean()), rho=(cnt / max(cnt.sum(), 1)).tolist()))
    return out


def D8(rho):
    return float((1 - (1 - np.asarray(rho)) ** 8).sum())


def tune(base, scen, G, lr, beta, iters, seed, modebal=False, clip=1e-3, inner=2):
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed)
    net = Net(); net.load_state_dict(base.state_dict())
    ref = base
    opt = torch.optim.Adam(net.parameters(), lr)
    c = torch.arange(P).repeat_interleave(G)
    for it in range(iters):
        xs = rollout(net, c, gen)
        r, mode = reward_mode(xs[-1].numpy())
        adv = np.zeros(len(c))
        for ci in range(P):
            idx = np.arange(ci * G, (ci + 1) * G)
            rr = r[idx]
            a = (rr - rr.mean()) / (rr.std() + 1e-4)
            if modebal:
                K = rr.sum(); mm = mode[idx]
                present = len(set(mm[mm >= 0].tolist()))
                for mo in set(mm[mm >= 0].tolist()):
                    sel = mm == mo
                    a[sel] *= K / (present * sel.sum())
            adv[idx] = a
        adv = torch.tensor(adv, dtype=torch.float32)
        with torch.no_grad():
            old_lp, ref_mean = [], []
            for i in range(T_TRAIN):
                mean, sd = sde_step(net, xs[i], i, c)
                old_lp.append((-((xs[i + 1] - mean) ** 2) / (2 * sd ** 2)).sum(1))
                ref_mean.append(sde_step(ref, xs[i], i, c)[0])
        for _ in range(inner):
            loss = 0.0
            for i in range(T_TRAIN):
                mean, sd = sde_step(net, xs[i], i, c)
                lp = (-((xs[i + 1] - mean) ** 2) / (2 * sd ** 2)).sum(1)
                ratio = torch.exp(lp - old_lp[i])
                pg = -torch.min(ratio * adv, torch.clamp(ratio, 1 - clip, 1 + clip) * adv).mean()
                kl = (((mean - ref_mean[i]) ** 2).sum(1) / (2 * sd ** 2)).mean()
                loss = loss + (pg + beta * kl) / T_TRAIN
            opt.zero_grad(); loss.backward(); opt.step()
    return net


def summarize(base_st, runs, scen):
    """runs: list over seeds of list over prompts of dict(acc, rho)."""
    S = len(runs)
    rho0 = np.array([b["rho"] for b in base_st])                       # (P, M)
    rho = np.array([[p["rho"] for p in r] for r in runs])              # (S, P, M)
    inc = (rho - rho0[None]).reshape(S, -1)
    Gm = inc @ inc.T
    rcross = float(((Gm.sum() - np.trace(Gm)) / (S * (S - 1))) / max(np.trace(Gm) / S, 1e-12)) if S > 1 else float("nan")
    own = rho0.argmax(1)
    glob = rho0.mean(0).argmax()
    top = rho.argmax(2)
    return dict(acc=float(np.mean([[p["acc"] for p in r] for r in runs])),
                D8_base=float(np.mean([D8(x) for x in rho0])), D8=float(np.mean([[D8(x) for x in rr] for rr in rho])),
                sd_rho=float(rho.std(0).mean()), r_cross_seed=rcross,
                p_top_own=float((top == own[None]).mean()), p_top_global=float((top == glob).mean()),
                p0_top_counts=np.bincount(top[:, 0], minlength=M).tolist(),
                rho_mean=rho.mean(0).round(3).tolist(), rho_base=rho0.round(3).tolist())


def main():
    t0 = time.time()
    q = args.quick
    base_steps = 3000 if q else 8000
    iters = 150 if q else 400
    S = 3 if q else 6
    outp = os.path.join(args.out, "sim_flow2d.json")
    res = json.load(open(outp)) if os.path.exists(outp) and not q else {}
    res.update(code_sha=CODE_SHA, quick=q, base_steps=base_steps, iters=iters, seeds=S, noise=NOISE, T_train=T_TRAIN)
    res.setdefault("runs", {})
    configs = []
    for scen in ("cyclic", "global"):
        configs += [(scen, G, lr, beta, mb) for G in (8, 32) for lr in (3e-4, 1e-3) for beta in (0.0,) for mb in (False,)]
        configs += [(scen, 16, 1e-3, 0.04, False), (scen, 16, 1e-3, 0.0, False), (scen, 16, 1e-3, 0.0, True)]
    bases = {}
    for scen, G, lr, beta, mb in configs:
        name = f"{scen}|G{G}|lr{lr:g}|b{beta:g}|{'modebal' if mb else 'std'}"
        if args.only and args.only not in name:
            continue
        if name in res["runs"] and not q:
            continue
        if scen not in bases:
            bases[scen] = train_base(scen, base_steps)
            res.setdefault("base", {})[scen] = dict(ode=stats(bases[scen], True), sde=stats(bases[scen], False))
        base = bases[scen]
        ode_runs, sde_runs = [], []
        for s in range(S):
            net = tune(base, scen, G, lr, beta, iters, seed=100 + s, modebal=mb)
            ode_runs.append(stats(net, True)); sde_runs.append(stats(net, False))
        res["runs"][name] = dict(ode=summarize(res["base"][scen]["ode"], ode_runs, scen), sde=summarize(res["base"][scen]["sde"], sde_runs, scen),
                                 per_seed_ode=ode_runs)
        print(name, json.dumps(res["runs"][name]["ode"]), f"{time.time() - t0:.0f}s", flush=True)
        json.dump(res, open(outp if not q else os.path.join(args.out, "sim_flow2d_quick.json"), "w"), indent=1)
    md = ["# B1 simulation (b): 2-D conditional flow matching + Flow-GRPO (code/scripts/drift/sim_flow2d.py)", "",
          f"code_sha {CODE_SHA}; {S} RL seeds per config, {iters} iterations, base {base_steps} steps; SDE noise {NOISE}, T={T_TRAIN}; eval ODE {T_EVAL} steps, 2000 samples/prompt.", ""]
    for scen, b in res.get("base", {}).items():
        md.append(f"base {scen} (ODE): acc " + ", ".join(f"{x['acc']:.2f}" for x in b["ode"]) + "; shares " + str([np.round(x["rho"], 2).tolist() for x in b["ode"]]))
    md += ["", "| config | acc | D8 base -> tuned (ODE) | D8 tuned SDE | sd of shares across seeds | r cross-seed | P(top = own base majority) | P(top = global majority) | prompt-0 top-mode counts | mean final shares |",
           "|---|---|---|---|---|---|---|---|---|---|"]
    for name, v in res["runs"].items():
        o, s = v["ode"], v["sde"]
        md.append(f"| {name} | {o['acc']:.3f} | {o['D8_base']:.2f} -> {o['D8']:.2f} | {s['D8']:.2f} | {o['sd_rho']:.3f} | {o['r_cross_seed']:+.2f} | "
                  f"{o['p_top_own']:.2f} | {o['p_top_global']:.2f} | {o['p0_top_counts']} | {o['rho_mean']} |")
    res["seconds"] = time.time() - t0
    json.dump(res, open(outp if not q else os.path.join(args.out, "sim_flow2d_quick.json"), "w"), indent=1)
    open(os.path.join(args.out, "sim_flow2d.md" if not q else "sim_flow2d_quick.md"), "w").write("\n".join(md) + "\n")
    print("\n".join(md))


main()
