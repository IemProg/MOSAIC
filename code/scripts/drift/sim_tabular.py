"""B1 simulation (a): exact GRPO updates on a tabular softmax policy over "atoms" (images).  CPU, numpy.

Outcome space: M correct modes, mode m made of n_m atoms, plus W wrong atoms.  Binary reward (1 on correct atoms),
so the objective is neutral among correct atoms (tilt invariance holds at the optimum).  One GRPO step per iteration:
G samples from pi, group-mean baseline, std normalisation (group std, as Flow-GRPO per-prompt; or none), on-policy so
the PPO clip is inactive, exact gradient of beta*KL(pi || p0) in logits.  Update rules:
  pg       vanilla GRPO:            dtheta_a = eta/G * sum_g A_g 1[y_g = a]          (E = eta * pi_a * A(a))
  npg      importance-weighted:     dtheta_a = eta/G * sum_g A_g 1[y_g = a] / pi_a   (E = eta * A(a): natural PG /
           mirror descent; the iterates stay on the tilt family p0 e^{c r} in expectation)
  modebal  mode-balanced advantages (PLAN_v4 B3): every correct mode present in the group gets the same total
           positive advantage (A_g scaled by K / (M_present * n_m(g)) for correct samples), wrong samples unchanged.
Geometries:  peaked = every mode has the same number of atoms (big modes have heavy atoms: high density);
             wide   = atoms of equal mass (n_m proportional to the mode's share: equal density).
Outputs per config (S seeds): final correct-conditional mode shares, D_8 (expected distinct modes among 8 correct),
P(final top mode = base top), cross-seed correlation of increments (drift => 0, deterministic => 1), and the
one-step moments of the log-ratio between modes 1 and 2 against the closed forms in REPORT.md Sec. 2.

python3 code/scripts/drift/sim_tabular.py [--quick] -> results/ideas/drift/sim_tabular.{json,md}
"""
from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import os
import time

import numpy as np

ROOT = os.environ.get("MOSAIC_ROOT", os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..")))
ap = argparse.ArgumentParser()
ap.add_argument("--quick", action="store_true")
ap.add_argument("--out", default=os.path.join(ROOT, "results/ideas/drift"))
args = ap.parse_args()
CODE_SHA = hashlib.sha256(open(__file__, "rb").read()).hexdigest()[:16]
RHO0 = np.array([0.4, 0.3, 0.2, 0.1])
P0C = 0.5
M = len(RHO0)
W = 8


def make_base(geom, atoms=8):
    if geom == "peaked":
        n = np.full(M, atoms)
    else:  # wide: atoms proportional to share, equal atom mass
        n = np.maximum(1, np.round(RHO0 / RHO0.min() * 2).astype(int))
    mode = np.concatenate([np.full(k, m) for m, k in enumerate(n)] + [np.full(W, -1)])
    p = np.concatenate([np.full(k, P0C * RHO0[m] / k) for m, k in enumerate(n)] + [np.full(W, (1 - P0C) / W)])
    return mode, p


def cond_shares(pi, mode):
    q = np.stack([pi[:, mode == m].sum(1) for m in range(M)], 1)
    return q / q.sum(1, keepdims=True), q.sum(1)


def D_j(rho, j=8):
    return (1 - (1 - rho) ** j).sum(-1)


def run(geom, rule, G, eta, beta, T, S, std="group", seed=0, record=()):
    mode, p0 = make_base(geom)
    A_ = len(p0)
    corr = mode >= 0
    th0 = np.log(p0)
    th = np.tile(th0, (S, 1))
    rng = np.random.default_rng(seed)
    traj = {}
    for t in range(T + 1):
        th = th - th.max(1, keepdims=True)
        logpi = th - np.log(np.exp(th).sum(1, keepdims=True))
        pi = np.exp(logpi)
        if t in record:
            traj[t] = cond_shares(pi, mode)[0].copy()
        if t == T:
            break
        n = rng.multinomial(G, pi)                               # (S, A) counts
        K = (n * corr).sum(1)
        ph = K / G
        sd = np.sqrt(ph * (1 - ph)) if std == "group" else np.ones(S)
        Ap = (1 - ph) / (sd + 1e-4); An = -ph / (sd + 1e-4)
        if std == "none":
            Ap, An = 1 - ph, -ph
        adv = np.where(corr[None], Ap[:, None], An[:, None])     # per-atom advantage of a sample of that atom
        if rule == "modebal":
            nm = np.stack([(n * (mode == m)).sum(1) for m in range(M)], 1)
            present = (nm > 0).sum(1)
            scale = np.zeros_like(n, dtype=float)
            for m in range(M):
                s = np.where(nm[:, m] > 0, K / np.maximum(present, 1) / np.maximum(nm[:, m], 1), 0)
                scale[:, mode == m] = s[:, None]
            scale[:, ~corr] = 1.0
            adv = adv * scale
        g = n * adv / G
        if rule == "npg":   # importance-weighted (natural) PG; propensity floored at 1e-3 and step clipped (variance control)
            g = np.clip(g / np.maximum(pi, 1e-3), -5.0 / max(eta, 1e-9), 5.0 / max(eta, 1e-9))
        kl = (pi * (logpi - th0)).sum(1, keepdims=True)
        gkl = pi * (logpi - th0 - kl)
        th = th + eta * g - eta * beta * gkl
    rho, acc = cond_shares(pi, mode)
    return rho, acc, traj


def summarize(rho, acc):
    S = len(rho)
    inc = rho - RHO0
    # cross-seed correlation of increments (mean over seed pairs of <inc_i, inc_j>) / mean |inc|^2
    G_ = inc @ inc.T
    off = (G_.sum() - np.trace(G_)) / (S * (S - 1))
    r = off / max(np.trace(G_) / S, 1e-15)
    return dict(acc=float(acc.mean()), rho_mean=rho.mean(0).round(4).tolist(), rho_sd=rho.std(0).round(4).tolist(),
                D8=float(D_j(rho).mean()), D8_base=float(D_j(RHO0)), debt8_cond=float(D_j(RHO0) - D_j(rho).mean()),
                p_top_is_base_top=float((rho.argmax(1) == 0).mean()), r_cross_seed=float(r),
                d_top_share=float(rho[:, 0].mean() - RHO0[0]))


def one_step_moments(geom, G, eta, S=200000, seed=7):
    """Monte Carlo of the one-step change of x = log(rho_1/rho_2) at the base vs the closed forms (pg, group std)."""
    mode, p0 = make_base(geom)
    corr = mode >= 0
    rng = np.random.default_rng(seed)
    n = rng.multinomial(G, p0, size=S)
    K = (n * corr).sum(1); ph = K / G; sd = np.sqrt(ph * (1 - ph))
    Ap = np.where(sd > 0, (1 - ph) / (sd + 1e-4), 0.0)
    dth = eta / G * n * Ap[:, None]
    # change in log mode-mass ratio, first order: sum over atoms of (pi_a / pi_m) dtheta_a
    w = p0 / np.array([p0[mode == mode[a]].sum() if mode[a] >= 0 else 1 for a in range(len(p0))])
    x = lambda m: (dth[:, mode == m] * w[mode == m]).sum(1)
    dx = x(0) - x(1)
    # closed forms (Sec. 2): E dx = eta * E[A+ K/G] * (rho1*h1 - rho2*h2), h_m = within-mode collision probability
    h = np.array([((p0[mode == m] / p0[mode == m].sum()) ** 2).sum() for m in range(M)])
    h3 = np.array([((p0[mode == m] / p0[mode == m].sum()) ** 3).sum() for m in range(M)])
    EApK = (Ap * K / G).mean()
    dm = RHO0[0] * h[0] - RHO0[1] * h[1]
    mean_pred = eta * EApK * dm
    var_pred = (eta / G) ** 2 * ((Ap ** 2 * K).mean() * (RHO0[0] * h3[0] + RHO0[1] * h3[1] - dm ** 2) + (Ap * K).var() * dm ** 2)
    return dict(mean_mc=float(dx.mean()), mean_pred=float(mean_pred), var_mc=float(dx.var()), var_pred=float(var_pred), h=h.round(4).tolist())


def main():
    t0 = time.time()
    S = 64 if args.quick else 200
    T = 1500 if args.quick else 3000
    res = dict(code_sha=CODE_SHA, rho0=RHO0.tolist(), p0_correct=P0C, S=S, T=T, configs=[])
    md = ["# B1 simulation (a): tabular softmax, exact GRPO (code/scripts/drift/sim_tabular.py)", "",
          f"code_sha {CODE_SHA}; base correct-mode shares {RHO0.tolist()}, base accuracy {P0C}; {S} seeds x {T} steps per config; "
          "D8 = expected distinct modes among 8 correct images (base: %.3f)." % D_j(RHO0), ""]
    # moments check
    res["moments"] = {f"{g}_G{G}": one_step_moments(g, G, 0.5) for g in ("peaked", "wide") for G in (8, 32)}
    md += ["## One-step moments of x = log(rho_1/rho_2) at the base (vanilla GRPO, eta 0.5): Monte Carlo vs closed form", "",
           "| geometry, G | E dx (MC) | E dx (pred) | Var dx (MC) | Var dx (pred) | within-mode collision h |", "|---|---|---|---|---|---|"]
    for k, v in res["moments"].items():
        md.append(f"| {k} | {v['mean_mc']:.5f} | {v['mean_pred']:.5f} | {v['var_mc']:.6f} | {v['var_pred']:.6f} | {v['h']} |")
    grid = []
    for geom in ("peaked", "wide"):
        for rule in ("pg", "npg", "modebal"):
            for G in (8, 16, 32):
                for eta in (0.1, 0.5, 2.0):
                    for beta in (0.0, 0.04, 0.2):
                        grid.append((geom, rule, G, eta, beta, "group"))
    for geom in ("peaked", "wide"):
        for eta in (0.1, 0.5, 2.0):
            grid.append((geom, "pg", 16, eta, 0.0, "none"))
    md += ["", "## Final state", "", "| geom | rule | std | G | eta | beta | acc | rho (mean over seeds) | sd of rho | D8 | cond. debt D8_0 - D8 | P(top = base top) | r cross-seed |",
           "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for i, (geom, rule, G, eta, beta, std) in enumerate(grid):
        rho, acc, _ = run(geom, rule, G, eta, beta, T, S, std=std, seed=1000 + i)
        s = summarize(rho, acc)
        s.update(geom=geom, rule=rule, G=G, eta=eta, beta=beta, std=std)
        res["configs"].append(s)
        md.append(f"| {geom} | {rule} | {std} | {G} | {eta} | {beta} | {s['acc']:.3f} | {s['rho_mean']} | {s['rho_sd']} | {s['D8']:.3f} | "
                  f"{s['debt8_cond']:+.3f} | {s['p_top_is_base_top']:.2f} | {s['r_cross_seed']:+.2f} |")
    # trajectories for the figure: debt vs steps, G = 8 vs 32, pg peaked/wide and npg
    rec = sorted(set(np.unique(np.geomspace(1, T, 30).astype(int)).tolist() + [0]))
    res["traj"] = {}
    for geom, rule, G in itertools.product(("peaked", "wide"), ("pg", "npg", "modebal"), (8, 32)):
        _, _, tr = run(geom, rule, G, 0.5, 0.0, T, S, seed=5, record=rec)
        res["traj"][f"{geom}|{rule}|G{G}"] = {int(t): dict(debt=float(D_j(RHO0) - D_j(v).mean()), sd_top=float(v[:, 0].std()),
                                                         top=float(v[:, 0].mean())) for t, v in tr.items()}
    res["seconds"] = time.time() - t0
    json.dump(res, open(os.path.join(args.out, "sim_tabular.json"), "w"), indent=1)
    open(os.path.join(args.out, "sim_tabular.md"), "w").write("\n".join(md) + "\n")
    print("\n".join(md)); print(f"{res['seconds']:.0f}s")


main()
