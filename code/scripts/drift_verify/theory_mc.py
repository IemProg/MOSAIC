"""Independent check of B1 theory D1/D2 (REPORT.md section 2) on a tabular softmax, written from scratch.

One on-policy GRPO step on logits theta over atoms; G samples; binary reward r_a in {0,1};
advantages A_g = (r_g - mean r) / std r (population std of the group; A = 0 if std = 0);
update dtheta_a = (eta/G) sum_g A_g * d/dtheta_a log pi(y_g)   (full score function, incl. the -pi term).
x = log pi(C_m) - log pi(C_m') computed EXACTLY after the update (no linearisation), so agreement with the
first-order formula is a real test.  Natural-gradient variant: dtheta_a = (eta/G) sum_g A_g 1[y_g=a] / pi_a.

python3 code/scripts/drift_verify/theory_mc.py
"""
import numpy as np

rng = np.random.default_rng(12345)


def setup(case):
    # atoms: mode m, mode m', another correct mode, incorrect atoms; logits chosen per case
    if case == "unequal":     # m dense+sharp, m' wide
        lm = np.log([0.20, 0.05, 0.03]); lmp = np.log([0.04] * 6); lo = np.log([0.06, 0.06]); lw = np.log([0.06] * 5)
    elif case == "equal_density":   # all correct atoms equal prob -> neutral predicted
        lm = np.log([0.07] * 2); lmp = np.log([0.07] * 5); lo = np.log([0.07] * 3); lw = np.log([0.03] * 10)
    elif case == "equal_counts":    # equal atom counts, different share -> majority favoured
        lm = np.log([0.15] * 3); lmp = np.log([0.05] * 3); lo = np.log([0.05] * 3); lw = np.log([0.04] * 4)
    th = np.concatenate([lm, lmp, lo, lw])
    th = th - np.log(np.exp(th).sum())
    lab = np.array([0] * len(lm) + [1] * len(lmp) + [2] * len(lo) + [-1] * len(lw))
    return th, lab


def softmax(t):
    e = np.exp(t - t.max(-1, keepdims=True))
    return e / e.sum(-1, keepdims=True)


def run(case, G=16, eta=1e-3, R=400000, natural=False):
    th, lab = setup(case)
    pi = softmax(th)
    n = len(th)
    r = (lab >= 0).astype(float)
    p = pi[r == 1].sum()
    y = rng.choice(n, size=(R, G), p=pi)
    rg = r[y]
    mu = rg.mean(1, keepdims=True)
    sd = rg.std(1, keepdims=True)
    A = np.where(sd > 0, (rg - mu) / np.where(sd > 0, sd, 1), 0.0)
    cnt = np.zeros((R, n))
    np.add.at(cnt, (np.repeat(np.arange(R), G), y.ravel()), A.ravel())   # sum_g A_g 1[y_g = a]
    if natural:
        dth = eta / G * cnt / pi
    else:
        dth = eta / G * (cnt - A.sum(1, keepdims=True) * pi)            # full score function
    newpi = softmax(th + dth)
    x0 = np.log(pi[lab == 0].sum()) - np.log(pi[lab == 1].sum())
    x1 = np.log(newpi[:, lab == 0].sum(1)) - np.log(newpi[:, lab == 1].sum(1))
    dx = x1 - x0
    # formula
    pc = lambda m: pi[lab == m].sum()
    rho = lambda m: pc(m) / p
    h = lambda m, k=2: ((pi[lab == m] / pc(m)) ** k).sum()
    K = rng.binomial(G, p, size=2_000_000).astype(float)
    ph = K / G
    Ap = np.where((K > 0) & (K < G), np.sqrt((1 - ph) / np.maximum(ph, 1e-12)), 0.0)
    kappa = (Ap * K).mean() / G
    D = rho(0) * h(0) - rho(1) * h(1)
    mean_pred = eta * kappa * D
    var_pred = (eta / G) ** 2 * ((Ap ** 2 * K).mean() * (rho(0) * h(0, 3) + rho(1) * h(1, 3) - D ** 2) + (Ap * K).var() * D ** 2)
    se = dx.std() / np.sqrt(R)
    return dict(case=case, natural=natural, G=G, p=p, mc_mean=dx.mean(), mc_se=se, pred_mean=(0.0 if natural else mean_pred),
                mc_var=dx.var(), pred_var=var_pred, kappa=kappa, sqrt_p1p=np.sqrt(p * (1 - p)), D=D)


if __name__ == "__main__":
    print("case | natural | G | p | MC E[dx] (se) | predicted | MC Var | predicted Var (D2) | kappa vs sqrt(p(1-p))")
    for case in ("unequal", "equal_density", "equal_counts"):
        for G in (8, 32):
            for nat in (False, True):
                o = run(case, G=G, natural=nat)
                print(f"{case} | {nat} | {G} | {o['p']:.3f} | {o['mc_mean']:+.3e} ({o['mc_se']:.1e}) | {o['pred_mean']:+.3e} | "
                      f"{o['mc_var']:.3e} | {o['pred_var'] if not nat else float('nan'):.3e} | {o['kappa']:.3f} vs {o['sqrt_p1p']:.3f}")
