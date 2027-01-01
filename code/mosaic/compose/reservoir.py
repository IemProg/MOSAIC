"""MOSAIC-R (reward-filtered base reservoir) and the compute-matched filtered best-of-N LoRA baseline (CPU).

python -m mosaic.compose.reservoir --L geneval_nokl [--R 300] [--out ../results/compose/reservoir_geneval_nokl]

Grids are simulated by Monte Carlo draws (without replacement) from the stored pools with n = 32 paired-seed images
per prompt (pilot pools: base, geneval_kl, geneval_nokl on geneval200; GenEval verdicts, ImageReward / PickScore,
DINOv2 embeddings already computed). Per grid of k:

  MOSAIC      a LoRA images + b base images, random.                                  NFE = 80 (a + b)
  MOSAIC-R    a LoRA images random; each of the b base slots draws m base candidates and keeps the one with the
              highest filter score  s = z(reward) - beta * max_cos(DINOv2, images already in the grid);
              slots filled greedily after the LoRA images.                            NFE = 80 (a + b m)
  BoN-L       k LoRA slots with the same filter; total candidates C = a + b m spread round-robin over the slots
              (compute-matched to MOSAIC-R).                                           NFE = 80 C
  L / knob    k random images of one member (reference points).                        NFE = 80 k

Reward filter = a deployment-available proxy that is NOT the evaluation verifier: the GenEval LoRAs were trained on
the GenEval detector itself, so using it would be circular; we use ImageReward (text-image alignment + quality,
Xu et al. 2023) or PickScore, chosen on dev, z-scored per prompt over the union of both pools. Every choice
(shares a/b, m, reward, beta) is made on the dev split and reported on test; CIs = paired bootstrap over test
prompts (B = 1000) of the per-prompt Monte-Carlo means. Metrics: coverage@k (distinct correct modes, protocol v1),
grid accuracy (fraction of correct tiles), pass@k.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time

import numpy as np

from .. import modes as md
from ..analyze import load_quality, load_scores
from ..embed import load_emb
from ..io import load_prompts
from ..paths import RESULTS, ROOT
from .grid_eval import boot_ci
from .splits import split_ids

NPOOL = 32
CODE_FILES = ["mosaic/compose/reservoir.py", "mosaic/compose/grid_eval.py", "mosaic/compose/splits.py", "mosaic/modes.py"]


def code_sha():
    h = hashlib.sha256()
    for f in CODE_FILES:
        h.update(open(os.path.join(ROOT, "code", f), "rb").read())
    return h.hexdigest()[:16]


class PromptData:
    """Per prompt and member: correct (n,), mode label (n,; shared space), reward z (n,), unit DINOv2 (n, d)."""

    def __init__(self, members, ids, n, bench="geneval200"):
        meta = {p["id"]: p for p in load_prompts(bench)}
        sc = {m: load_scores("sd35m", m, bench, "geneval") for m in members}
        q = {m: load_quality("sd35m", m, bench) for m in members}
        e = {m: load_emb("sd35m", m, bench, "dinov2") for m in members}
        self.ids, self.n, self.members = [], n, members
        self.cor, self.lab, self.rew, self.emb = {}, {}, {}, {}
        for pid in ids:
            if not all((pid, j) in sc[m] and (pid, j) in q[m] and (pid, j) in e[m] for m in members for j in range(n[m])):
                continue
            self.ids.append(pid)
            lut = {}
            for m in members:
                ks = [md.geneval_mode_key(meta[pid], sc[m][(pid, j)]) for j in range(n[m])]
                self.lab.setdefault(m, []).append(np.array([-1 if k is None else lut.setdefault(k, len(lut)) for k in ks]))
                self.cor.setdefault(m, []).append(np.array([bool(sc[m][(pid, j)]["correct"]) for j in range(n[m])]))
                E = np.stack([e[m][(pid, j)] for j in range(n[m])]).astype(np.float64)
                self.emb.setdefault(m, []).append(E / np.linalg.norm(E, axis=1, keepdims=True))
            for r in ("imagereward", "pickscore"):
                allv = np.concatenate([[q[m][(pid, j)][r] for j in range(n[m])] for m in members])
                mu, sd = allv.mean(), allv.std() + 1e-8
                for m in members:
                    self.rew.setdefault((m, r), []).append((np.array([q[m][(pid, j)][r] for j in range(n[m])]) - mu) / sd)


def grid_metrics(labs, cors):
    labs = [l for l, c in zip(labs, cors) if c and l >= 0]
    return len(set(labs)), float(np.mean(cors)), float(any(cors))


def simulate(D: PromptData, pi, method, L, X, k, a, m=1, reward="imagereward", beta=0.0, R=300, seed=0):
    """Mean (coverage, grid accuracy, pass@k) over R Monte-Carlo grids for one prompt. Returns None if infeasible."""
    b = k - a
    nL, nB, nX = D.n[L], D.n["base"], D.n.get(X, 0)
    rng = np.random.default_rng(seed + 7919 * pi + 104729 * k + 13 * a + m)
    out = np.zeros(3)
    for _ in range(R):
        if method == "single":                          # k random images of member X
            if k > nX:
                return None
            idx = rng.permutation(nX)[:k]
            out += grid_metrics(D.lab[X][pi][idx], D.cor[X][pi][idx])
            continue
        if method == "mosaic":
            if a > nL or b > nB:
                return None
            iL, iB = rng.permutation(nL)[:a], rng.permutation(nB)[:b]
            out += grid_metrics(list(D.lab[L][pi][iL]) + list(D.lab["base"][pi][iB]),
                                list(D.cor[L][pi][iL]) + list(D.cor["base"][pi][iB]))
            continue
        if method == "mosaicR":
            if a > nL or b * m > nB:
                return None
            iL = rng.permutation(nL)[:a]
            cand = rng.permutation(nB)[: b * m].reshape(b, m) if b else np.zeros((0, m), int)
            chosen_E = [D.emb[L][pi][i] for i in iL]
            labs, cors = list(D.lab[L][pi][iL]), list(D.cor[L][pi][iL])
            for s in range(b):
                c = cand[s]
                score = D.rew[("base", reward)][pi][c].copy()
                if beta and chosen_E:
                    sim = np.stack([D.emb["base"][pi][c] @ e for e in chosen_E]).max(0)
                    score = score - beta * sim
                j = c[int(np.argmax(score))]
                chosen_E.append(D.emb["base"][pi][j]); labs.append(D.lab["base"][pi][j]); cors.append(D.cor["base"][pi][j])
            out += grid_metrics(labs, cors)
            continue
        if method == "bonL":                            # C = a + b m LoRA candidates over k slots, same filter
            C = a + b * m
            if C > nL:
                return None
            perm = rng.permutation(nL)[:C]
            per = [C // k + (1 if s < C % k else 0) for s in range(k)]
            chosen_E, labs, cors, p0 = [], [], [], 0
            for s in range(k):
                c = perm[p0:p0 + per[s]]; p0 += per[s]
                score = D.rew[(L, reward)][pi][c].copy()
                if beta and chosen_E:
                    score = score - beta * np.stack([D.emb[L][pi][c] @ e for e in chosen_E]).max(0)
                j = c[int(np.argmax(score))]
                chosen_E.append(D.emb[L][pi][j]); labs.append(D.lab[L][pi][j]); cors.append(D.cor[L][pi][j])
            out += grid_metrics(labs, cors)
            continue
        raise ValueError(method)
    return out / R


def table(D, cfg, L, k, R):
    """(P, 3) per-prompt means for one config, or None if infeasible for any prompt."""
    rows = []
    for pi in range(len(D.ids)):
        v = simulate(D, pi, cfg["method"], L, cfg.get("X"), k, cfg.get("a", 0), cfg.get("m", 1), cfg.get("reward", "imagereward"),
                     cfg.get("beta", 0.0), R)
        if v is None:
            return None
        rows.append(v)
    return np.stack(rows)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--L", required=True)
    ap.add_argument("--knob", default=None, help="reference knob member (n=16 E2 pool), e.g. 'geneval_nokl|a=0.5'")
    ap.add_argument("--ks", default="4,8,16")
    ap.add_argument("--R", type=int, default=300)
    ap.add_argument("--B", type=int, default=1000)
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    t0 = time.time()
    L = a.L
    knob = a.knob or f"{L}|a=0.5"
    S = split_ids()
    members = [L, "base"]
    n = {L: NPOOL, "base": NPOOL}
    D = {sp: PromptData(members, S[sp], n) for sp in ("dev", "test")}
    Dk = {sp: PromptData([L, "base", knob], S[sp], {L: 16, "base": 16, knob: 16}) for sp in ("dev", "test")}
    if not Dk["dev"].ids or not Dk["test"].ids:
        print(f"[reservoir] knob {knob} has no complete pool yet -> no knob reference / accuracy constraint", flush=True)
        Dk = None
    res = dict(L=L, knob=knob, n_pool=NPOOL, R=a.R, split={sp: len(D[sp].ids) for sp in D}, code_sha=code_sha(),
               modes_sha256=md.modes_hash(), command="python -m mosaic.compose.reservoir " + " ".join(argv or sys.argv[1:]),
               reward_note="filter reward = ImageReward or PickScore (chosen on dev); NOT the GenEval detector (evaluation verifier, "
                           "and the LoRAs' own training reward -> circular)", K={})
    for k in [int(x) for x in a.ks.split(",")]:
        cands = {}
        # MOSAIC and MOSAIC-R over shares a (LoRA images); BoN-L matched to each MOSAIC-R config
        for aa in range(0, k + 1):
            cands[f"mosaic|a={aa}"] = dict(method="mosaic", a=aa, fam="MOSAIC", nfe=80 * k)
            for m in (2, 4):
                for rw in ("imagereward", "pickscore"):
                    for beta in (0.0, 1.0, 3.0):
                        if aa == k:
                            continue
                        cands[f"mosaicR|a={aa},m={m},{rw},beta={beta}"] = dict(method="mosaicR", a=aa, m=m, reward=rw, beta=beta,
                                                                              fam=f"MOSAIC-R(m={m})", nfe=80 * (aa + (k - aa) * m))
        out = {}
        P = {}
        for name, cfg in cands.items():
            Td = table(D["dev"], cfg, L, k, max(50, a.R // 3))
            if Td is None:
                continue
            P[name] = Td
        # choose per family on dev (coverage), then the compute-matched BoN-L for the chosen MOSAIC-R config
        fams = {}
        for name, cfg in cands.items():
            if name in P:
                fams.setdefault(cfg["fam"], []).append(name)
        chosen = {f: max(ns, key=lambda x: P[x][:, 0].mean()) for f, ns in fams.items()}
        test_cfgs = dict(chosen)
        # accuracy-constrained choice: max dev coverage s.t. dev grid accuracy >= dev knob accuracy - 2 pts (lead's target:
        # MOSAIC's extra modes at the knob's grid accuracy)
        Tkd = table(Dk["dev"], dict(method="single", X=knob), L, k, max(50, a.R // 3)) if Dk else None
        thr = float(Tkd[:, 1].mean()) - 0.02 if Tkd is not None else None
        if thr is not None:
            for f, ns in fams.items():
                ok = [x for x in ns if P[x][:, 1].mean() >= thr]
                if ok:
                    test_cfgs[f + " [acc>=knob-2pt]"] = max(ok, key=lambda x: P[x][:, 0].mean())
        for f, name in list(test_cfgs.items()):
            cfg = cands[name]
            if cfg["method"] == "mosaicR":
                # BoN-L with the same filter family and NFE; reward/beta re-chosen on dev for BoN itself
                best, bv = None, -1
                for rw in ("imagereward", "pickscore"):
                    for beta in (0.0, 1.0, 3.0):
                        c2 = dict(method="bonL", a=cfg["a"], m=cfg["m"], reward=rw, beta=beta, fam=f"BoN-L@{f}", nfe=cfg["nfe"])
                        Td = table(D["dev"], c2, L, k, max(50, a.R // 3))
                        if Td is not None and Td[:, 0].mean() > bv:
                            best, bv = c2, Td[:, 0].mean()
                if best is not None:
                    nm = f"bonL|C={best['a'] + (k - best['a']) * best['m']},{best['reward']},beta={best['beta']}"
                    cands[nm] = best
                    test_cfgs[best["fam"]] = nm
        cands["L"] = dict(method="single", X=L, fam="L", nfe=80 * k)
        test_cfgs["L"] = "L"
        refs = {}
        for f, name in test_cfgs.items():
            cfg = cands[name]
            Tt = table(D["test"], cfg, L, k, a.R)
            if Tt is None:
                continue
            refs[f] = Tt
            out[f] = dict(choice=name, nfe_grid=cfg["nfe"], nfe_per_tile=cfg["nfe"] / k, coverage=boot_ci(Tt[:, 0], a.B),
                          grid_acc=boot_ci(Tt[:, 1], a.B), pass_k=boot_ci(Tt[:, 2], a.B))
        # Pareto curves (coverage vs grid accuracy): for every share a, the filter (reward, beta) is chosen on dev
        curves = {}
        for fam in ["MOSAIC", "MOSAIC-R(m=2)", "MOSAIC-R(m=4)"]:
            pts = []
            for aa in range(0, k + 1):
                ns = [nm for nm in fams.get(fam, []) if cands[nm]["a"] == aa]
                if not ns:
                    continue
                nm = max(ns, key=lambda x: P[x][:, 0].mean())
                Tt = table(D["test"], cands[nm], L, k, max(100, a.R // 3))
                if Tt is not None:
                    pts.append(dict(a=aa, choice=nm, nfe_grid=cands[nm]["nfe"], coverage=float(Tt[:, 0].mean()),
                                    grid_acc=float(Tt[:, 1].mean()), pass_k=float(Tt[:, 2].mean())))
            curves[fam] = pts
        # knob reference (n=16 pools; k <= 16)
        Tk = table(Dk["test"], dict(method="single", X=knob), L, k, a.R) if Dk else None
        if Tk is not None:
            out[f"knob {knob}"] = dict(choice=knob, nfe_grid=80 * k, nfe_per_tile=80, coverage=boot_ci(Tk[:, 0], a.B),
                                       grid_acc=boot_ci(Tk[:, 1], a.B), pass_k=boot_ci(Tk[:, 2], a.B))
        # paired differences on test (same prompts; MC means)
        diffs = {}
        if "MOSAIC" in refs:
            for f, Tt in refs.items():
                if f != "MOSAIC" and len(Tt) == len(refs["MOSAIC"]):
                    diffs[f"{f} - MOSAIC"] = dict(coverage=boot_ci(Tt[:, 0] - refs["MOSAIC"][:, 0], a.B), grid_acc=boot_ci(Tt[:, 1] - refs["MOSAIC"][:, 1], a.B))
        for f in list(refs):
            if f.startswith("BoN-L@"):
                g = f[len("BoN-L@"):]
                if g in refs:
                    diffs[f"{g} - {f}"] = dict(coverage=boot_ci(refs[g][:, 0] - refs[f][:, 0], a.B), grid_acc=boot_ci(refs[g][:, 1] - refs[f][:, 1], a.B))
        res["K"][str(k)] = dict(dev_knob_acc_threshold=thr, methods=out, paired_diffs=diffs, pareto_curves=curves)
        print(f"[reservoir] k={k}: " + "; ".join(f"{f}: cov {v['coverage']['mean']:.2f} acc {v['grid_acc']['mean']:.3f} NFE {v['nfe_grid']}" for f, v in out.items()), flush=True)
    out_dir = a.out or os.path.join(RESULTS, "compose", f"reservoir_{L}")
    os.makedirs(out_dir, exist_ok=True)
    res["seconds"] = time.time() - t0
    json.dump(res, open(os.path.join(out_dir, "summary.json"), "w"), indent=1)
    print(f"[reservoir] wrote {out_dir}/summary.json ({res['seconds']:.0f}s)")


if __name__ == "__main__":
    main()
