"""E2 corridor frontier + three-member grids (CPU).

python scripts/e2_frontier.py --bench geneval200 --L geneval_nokl --score geneval [--members "<spec;spec;...>"] [--n 16]
Default members: scripts/corridor_members.py --group p0 (+ any p1 member that has scores).

For every member m (and the endpoints L, B), on the paired seeds j < n:
  * pass@k and correct-mode coverage@k (frozen protocol v1; mode labels pooled over the correct images of ALL
    members of the prompt, so every member is measured against the same mode set);
  * dominance: fraction of prompts where m beats BOTH endpoints (coverage@k and pass@k, per-prompt unbiased);
  * three-member grid {L, B, m}: best integer shares (in-sample) and held-out shares (50 halvings) for
    coverage@k and pass@k, vs the best 2-member split {L, B}.
Writes results/e2/<bench>__<L>/frontier.json and frontier.md.
"""
import argparse
import json
import os
import subprocess
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from mosaic import modes as md  # noqa: E402
from mosaic import passk as pk  # noqa: E402
from mosaic.analyze import load_scores  # noqa: E402
from mosaic.embed import load_emb  # noqa: E402
from mosaic.io import load_prompts  # noqa: E402
from mosaic.paths import RESULTS  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--bench", required=True)
ap.add_argument("--L", required=True)
ap.add_argument("--B", default="base")
ap.add_argument("--score", required=True, choices=["geneval", "ocr"])
ap.add_argument("--members", default=None)
ap.add_argument("--n", type=int, default=16)
ap.add_argument("--ks", default="1,2,4,8,16")
ap.add_argument("--out", default=None)
ap.add_argument("--n_rep", type=int, default=50)
args = ap.parse_args()
HERE = os.path.dirname(os.path.abspath(__file__))
if args.members:
    members = [m for m in args.members.split(";") if m]
else:
    w = "1.4" if args.score == "geneval" else "2.8"
    members = []
    for g in ("p0", "p1"):
        members += subprocess.run([sys.executable, os.path.join(HERE, "corridor_members.py"), "--sharp", args.L, "--w_rlg", w,
                                   "--group", g], capture_output=True, text=True).stdout.strip().split(";")
n = args.n
K = [int(k) for k in args.ks.split(",") if int(k) <= n]
meta = {p["id"]: p for p in load_prompts(args.bench)}
tau = md.load_tau(args.bench)
allm = [args.L, args.B] + [m for m in members if m not in (args.L, args.B)]
sc = {m: load_scores("sd35m", m, args.bench, args.score) for m in allm}
allm = [m for m in allm if sc[m]]
ids = sorted(pid for pid in meta if all(all((pid, j) in sc[m] for j in range(n)) for m in allm))
print(f"[e2] {len(allm)} members with scores, {len(ids)} complete prompts, n={n}, tau={tau}", flush=True)
emb = {m: load_emb("sd35m", m, args.bench) for m in allm} if args.score == "ocr" else None
if emb is not None and any(e is None for e in emb.values()):
    print("[e2] missing embeddings -> OCR modes without the DINOv2 term", flush=True)
    emb = None
cor = {m: np.array([[bool(sc[m][(pid, j)]["correct"]) for j in range(n)] for pid in ids]) for m in allm}
cnt = {}   # m -> list over prompts of mode-count vectors (shared label space per prompt)
for m in allm:
    cnt[m] = []
for pi, pid in enumerate(ids):
    if args.score == "geneval":
        keys = {m: [md.geneval_mode_key(meta[pid], sc[m][(pid, j)]) for j in range(n)] for m in allm}
        E = None
    else:
        keys = {m: [md.ocr_mode_key(sc[m][(pid, j)]) for j in range(n)] for m in allm}
        E = {m: np.stack([emb[m][(pid, j)] for j in range(n)]) for m in allm} if emb is not None else None
    lab = md.mode_labels(keys, E, tau)
    M = int(max(l.max(initial=-1) for l in lab.values()) + 1)
    for m in allm:
        l = lab[m]
        cnt[m].append(np.bincount(l[l >= 0], minlength=M)[:M] if M else np.zeros(0, int))


def cov_table(ms, k):
    """(P, compositions) coverage of grids with budgets over members ms; returns (T, budgets)."""
    buds = list(pk.compositions(k, len(ms)))
    T = np.zeros((len(ids), len(buds)))
    for pi in range(len(ids)):
        F = [np.stack([pk.fail_all(n, cnt[m][pi], b) for m in ms]) if len(cnt[m][pi]) else None for b in range(k + 1)]
        for bi, bud in enumerate(buds):
            if not len(cnt[ms[0]][pi]):
                continue
            f = np.ones(len(cnt[ms[0]][pi]))
            for mi, b in enumerate(bud):
                f = f * F[b][mi]
            T[pi, bi] = (1 - f).sum()
    return T, buds


def pass_table(ms, k):
    buds = list(pk.compositions(k, len(ms)))
    T = np.stack([pk.portfolio_pass_multi([n] * len(ms), [cor[m].sum(1) for m in ms], bud) for bud in buds], 1)
    return T, buds


def heldout(T, rng):
    P = T.shape[0]
    vals = []
    for _ in range(args.n_rep):
        perm = rng.permutation(P)
        s, e = perm[: P // 2], perm[P // 2:]
        vals.append(T[e, int(np.argmax(T[s].mean(0)))].mean())
    return float(np.mean(vals))


res = dict(bench=args.bench, L=args.L, B=args.B, n=n, P=len(ids), tau=tau, modes_sha256=md.modes_hash(), K=K, members={})
rng = np.random.default_rng(0)
base2 = {}
for k in K:
    for kind, tf in (("cov", cov_table), ("pass", pass_table)):
        T2, b2 = tf([args.L, args.B], k)
        base2[(kind, k)] = dict(best=float(T2.mean(0).max()), heldout=heldout(T2, rng), bud=b2[int(np.argmax(T2.mean(0)))])
for m in allm:
    r = {}
    for k in K:
        row = {}
        for kind, tf in (("cov", cov_table), ("pass", pass_table)):
            T1, _ = tf([m], k)
            TL, _ = tf([args.L], k)
            TB, _ = tf([args.B], k)
            v = T1[:, 0]
            row[kind] = float(v.mean())
            row[kind + "_beats_both"] = float(np.mean((v > TL[:, 0] + 1e-9) & (v > TB[:, 0] + 1e-9)))
            if m not in (args.L, args.B):
                T3, b3 = tf([args.L, args.B, m], k)
                row[kind + "_3grid_best"] = float(T3.mean(0).max())
                row[kind + "_3grid_bud"] = list(b3[int(np.argmax(T3.mean(0)))])
                row[kind + "_3grid_heldout"] = heldout(T3, rng)
                row[kind + "_3grid_gain_vs_2"] = row[kind + "_3grid_heldout"] - base2[(kind, k)]["heldout"]
        r[k] = row
    res["members"][m] = r
res["two_member"] = {f"{kind}@{k}": v for (kind, k), v in base2.items()}
out = args.out or os.path.join(RESULTS, "e2", f"{args.bench}__{args.L}")
os.makedirs(out, exist_ok=True)
json.dump(res, open(os.path.join(out, "frontier.json"), "w"), indent=1)
L = [f"# E2 frontier: {args.bench}, L = {args.L}, B = {args.B} (P = {len(ids)}, n = {n}, modes v1 pooled over all members, tau {tau})", ""]
for k in K:
    t2c, t2p = base2[("cov", k)], base2[("pass", k)]
    L += [f"## k = {k}  (2-member split L/B: coverage held-out {t2c['heldout']:.2f} (in-sample {t2c['best']:.2f}, shares {t2c['bud']}); "
          f"pass held-out {t2p['heldout']:.3f})", "",
          "| member | pass@k | cov@k | % prompts beating both (cov / pass) | 3-grid {L,B,m} cov held-out (shares) | gain vs 2-split | 3-grid pass held-out |",
          "|---|---|---|---|---|---|---|"]
    for m in allm:
        x = res["members"][m][k]
        if "cov_3grid_heldout" in x:
            L.append(f"| {m} | {x['pass']:.3f} | {x['cov']:.2f} | {100 * x['cov_beats_both']:.0f} / {100 * x['pass_beats_both']:.0f} | "
                     f"{x['cov_3grid_heldout']:.2f} {tuple(x['cov_3grid_bud'])} | {x['cov_3grid_gain_vs_2']:+.2f} | {x['pass_3grid_heldout']:.3f} |")
        else:
            L.append(f"| **{m}** | {x['pass']:.3f} | {x['cov']:.2f} | - | - | - | - |")
    L.append("")
open(os.path.join(out, "frontier.md"), "w").write("\n".join(L) + "\n")
print("\n".join(L[:30]))
