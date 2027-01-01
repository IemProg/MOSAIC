"""E7 evaluation (CPU), protocol pre-registered in results/e7/DECISION.md.

python3 code/scripts/e7_eval.py --anchors base,corridor --seeds 0,1,2 --epoch 100 [--judge geneval|softtifa]
Families on the WS-C GenEval150 split (dev 50 / test 100), U-statistic grids over disjoint paired pools (n = 16):
  L, B, best single (any one no-KL E2 member, L or B), MOSAIC {L,B}, MOSAIC+C {L,B,C}, C, {L,C}
Operating point: dev argmax coverage@k s.t. dev grid accuracy >= t (t = unconstrained or t_L = dev grid accuracy of L);
test values with paired bootstrap CIs (B = 1000). Seeds: each seed's C gives its own families; the seed-averaged per-prompt
test values are compared. Writes results/e7/eval_<judge>_ep<E>.{json,md}.
"""
import argparse
import datetime
import hashlib
import json
import os
import subprocess
import sys

import numpy as np

R = os.environ.get("MOSAIC_ROOT", os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
sys.path.insert(0, f"{R}/code")
from mosaic.compose import grid_eval  # noqa: E402
from mosaic.compose.grid_eval import Pools, boot_ci  # noqa: E402
from mosaic.compose.splits import split_ids  # noqa: E402
from mosaic.io import read_jsonl  # noqa: E402
from mosaic.modes import modes_hash  # noqa: E402
from mosaic.tags import member_tag  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--anchors", default="base,corridor")
ap.add_argument("--seeds", default="0,1,2")
ap.add_argument("--epoch", type=int, default=100)
ap.add_argument("--judge", default="geneval", choices=["geneval", "softtifa"])
ap.add_argument("--ks", default="4,8,16")
ap.add_argument("--L", default="geneval_nokl")
ap.add_argument("--B", type=int, default=1000)
a = ap.parse_args()
L = a.L
ks = [int(k) for k in a.ks.split(",")]

if a.judge == "softtifa":   # Soft-TIFA correctness, detector boxes/colours for the v1 mode keys (choices re-made)
    orig = grid_eval.load_scores

    def _ls(family, member, bench, score, tag=""):
        g = orig(family, member, bench, "geneval", tag)
        p = f"{R}/results/metrics/verifier/scores/{family}/{member_tag(member)}/{bench}/scores_softtifa_qwen3vl.jsonl"
        st = {(r["id"], r["j"]): bool(r["correct"]) for r in read_jsonl(p)} if os.path.exists(p) else {}
        return {k: dict(v, correct=st[k]) for k, v in g.items() if k in st}

    grid_eval.load_scores = _ls

cm = os.path.join(R, "code", "scripts", "corridor_members.py")
e2 = []
for g in ("p0", "p1"):
    e2 += subprocess.run([sys.executable, cm, "--sharp", L, "--w_rlg", "1.4", "--group", g], capture_output=True, text=True).stdout.strip().split(";")
Cs = {(an, s): f"e7{an}s{s}ep{a.epoch}" for an in a.anchors.split(",") for s in a.seeds.split(",")}
S = split_ids()
cand = [L, "base"] + [m for m in dict.fromkeys(e2) if m and m not in (L, "base")] + list(Cs.values())
P = Pools(cand, S["all"], bench="geneval200", n=16)
avail = set(P.members)
print("members with complete pools:", len(avail), "missing:", {m: v for m, v in P.missing.items() if v})
ids = P.ids
dev = np.array([i in set(S["dev"]) for i in ids])
test = ~dev
acc1 = {m: P.cor[m].mean(1) for m in P.members}


def tables(ms, k):
    C, buds = P.grid_table(ms, k, "cov")
    A = np.stack([sum(b * acc1[m] for m, b in zip(ms, bud)) / k for bud in buds], 1)
    return C, A, buds


def choose(ms_list, k, t):
    """best (family member set, budget) over a list of member sets: dev argmax coverage s.t. dev accuracy >= t."""
    best = None
    for ms in ms_list:
        C, A, buds = tables(ms, k)
        ok = A[dev].mean(0) >= t - 1e-12
        if not ok.any():
            continue
        cd = np.where(ok, C[dev].mean(0), -np.inf)
        j = int(np.argmax(cd))
        if best is None or cd[j] > best[0]:
            best = (cd[j], ms, buds[j], C[:, j], A[:, j])
    return best


singles = [[m] for m in P.members if m not in Cs.values()]
out = dict(exp="e7", judge=a.judge, epoch=a.epoch, L=L, n_dev=int(dev.sum()), n_test=int(test.sum()),
           modes_yaml_sha256=modes_hash(), created=datetime.datetime.now().isoformat(timespec="seconds"),
           command=" ".join(["python3"] + sys.argv), missing={m: v for m, v in P.missing.items() if v}, results={})
out["code_sha"] = {f: hashlib.sha256(open(os.path.join(R, f), "rb").read()).hexdigest()[:16]
                   for f in ("code/scripts/e7_eval.py", "code/mosaic/compose/grid_eval.py", "code/mosaic/modes.py")}
tL = float(acc1[L][dev].mean())
out["t_L"] = tL
lines = [f"# E7 evaluation ({a.judge}, epoch {a.epoch}) — test prompts {int(test.sum())}, choices on dev {int(dev.sum())}",
         "", f"`{out['command']}`; t_L = dev grid accuracy of L = {tL:.3f}; modes v1 sha {out['modes_yaml_sha256'][:12]}", ""]
for k in ks:
    for tname, t in (("unconstrained", 0.0), ("t_L", tL)):
        res = {}

        def rec(name, b):
            if b is None:
                return None
            res[name] = dict(members=list(b[1]), budget=list(map(int, b[2])), cov=float(b[3][test].mean()),
                             acc=float(b[4][test].mean()), cov_ci=boot_ci(b[3][test], a.B), _pp=b[3][test])
            return b

        rec("L", choose([[L]], k, t))
        rec("best_single", choose(singles, k, t))
        mos = rec("MOSAIC", choose([[L, "base"]], k, t))
        for an in a.anchors.split(","):
            per_seed_plus, per_seed_c = [], []
            for s in a.seeds.split(","):
                c = Cs[(an, s)]
                if c not in avail:
                    continue
                bp = rec(f"MOSAIC+C[{an},s{s}]", choose([[L, "base", c]], k, t))
                rec(f"C[{an},s{s}]", choose([[c]], k, t))
                rec(f"LC[{an},s{s}]", choose([[L, c]], k, t))
                if bp is not None:
                    per_seed_plus.append(bp[3][test])
            if per_seed_plus and mos is not None:
                avgp = np.mean(per_seed_plus, 0)
                d = avgp - mos[3][test]
                res[f"MOSAIC+C[{an}] - MOSAIC (seed mean)"] = dict(diff=boot_ci(d, a.B), n_seeds=len(per_seed_plus),
                                                                    per_seed=[float((x - mos[3][test]).mean()) for x in per_seed_plus])
        for v in res.values():
            v.pop("_pp", None)
        out["results"][f"k{k}_{tname}"] = res
        lines += [f"## k = {k}, {tname}", "", "| family | budget | test cov@k [CI] | test grid acc |", "|---|---|---|---|"]
        for nm, v in res.items():
            if "cov" in v:
                lines.append(f"| {nm} | {dict(zip(v['members'], v['budget']))} | {v['cov']:.3f} [{v['cov_ci']['lo']:.3f}, {v['cov_ci']['hi']:.3f}] | {100 * v['acc']:.1f} |")
        for nm, v in res.items():
            if "diff" in v:
                lines.append(f"- **{nm}**: {v['diff']['mean']:+.3f} [{v['diff']['lo']:+.3f}, {v['diff']['hi']:+.3f}] "
                             f"({v['n_seeds']} seeds; per seed {', '.join(f'{x:+.3f}' for x in v['per_seed'])})")
        lines.append("")
base = f"{R}/results/e7/eval_{a.judge}_ep{a.epoch}"
json.dump(out, open(base + ".json", "w"), indent=1)
open(base + ".md", "w").write("\n".join(lines) + "\n")
print("\n".join(lines))
