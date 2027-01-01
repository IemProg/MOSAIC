"""E6 3-seed aggregation (lead 2026-10-26): kill rule on the seed mean with a paired-prompt bootstrap CI.

python3 code/scripts/e6_aggregate.py --variant A --epoch 150 --n 8 [--kill]
Reads results/e6/summary[_<prefix>]_ep<E>_n<n>.json of the three seeds (A: e6ep, e6s1ep, e6s2ep; B: e6acc, e6accs1,
e6accs2), averages trained per-prompt pass@k / coverage@k over the available seeds (the post-hoc arm and the released
LoRA are seed-free), bootstraps prompts (B = 1000), and reports mean +- sd over seeds and per-seed values.
Kill rule (DECISION.md) applied to the seed mean: d_cov@8 >= 3 pts (= 0.24 modes), d_pass@1(a=0.5) >= -2 pts,
pass@1(trained a=1) >= pass@1(released) - 2 pts. Writes results/e6/agg_<variant>_ep<E>_n<n>.{json,md}.
"""
import argparse
import datetime
import json
import os
import sys

import numpy as np

R = os.environ.get("MOSAIC_ROOT", os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
ap = argparse.ArgumentParser()
ap.add_argument("--variant", choices=["A", "B"], required=True)
ap.add_argument("--epoch", type=int, required=True)
ap.add_argument("--n", type=int, default=8)
ap.add_argument("--kill", action="store_true")
ap.add_argument("--B", type=int, default=1000)
ap.add_argument("--dir", default=f"{R}/results/e6")
a = ap.parse_args()
prefixes = ["e6ep", "e6s1ep", "e6s2ep"] if a.variant == "A" else ["e6acc", "e6accs1", "e6accs2"]
S = {}
for p in prefixes:
    f = f"{a.dir}/summary{'' if p == 'e6ep' else '_' + p}_ep{a.epoch}_n{a.n}.json"
    if os.path.exists(f):
        S[p] = json.load(open(f))
if not S:
    sys.exit("no per-seed summaries found")
first = next(iter(S.values()))
ids = first["per_prompt"]["ids"]
ks = first["ks"]
alphas = first["alphas"]
for p, s in S.items():
    assert s["per_prompt"]["ids"] == ids, f"{p}: different prompt set"
rng = np.random.default_rng(0)
bi = rng.integers(0, len(ids), size=(a.B, len(ids)))


def ci(x):
    b = np.asarray(x)[bi].mean(1)
    return [float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))]


def arr(s, m, k, what):
    return np.array(s["per_prompt"]["values"][m][str(k)][what])


out = dict(variant=a.variant, epoch=a.epoch, n=a.n, seeds=list(S), created=datetime.datetime.now().isoformat(timespec="seconds"),
           command=" ".join(["python3"] + sys.argv), members={}, diffs={})
for al in alphas:
    t, ph = f"trained_a{al}", f"posthoc_a{al}"
    for k in ks:
        if not all(t in s["per_prompt"]["values"] for s in S.values()):
            continue
        for what in ("pass", "cov"):
            per_seed = [float(arr(s, t, k, what).mean()) for s in S.values()]
            mean_pp = np.mean([arr(s, t, k, what) for s in S.values()], 0)
            out["members"].setdefault(t, {}).setdefault(str(k), {})[what] = dict(
                mean=float(mean_pp.mean()), sd_seeds=float(np.std(per_seed, ddof=1)) if len(per_seed) > 1 else None,
                per_seed=per_seed, ci=ci(mean_pp))
            if ph in first["per_prompt"]["values"]:
                d = mean_pp - arr(first, ph, k, what)
                dd = [float((arr(s, t, k, what) - arr(first, ph, k, what)).mean()) for s in S.values()]
                out["diffs"].setdefault(f"a{al}", {}).setdefault(str(k), {})[what] = dict(
                    mean=float(d.mean()), ci=ci(d), per_seed=dd, sd_seeds=float(np.std(dd, ddof=1)) if len(dd) > 1 else None)
for m in ("L", "B") + tuple(f"posthoc_a{al}" for al in alphas):
    if m in first["per_prompt"]["values"]:
        out["members"][m] = {str(k): {w: dict(mean=float(arr(first, m, k, w).mean()), ci=ci(arr(first, m, k, w))) for w in ("pass", "cov")} for k in ks}
if a.kill:
    try:
        d8 = out["diffs"]["a0.5"]["8"]["cov"]
        dp = out["diffs"]["a0.5"]["1"]["pass"]
        t1 = np.mean([arr(s, "trained_a1.0", 1, "pass") for s in S.values()], 0)
        L1 = arr(first, "L", 1, "pass")
        c1 = d8["mean"] / 8 * 100 >= 3.0
        c2 = 100 * dp["mean"] >= -2.0
        c3 = 100 * (t1.mean() - L1.mean()) >= -2.0
        verdict = "KEEP" if (c1 and c2 and c3) else "KILL"
        reason = (f"{len(S)} seed(s); cov@8 trained-posthoc a=0.5 = {d8['mean']:+.3f} modes = {d8['mean'] / 8 * 100:+.2f} pts "
                  f"[95% CI {d8['ci'][0]:+.3f}, {d8['ci'][1]:+.3f}; per seed {', '.join(f'{x:+.3f}' for x in d8['per_seed'])}] (>= 3 pts: {c1}); "
                  f"d pass@1 a=0.5 = {100 * dp['mean']:+.1f} pts (>= -2: {c2}); pass@1 a=1 trained {100 * t1.mean():.1f} vs released "
                  f"{100 * L1.mean():.1f} (>= -2: {c3})")
    except KeyError as ex:
        verdict, reason = "UNDECIDED", f"missing pools: {ex}"
    out["kill"] = dict(verdict=verdict, reason=reason)
    print("KILL RULE (seed mean):", verdict, "|", reason)
base = f"{a.dir}/agg_{a.variant}_ep{a.epoch}_n{a.n}"
json.dump(out, open(base + ".json", "w"), indent=1)
L = [f"# E6 run {a.variant}, epoch {a.epoch}, n = {a.n}: mean over seeds {list(S)}", "", f"`{out['command']}` ({out['created']})", "",
     "| member | k | pass@k mean (sd seeds) [CI] | cov@k mean (sd seeds) [CI] |", "|---|---|---|---|"]
for m, dd in out["members"].items():
    for k, d in dd.items():
        f = lambda x, sc: f"{sc * x['mean']:.2f}" + (f" ({sc * x['sd_seeds']:.2f})" if x.get("sd_seeds") is not None else "") + f" [{sc * x['ci'][0]:.2f}, {sc * x['ci'][1]:.2f}]"
        L.append(f"| {m} | {k} | {f(d['pass'], 100)} | {f(d['cov'], 1)} |")
if "kill" in out:
    L += ["", f"**Kill rule (seed mean): {out['kill']['verdict']}** — {out['kill']['reason']}"]
open(base + ".md", "w").write("\n".join(L) + "\n")
print("wrote", base + ".{json,md}")
