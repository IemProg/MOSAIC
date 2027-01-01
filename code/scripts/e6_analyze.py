"""E6 analysis: trained vs post-hoc LoRA scale alpha on the 100 E6 held-out GenEval150 prompts (CPU).

python3 code/scripts/e6_analyze.py --epoch 150 --n 8 --alphas 0.5,1.0 --kill     # Nov 1 kill check (Q4)
python3 code/scripts/e6_analyze.py --epoch 300 --n 16                             # full table + frontier
Members (paired seeds image_seed(id, j), 512 px, 40 steps, CFG 4.5; images j < n only):
  trained   e6ep<E>|a=x        results/sd35m/<tag>/geneval150_e6eval100[__tag]/scores_geneval.jsonl
  post-hoc  geneval_kl|a=x     same bench dir if sampled there, else the E2 pool (geneval200 dir, n=16)
  L         geneval_kl         pilot pool (geneval200, n=32);   B base (pilot, n=32)
Correct = official GenEval binary; modes = protocol v1 nobg (mosaic.modes.geneval_mode_key; discrete keys,
so pooling over members only renumbers modes). pass@k, coverage@k unbiased from n images. CIs: paired percentile
bootstrap over prompts, B = 1000. MOSAIC = held-out B/L split (mosaic.coverage.heldout_from_table, 50 halvings).
Kill rule (PLAN.md §5, pre-registered in results/e6/DECISION.md before any E6 number was read):
  KEEP iff  [cov@8(trained a=0.5) - cov@8(post-hoc a=0.5)] >= 3 points, points = coverage@8 / 8 x 100
            AND pass@1(trained a=0.5) >= pass@1(post-hoc a=0.5) - 2 pts   ("matched pass@1 (+-2)")
            AND pass@1(trained a=1)   >= pass@1(released KL LoRA) - 2 pts
"""
import argparse
import datetime
import hashlib
import json
import os
import sys

import numpy as np

R = os.environ.get("MOSAIC_ROOT", os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
sys.path.insert(0, f"{R}/code")
from mosaic.coverage import coverage_at_k, coverage_table, heldout_from_table  # noqa: E402
from mosaic.io import read_jsonl  # noqa: E402
from mosaic.modes import geneval_mode_key, modes_hash  # noqa: E402
from mosaic.passk import pass_at_k, portfolio_pass  # noqa: E402
from mosaic.tags import member_tag  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--epoch", type=int, required=True)
ap.add_argument("--n", type=int, default=8)
ap.add_argument("--alphas", default="0.25,0.5,0.75,1.0")
ap.add_argument("--bench", default=f"{R}/results/e6/geneval150_e6eval100.jsonl")
ap.add_argument("--tag", default="")
ap.add_argument("--prefix", default="e6ep", help="trained sharpener prefix (e6ep primary, e6acc variant)")
ap.add_argument("--kill", action="store_true", help="evaluate the pre-registered kill rule and write DECISION.md")
ap.add_argument("--out", default=f"{R}/results/e6")
ap.add_argument("--B", type=int, default=1000)
a = ap.parse_args()

prompts = read_jsonl(a.bench)
meta = {p["id"]: p for p in prompts}
ids = [p["id"] for p in prompts]
bench = os.path.basename(a.bench).replace(".jsonl", "") + (f"__{a.tag}" if a.tag else "")
alphas = [float(x) for x in a.alphas.split(",")]


def load(spec, benches):
    """-> {id: (correct[n], keys[n])} using the first bench dir that has all n images for every prompt."""
    for b in benches:
        p = f"{R}/results/sd35m/{member_tag(spec)}/{b}/scores_geneval.jsonl"
        if not os.path.exists(p):
            continue
        rows = {}
        for r in read_jsonl(p):
            if r["id"] in meta and r["j"] < a.n:
                rows[(r["id"], r["j"])] = r
        if all((i, j) in rows for i in ids for j in range(a.n)):
            out = {}
            for i in ids:
                rr = [rows[(i, j)] for j in range(a.n)]
                out[i] = (np.array([r["correct"] for r in rr], bool), [geneval_mode_key(meta[i], r) for r in rr])
            return out, p
    return None, None


members = {}
sources = {}
for al in alphas:
    t = f"{a.prefix}{a.epoch}" if al == 1.0 else f"{a.prefix}{a.epoch}|a={al}"
    members[f"trained_a{al}"], sources[f"trained_a{al}"] = load(t, [bench])
    ph = "geneval_kl" if al == 1.0 else f"geneval_kl|a={al}"
    members[f"posthoc_a{al}"], sources[f"posthoc_a{al}"] = load(ph, [bench, "geneval200"])
members["L"], sources["L"] = load("geneval_kl", ["geneval200", bench])
members["B"], sources["B"] = load("base", ["geneval200", bench])
missing = [m for m, v in members.items() if v is None]
if missing:
    print("missing complete pools (n=%d) for: %s" % (a.n, missing))
    members = {m: v for m, v in members.items() if v is not None}

# per-prompt mode counts on a shared key space
ks = [k for k in (1, 4, 8, 16) if k <= a.n]
per = {m: {k: {"pass": [], "cov": []} for k in ks} for m in members}
counts = {}
for i in ids:
    lut = {}
    for m, d in members.items():
        cor, keys = d[i]
        for c, kk in zip(cor, keys):
            if c and kk is not None:
                lut.setdefault(kk, len(lut))
    for m, d in members.items():
        cor, keys = d[i]
        cnt = np.zeros(len(lut), int)
        for c, kk in zip(cor, keys):
            if c and kk is not None:
                cnt[lut[kk]] += 1
        counts[(m, i)] = cnt
        for k in ks:
            per[m][k]["pass"].append(float(pass_at_k(a.n, int(cor.sum()), k)))
            per[m][k]["cov"].append(coverage_at_k(a.n, cnt, k))
per = {m: {k: {s: np.array(v) for s, v in d.items()} for k, d in dd.items()} for m, dd in per.items()}
rng = np.random.default_rng(0)
boot_idx = rng.integers(0, len(ids), size=(a.B, len(ids)))


def ci(x):
    b = x[boot_idx].mean(1)
    return [float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))]


summary = dict(exp="e6", prefix=a.prefix, epoch=a.epoch, n=a.n, n_prompts=len(ids), bench=bench, alphas=alphas, ks=ks,
               modes_yaml_sha256=modes_hash(), sources=sources, missing=missing, members={}, diffs={},
               created=datetime.datetime.now().isoformat(timespec="seconds"),
               command=" ".join(["python3"] + sys.argv))
files = [__file__, f"{R}/code/mosaic/modes.py", f"{R}/code/mosaic/coverage.py", f"{R}/code/mosaic/passk.py"]
summary["code_sha"] = {os.path.relpath(f, R): hashlib.sha256(open(f, "rb").read()).hexdigest()[:16] for f in files}
for m in per:
    summary["members"][m] = {str(k): dict(pass_at_k=float(per[m][k]["pass"].mean()), pass_ci=ci(per[m][k]["pass"]),
                                          coverage=float(per[m][k]["cov"].mean()), coverage_ci=ci(per[m][k]["cov"]))
                             for k in ks}
for al in alphas:
    t, p = f"trained_a{al}", f"posthoc_a{al}"
    if t in per and p in per:
        summary["diffs"][f"a{al}"] = {str(k): dict(
            d_pass=float((per[t][k]["pass"] - per[p][k]["pass"]).mean()), d_pass_ci=ci(per[t][k]["pass"] - per[p][k]["pass"]),
            d_cov=float((per[t][k]["cov"] - per[p][k]["cov"]).mean()), d_cov_ci=ci(per[t][k]["cov"] - per[p][k]["cov"]),
            d_cov_points=float((per[t][k]["cov"] - per[p][k]["cov"]).mean() / k * 100)) for k in ks}

# frontier with MOSAIC (held-out B/L split; needs n_B, n_L >= k) and the held-out best alpha of each corridor
front = {}
for k in ks[1:]:
    pts = {m: (float(per[m][k]["pass"].mean()), float(per[m][k]["cov"].mean())) for m in per}
    if "B" in members and "L" in members:
        prm = [dict(nS=a.n, nC=a.n, cntS=counts[("L", i)], cntC=counts[("B", i)]) for i in ids]
        Tc = coverage_table(prm, k)
        Tp = np.array([[portfolio_pass(a.n, int(members["L"][i][0].sum()), s, a.n, int(members["B"][i][0].sum()), k - s)
                        for s in range(k + 1)] for i in ids])
        hc, hp = heldout_from_table(Tc), heldout_from_table(Tp)
        pts["MOSAIC_heldout"] = (hp["value"], hc["value"])
    for arm in ("trained", "posthoc"):
        cols = [m for m in per if m.startswith(arm)]
        if cols:
            T = np.stack([per[m][k]["cov"] for m in cols], 1)
            rs = []
            for _ in range(50):
                perm = rng.permutation(len(ids))
                s_, e_ = perm[: len(ids) // 2], perm[len(ids) // 2:]
                j = int(np.argmax(T[s_].mean(0)))
                rs.append((per[cols[j]][k]["pass"][e_].mean(), T[e_, j].mean()))
            pts[f"{arm}_best_alpha_heldout"] = tuple(float(x) for x in np.mean(rs, 0))
    dom = {m: not any(q[0] >= v[0] and q[1] >= v[1] and q != v for q in pts.values()) for m, v in pts.items()}
    front[str(k)] = dict(points=pts, on_frontier=dom)
summary["frontier"] = front
summary["per_prompt"] = dict(ids=ids, values={m: {str(k): {"pass": per[m][k]["pass"].round(6).tolist(),
                                                           "cov": per[m][k]["cov"].round(6).tolist()} for k in ks} for m in per})

# portfolios over alpha members (lead 2026-10-26): grid accuracy (expected fraction of correct images in the k-grid)
# vs correct-mode coverage@k for every integer budget split over the members of an arm; Pareto front in-sample and the
# held-out "max coverage s.t. accuracy >= tau" (composition chosen on half the prompts, evaluated on the other half)
from mosaic.passk import compositions  # noqa: E402
from mosaic.coverage import portfolio_coverage  # noqa: E402
TAUS = [0.80, 0.85, 0.90, 0.92, 0.94, 0.96]
arms = {"trained": [f"trained_a{al}" for al in alphas], "posthoc": [f"posthoc_a{al}" for al in alphas]}
arms["trained+B"], arms["posthoc+B"] = arms["trained"] + ["B"], arms["posthoc"] + ["B"]
portf = {}
for arm, mem in arms.items():
    if any(m not in members for m in mem):
        continue
    acc1 = np.array([[members[m][i][0].mean() for m in mem] for i in ids])        # (P, M)
    for k in ks[1:]:
        comps = [c for c in compositions(k, len(mem)) if max(c) <= a.n]
        ACC = np.stack([acc1 @ np.array(c) / k for c in comps], 1)              # (P, C)
        COV = np.array([[portfolio_coverage([a.n] * len(mem), [counts[(m, i)] for m in mem], c) for c in comps] for i in ids])
        A_, C_ = ACC.mean(0), COV.mean(0)
        pareto = [j for j in range(len(comps)) if not np.any((A_ >= A_[j]) & (C_ >= C_[j]) & ((A_ > A_[j]) | (C_ > C_[j])))]
        pareto.sort(key=lambda j: A_[j])
        held = {}
        for tau in TAUS:
            vals = []
            for _ in range(50):
                perm = rng.permutation(len(ids))
                s_, e_ = perm[: len(ids) // 2], perm[len(ids) // 2:]
                ok = np.where(ACC[s_].mean(0) >= tau)[0]
                if len(ok) == 0:
                    continue
                j = ok[np.argmax(COV[s_][:, ok].mean(0))]
                vals.append((ACC[e_, j].mean(), COV[e_, j].mean(), comps[j]))
            if vals:
                held[str(tau)] = dict(accuracy=float(np.mean([v[0] for v in vals])), coverage=float(np.mean([v[1] for v in vals])),
                                      feasible_frac=len(vals) / 50, modal_budget=list(max(set(v[2] for v in vals), key=[v[2] for v in vals].count)))
        portf.setdefault(arm, {})[str(k)] = dict(members=mem, pareto=[dict(budget=list(comps[j]), accuracy=float(A_[j]), coverage=float(C_[j])) for j in pareto],
                                                 heldout_max_cov_at_acc=held)
summary["portfolios"] = portf

# kill rule
if a.kill:
    d = summary["diffs"].get("a0.5", {}).get("8")
    t1, L1 = summary["members"].get("trained_a1.0", {}).get("1"), summary["members"].get("L", {}).get("1")
    p05 = summary["members"].get("posthoc_a0.5", {}).get("1")
    t05 = summary["members"].get("trained_a0.5", {}).get("1")
    if d is None or t1 is None or L1 is None or p05 is None or t05 is None:
        verdict, why = "UNDECIDED", f"missing pools: {missing}"
    else:
        c1 = d["d_cov_points"] >= 3.0
        c2 = 100 * (t05["pass_at_k"] - p05["pass_at_k"]) >= -2.0
        c3 = 100 * (t1["pass_at_k"] - L1["pass_at_k"]) >= -2.0
        verdict = "KEEP" if (c1 and c2 and c3) else "KILL"
        why = (f"cov@8 trained-posthoc a=0.5 = {d['d_cov']:+.3f} modes = {d['d_cov_points']:+.2f} pts (>= 3: {c1}; 95% CI "
               f"{d['d_cov_ci'][0]:+.3f}..{d['d_cov_ci'][1]:+.3f} modes); pass@1 a=0.5 trained {100 * t05['pass_at_k']:.1f} vs "
               f"post-hoc {100 * p05['pass_at_k']:.1f} (>= -2: {c2}); pass@1 a=1 trained {100 * t1['pass_at_k']:.1f} vs "
               f"released {100 * L1['pass_at_k']:.1f} (>= -2: {c3})")
    summary["kill"] = dict(verdict=verdict, reason=why, rule="PLAN.md §5; DECISION.md pre-registration")
    print("KILL RULE:", verdict, "|", why)

os.makedirs(a.out, exist_ok=True)
sfx = "" if a.prefix == "e6ep" else f"_{a.prefix}"
name = f"summary{sfx}_ep{a.epoch}_n{a.n}.json"
json.dump(summary, open(os.path.join(a.out, name), "w"), indent=1)
print("wrote", os.path.join(a.out, name))
for m in summary["members"]:
    print(f"{m:<18} " + "  ".join(f"k={k}: pass {summary['members'][m][str(k)]['pass_at_k']:.3f} cov {summary['members'][m][str(k)]['coverage']:.2f}" for k in ks))

# REPORT.md (+ summary.json for the full evaluation; the kill check also appends its verdict to DECISION.md)
lines = [f"# E6 trained corridor — epoch {a.epoch}, n = {a.n}, {len(ids)} held-out GenEval150 prompts",
         "", f"Generated by `{summary['command']}` ({summary['created']}); modes.yaml sha {summary['modes_yaml_sha256'][:16]}.",
         f"Missing pools: {missing or 'none'}.", "",
         "| member | " + " | ".join(f"pass@{k}" for k in ks) + " | " + " | ".join(f"cov@{k}" for k in ks) + " |",
         "|---" * (1 + 2 * len(ks)) + "|"]
for m, d in summary["members"].items():
    lines.append(f"| {m} | " + " | ".join(f"{100 * d[str(k)]['pass_at_k']:.1f} [{100 * d[str(k)]['pass_ci'][0]:.1f}, {100 * d[str(k)]['pass_ci'][1]:.1f}]" for k in ks)
                 + " | " + " | ".join(f"{d[str(k)]['coverage']:.2f} [{d[str(k)]['coverage_ci'][0]:.2f}, {d[str(k)]['coverage_ci'][1]:.2f}]" for k in ks) + " |")
lines += ["", "Trained − post-hoc (paired, 95% bootstrap CI):", ""]
for al, dd in summary["diffs"].items():
    for k, d in dd.items():
        lines.append(f"- {al}, k={k}: Δpass {100 * d['d_pass']:+.1f} pts [{100 * d['d_pass_ci'][0]:+.1f}, {100 * d['d_pass_ci'][1]:+.1f}], "
                     f"Δcov {d['d_cov']:+.3f} modes [{d['d_cov_ci'][0]:+.3f}, {d['d_cov_ci'][1]:+.3f}] = {d['d_cov_points']:+.2f} pts")
lines += ["", "Frontier (pass@k, cov@k); * = not dominated:", ""]
for k, f in summary["frontier"].items():
    lines.append(f"- k={k}: " + "; ".join(f"{m}{'*' if f['on_frontier'][m] else ''} ({100 * v[0]:.1f}, {v[1]:.2f})" for m, v in f["points"].items()))
lines += ["", "Alpha portfolios: held-out max coverage@k subject to grid accuracy >= tau (accuracy, coverage):", ""]
for arm, dd in summary["portfolios"].items():
    for k, d in dd.items():
        lines.append(f"- {arm}, k={k}: " + "; ".join(f"tau {t}: ({100 * v['accuracy']:.1f}, {v['coverage']:.2f})" for t, v in d["heldout_max_cov_at_acc"].items()))
if "kill" in summary:
    lines += ["", f"**Kill rule: {summary['kill']['verdict']}** — {summary['kill']['reason']}"]
rep = os.path.join(a.out, f"REPORT{sfx}_ep{a.epoch}_n{a.n}.md")
open(rep, "w").write("\n".join(lines) + "\n")
print("wrote", rep)
if not a.kill and not missing and a.prefix == "e6ep":
    json.dump(summary, open(os.path.join(a.out, "summary.json"), "w"), indent=1)
if a.kill and a.out == f"{R}/results/e6" and a.prefix == "e6ep":
    with open(os.path.join(a.out, "DECISION.md"), "a") as f:
        f.write(f"\n- {summary['created']} (auto, e6_analyze.py, epoch {a.epoch}, n={a.n}): **{summary['kill']['verdict']}** — {summary['kill']['reason']}\n")
