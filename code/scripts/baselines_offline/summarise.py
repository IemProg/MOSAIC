"""Compact k = 8, view a (accuracy target) summary of results/baselines_offline/<L>/baselines.json -> results/baselines_offline/summary.json.

python code/scripts/baselines_offline/summarise.py
"""
import json
import os

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "results", "baselines_offline")
out = {}
for L in ("geneval_nokl", "geneval_kl"):
    p = os.path.join(ROOT, L, "baselines.json")
    if not os.path.exists(p):
        continue
    d = json.load(open(p))
    R = d["per_k"]["8"]
    rows = {}
    for v in ("a", "u"):
        for x, r in R["views"][v].items():
            rows.setdefault(v, {})[x] = dict(
                distinct_correct=r["cov"], se=r["cov_se"], ci=r["cov_ci"], grid_acc=r["acc"], layout_only=r["layout"], nfe=r["nfe"],
                meets_target_share=r["feasible"], modal_choice=r["choice"],
                **{f"delta[{k}]": dict(mean=z["cov"], se=z["se"], ci=z["ci"]) for k, z in r["delta"].items()})
    out[L] = dict(k=8, P=d["P"], target_full_sample=R["target_full_sample"], pools=R["pools"], code_sha=d["code_sha"]["combined"],
                  command=d["command"], views=rows)
json.dump(out, open(os.path.join(ROOT, "summary.json"), "w"), indent=1)
print("wrote", os.path.join(ROOT, "summary.json"))
