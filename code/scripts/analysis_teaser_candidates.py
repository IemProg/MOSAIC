"""Teaser candidates (author decision 2026-10-29; CPU, mosaic env). Workstream A.

python scripts/analysis_teaser_candidates.py [--n 6]
-> MOSAIC/figures/teaser_rule_v3.json (rule + candidate list, written BEFORE any 1024 px render)
-> results/qual1024/teaser_candidates_manifest.json (same format as MOSAIC/figures/qual1024_manifest.json)

RULE v3 = rule v2 (teaser_rule.json: final menu, tuned-accuracy target, 2-fold cross-fit with fold seed 2026, the 115 prompts on which the
base has >= 8 correct images, prompts ranked by expected MOSAIC-minus-tuned coverage gain at k = 8 on their held-out fold) up to the ranking;
then the TOP n prompts by gain (eligible prompts only) are shown to the authors, who pick one; the caption says so. Tiles per candidate:
tuned model seeds j = 0..k-1; MOSAIC tiles in menu order of that fold's share vector, plain settings seeds j = 0, 1, ...; a preview-selection
block = one seeded realisation of WS-H's rule (rng (2026, prompt index)), i.e. exactly rule v2's displayed grid.
"""
import argparse
import json
import os
import sys

ap = argparse.ArgumentParser()
ap.add_argument("--n", type=int, default=6)
a_ = ap.parse_args()
HERE = os.path.dirname(os.path.abspath(__file__))
src = open(os.path.join(HERE, "analysis_teaser_rule_v2.py")).read()
argv0 = list(sys.argv)
sys.argv = [os.path.join(HERE, "analysis_teaser_rule_v2.py"), "--k", "8"]
g = {"__file__": os.path.join(HERE, "analysis_teaser_rule_v2.py"), "__name__": "rule_lib"}
exec(compile(src.split("cands = []")[0], "analysis_teaser_rule_v2.py(upto ranking)", "exec"), g)   # recomputes the v2 ranking
sys.argv = argv0
elig, displayed, ids, meta, prov, k = g["elig"], g["displayed"], g["ids"], g["meta"], g["prov"], g["k"]
from mosaic.paths import RESULTS, ROOT  # noqa: E402

v2 = json.load(open(os.path.join(ROOT, "MOSAIC", "figures", "teaser_rule.json")))
assert [r["id"] for r in elig][: a_.n] == [r["id"] for r in v2["ranked_eligible"]][: a_.n], "ranking differs from teaser_rule.json (v2)"
top = elig[: a_.n]
cands, man = [], []
for rank, r in enumerate(top, 1):
    d = displayed(r)
    clean = lambda gg: [{kk: v for kk, v in t_.items() if kk != "key"} for t_ in gg]  # noqa: E731
    cands.append(dict(rank=rank, id=r["id"], prompt=meta[r["id"]]["prompt"], gain=r["gain"], fold=r["fold"], shares=r["shares"],
                      lora_grid=clean(d["lora_grid"]), portfolio_grid=clean(d["portfolio_grid"]),
                      lora_stat_512=d["lora_stat"], portfolio_stat_512=d["portfolio_stat"]))
    for fig, gg in (("teaser_cand_tuned", d["lora_grid"]), ("teaser_cand_mosaic", d["portfolio_grid"])):
        for t in gg:
            man.append(dict(figure=fig, member=t["member"], j=t["j"], path=t["path"], id=r["id"], rank=rank))
    print(rank, r["id"], meta[r["id"]]["prompt"], f"gain {r['gain']:+.2f}", "512:", d["lora_stat"], d["portfolio_stat"], r["shares"], flush=True)
rule = __doc__.split("RULE v3 =")[1].strip()
out = dict(version=3, rule="RULE v3 = " + rule, based_on="MOSAIC/figures/teaser_rule.json (v2)", n=a_.n, k=k, candidates=cands,
           caption="prompt chosen by the authors among the top %d by gain (rule fixed in advance)" % a_.n)
prov.stamp(out, __file__)
json.dump(out, open(os.path.join(ROOT, "MOSAIC", "figures", "teaser_rule_v3.json"), "w"), indent=1)
os.makedirs(os.path.join(RESULTS, "qual1024"), exist_ok=True)
json.dump(dict(note="Teaser candidates (rule v3, MOSAIC/figures/teaser_rule_v3.json): tuned + MOSAIC tiles of the top %d prompts by gain. Same format as "
                    "MOSAIC/figures/qual1024_manifest.json; member = mosaic member spec (sel:... = preview selection; the displayed image is the "
                    "alpha = 0.5 / LoRA pool image at seed j); path = the 512 px image. Written by WS-A." % a_.n, tiles=man),
          open(os.path.join(RESULTS, "qual1024", "teaser_candidates_manifest.json"), "w"), indent=1)
print(f"[cands] {len(man)} tiles -> results/qual1024/teaser_candidates_manifest.json; rule -> MOSAIC/figures/teaser_rule_v3.json")
