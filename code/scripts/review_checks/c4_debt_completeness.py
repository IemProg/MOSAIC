"""C4 (review 2026-11-13): variety debt at k=8 on restricted prompts (base >= 8 correct) for every pair in the debt sources, which
pairs appear in MOSAIC/figures/debt_pairs.pdf (make_debt_figs.py NAMES over results/debt/debt.json), and the supp Tab. debt-repaid rows
(analysis_final.py --restrict_base_k 8 -> final_r8.json; teaser_plane.json for the SD3.5 GenEval rows). Read-only, any python3.
python3 code/scripts/review_checks/c4_debt_completeness.py -> results/review_checks/c4_debt_completeness.json"""
import json
import os

R = os.environ.get("MOSAIC_ROOT", os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..")))
FIG_NAMES = ["sd35-geneval-nokl", "sd35-geneval-kl", "sd35-pick-nokl", "sd35-pick-kl", "flux-pick", "sdxl-dpo", "sd35-nft-geneval", "sd35-nft-div", "flux-ocr"]
SEC = {"flux-geneval-300", "sd35-nft-geneval", "sd35-nft-div"}
FIG = json.load(open(f"{R}/results/debt/debt.json"))["debt"]
LB = json.load(open(f"{R}/results/debt/se_1105/debt.json"))["debt"]   # = leaderboard_1104 values + SE (tab_leaderboard source)
TP = {"sd35-geneval-nokl": f"{R}/results/e2/geneval200__geneval_nokl/final_r8.json", "sd35-geneval-kl": f"{R}/results/e2/geneval200__geneval_kl/final_r8.json"}
TP.update({p: f"{R}/results/e2b/{p}/final_r8.json" for p in ("sd35-pick-kl", "flux-geneval", "flux-pick", "sdxl-dpo")})


def row(m, judge):
    r = m["per_k"]["8"].get("restricted", {})
    base = dict(P_total=m["P"], base_seeds=m["nC"], verifier=m.get("verifier"), judge_key=judge, acc_base=m.get("acc_base"), acc_tuned=m.get("acc_tuned"),
                secondary=m.get("secondary"))
    if "debt" not in r:
        return dict(base, estimable=False, P_restricted=r.get("P"))
    return dict(base, estimable=True, P_restricted=r["P"], ideal=r["ideal"], tuned=r["tuned"], debt=r["debt"], debt_ci=r["debt_ci"],
                debt_se=r.get("debt_se"), debt_pct=r["debt_pct"], debt_pct_ci=r["debt_pct_ci"])


out = dict(leaderboard={}, figure_rows=[], figure_missing=[], debt_repaid_table={}, reconciliation=[])
for key, m in LB.items():
    pair, judge = key.split("|")
    x = row(m, judge)
    x["in_debt_json_used_by_fig"] = key in FIG
    x["in_fig4"] = pair in FIG_NAMES and key in FIG
    x["secondary_pair"] = pair in SEC
    if key in FIG:
        f = FIG[key]["per_k"]["8"].get("restricted", {})
        x["fig_value_equal"] = (f.get("debt") == x.get("debt")) if x["estimable"] else None
    out["leaderboard"][key] = x
    if x["in_fig4"]:
        out["figure_rows"].append(key)
    elif x["estimable"] and judge == "main":
        out["figure_missing"].append(key)
for pair, p in TP.items():
    d = json.load(open(p))
    r = d["per_k"]["8"]["debt_restricted"]
    out["debt_repaid_table"][pair] = dict(source=os.path.relpath(p, R), bench=d["bench"], P_total=d["P"], P_restricted=r["prompts"], base_seeds=r["base_seeds"],
                                          ideal=r["ideal"], tuned=r["tuned"], debt=r["debt"], debt_ci=r["debt_ci"], debt_se=r.get("debt_se"), debt_pct=r["debt_pct"])
    lb = out["leaderboard"].get(f"{pair}|main", {})
    out["reconciliation"].append(dict(pair=pair, fig4_or_leaderboard=dict(P=lb.get("P_restricted"), of=lb.get("P_total"), seeds=lb.get("base_seeds"), pct=lb.get("debt_pct"), debt=lb.get("debt")),
                                      tab_debt_repaid=dict(P=r["prompts"], of=d["P"], seeds=r["base_seeds"], pct=r["debt_pct"], debt=r["debt"], bench=d["bench"])))
json.dump(out, open(f"{R}/results/review_checks/c4_debt_completeness.json", "w"), indent=1)
for k, x in out["leaderboard"].items():
    print(k, x.get("P_restricted"), "/", x["P_total"], "seeds", x["base_seeds"], "%.2f %.1f%% %s" % (x["debt"], x["debt_pct"], [round(v, 1) for v in x["debt_pct_ci"]]) if x["estimable"] else "NE",
          "FIG" if x["in_fig4"] else "-")
print("missing from fig:", out["figure_missing"])
for r in out["reconciliation"]:
    print(r)
