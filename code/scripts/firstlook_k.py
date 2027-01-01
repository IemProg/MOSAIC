"""Grid statistics vs k from the teaser-mining runs -> results/teaser_mining/firstlook_k.json (CPU, < 1 min).

Same data and mode labels as teaser_quartets.py (SD3.5-M base vs Flow-GRPO GenEval/Text LoRA, 120 prompts x 8
paired seeds, frozen mode protocol v1). For k in {2, 4, 8} and every split a in {0..k} (a LoRA images, k-a base
images) we average, over all ways of choosing a LoRA seeds and k-a *different* base seeds among the 8 (each
seed used once, paired-seed protocol), the number of correct images and of distinct correct modes. No
per-grid verifier selection: a split is a deployable rule.

The split a*(k) is chosen per k and per category to maximise mean distinct correct modes on held-out prompts:
2-fold cross-fitting over prompts (even / odd position within the category), each half evaluated with the
split chosen on the other half. Also reported: LoRA alone (a=k), base alone (a=0), half-half (a=k/2), and the
in-sample best split for reference.

Run: python code/scripts/firstlook_k.py
"""
import json
import os
import sys
from itertools import combinations
from math import comb

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from mosaic import modes as md  # noqa: E402
from mosaic.embed import load_emb  # noqa: E402
from mosaic.io import load_prompts, read_jsonl  # noqa: E402
from mosaic.paths import ROOT, run_dir  # noqa: E402

RUNS = [("sd35m", "geneval_kl", "teaser_ge60", "geneval"), ("sd35m", "text_kl", "teaser_ocr60", "ocr")]
KS = [2, 4, 8]
tau = md.load_tau("ocr150")

# per prompt: category, correct[m][i], label[m][i] (mode id, -1 if incorrect)
prompts = []
for fam, L, bench, kind in RUNS:
    meta = {p["id"]: p for p in load_prompts(bench)}
    sc = {m: {(r["id"], r["j"]): r for r in read_jsonl(os.path.join(run_dir(fam, m, bench), f"scores_{kind}.jsonl"))}
          for m in ("base", L)}
    em = {m: load_emb(fam, m, bench, "dinov2") for m in ("base", L)}
    for pid, p in meta.items():
        js = sorted(j for (i, j) in sc[L] if i == pid and (i, j) in sc["base"])
        if len(js) < max(KS):
            continue
        js = js[:max(KS)]
        rows = {m: [sc[m][(pid, j)] for j in js] for m in ("base", L)}
        if kind == "geneval":
            keys = {m: [md.geneval_mode_key(p, r) for r in rows[m]] for m in rows}
            lab = md.mode_labels(keys)
        else:
            keys = {m: [md.ocr_mode_key(r) for r in rows[m]] for m in rows}
            E = {m: np.stack([em[m][(pid, j)] for j in js]) for m in rows} if tau is not None and all(em.values()) else None
            lab = md.mode_labels(keys, E, tau)
        cor = {m: [bool(r["correct"]) for r in rows[m]] for m in rows}
        prompts.append(dict(cat="ocr" if kind == "ocr" else p.get("tag"), id=pid,
                            corL=cor[L], corB=cor["base"], labL=list(lab[L]), labB=list(lab["base"])))

n = max(KS)


def split_stats(P, k, a):
    """Mean (#correct, #distinct correct modes) over disjoint seed choices: a seeds for L, k-a for B."""
    tc = tm = cnt = 0
    for A in combinations(range(n), a):
        rest = [i for i in range(n) if i not in A]
        for B in combinations(rest, k - a):
            c = sum(P["corL"][i] for i in A) + sum(P["corB"][i] for i in B)
            modes = {P["labL"][i] for i in A if P["labL"][i] >= 0} | {P["labB"][i] for i in B if P["labB"][i] >= 0}
            tc += c; tm += len(modes); cnt += 1
    assert cnt == comb(n, a) * comb(n - a, k - a)
    return tc / cnt, tm / cnt


table = {}  # per prompt id -> k -> a -> (c, m)
for P in prompts:
    table[P["id"]] = {k: {a: split_stats(P, k, a) for a in range(k + 1)} for k in KS}

cats = ["color_attr", "ocr", "two_object", "counting", "position"]
out = dict(note=__doc__.strip().splitlines()[0], n_prompts=len(prompts), ks=KS, by_cat={})
for cat in cats + ["all"]:
    Ps = [P for P in prompts if cat == "all" or P["cat"] == cat]
    res = {}
    for k in KS:
        def mean(ids, a):
            return (float(np.mean([table[i][k][a][0] for i in ids])), float(np.mean([table[i][k][a][1] for i in ids])))
        # held-out: cross-fit within each category (for "all", per category then pooled)
        groups = [cat] if cat != "all" else cats
        held_c, held_m, shares = [], [], []
        for g in groups:
            ids = [P["id"] for P in prompts if P["cat"] == g]
            halves = [ids[0::2], ids[1::2]]
            for h in (0, 1):
                fit, ev = halves[h], halves[1 - h]
                a_star = max(range(k + 1), key=lambda a: (mean(fit, a)[1], mean(fit, a)[0]))
                for i in ev:
                    held_c.append(table[i][k][a_star][0]); held_m.append(table[i][k][a_star][1]); shares.append(a_star / k)
        ids = [P["id"] for P in Ps]
        a_in = max(range(k + 1), key=lambda a: (mean(ids, a)[1], mean(ids, a)[0]))
        res[k] = dict(lora=mean(ids, k), base=mean(ids, 0), half=mean(ids, k // 2),
                      best_heldout=(float(np.mean(held_c)), float(np.mean(held_m))),
                      best_heldout_lora_share=float(np.mean(shares)),
                      best_insample_a=a_in, best_insample=mean(ids, a_in))
    out["by_cat"][cat] = res

path = os.path.join(ROOT, "results", "teaser_mining", "firstlook_k.json")
with open(path, "w") as f:
    json.dump(out, f, indent=1)
for cat, res in out["by_cat"].items():
    for k, r in res.items():
        print(f"{cat:11s} k={k} L {r['lora'][0]:.2f}/{r['lora'][1]:.2f} B {r['base'][0]:.2f}/{r['base'][1]:.2f} "
              f"half {r['half'][0]:.2f}/{r['half'][1]:.2f} best(ho) {r['best_heldout'][0]:.2f}/{r['best_heldout'][1]:.2f} "
              f"shareL {r['best_heldout_lora_share']:.2f} | in-sample a*={r['best_insample_a']}")
print("wrote", path)
