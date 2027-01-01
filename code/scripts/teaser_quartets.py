"""Per (prompt, 4-seed subset) statistics for teaser mining -> results/teaser_mining/quartets.jsonl.

For every C(8,4) = 70 subset q of the 8 paired seeds: correct counts of the base grid, the LoRA grid and the
best 2+2 MOSAIC grid (2 seeds from the LoRA, the other 2 from the base, maximising #correct then #modes),
distinct correct modes (frozen protocol v1; labels pooled over all 16 images of the prompt), LoRA within-grid
mean pairwise DINOv2 cosine, and whether >= 2 LoRA tiles repeat the same error (GenEval reason / OCR string).
"""
import json
import os
import sys
from itertools import combinations

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from mosaic import modes as md  # noqa: E402
from mosaic.embed import load_emb  # noqa: E402
from mosaic.io import load_prompts, read_jsonl  # noqa: E402
from mosaic.paths import ROOT, run_dir  # noqa: E402

RUNS = [("sd35m", "geneval_kl", "teaser_ge60", "geneval"), ("sd35m", "text_kl", "teaser_ocr60", "ocr")]
out = []
tau = md.load_tau("ocr150")
for fam, L, bench, kind in RUNS:
    meta = {p["id"]: p for p in load_prompts(bench)}
    sc = {m: {(r["id"], r["j"]): r for r in read_jsonl(os.path.join(run_dir(fam, m, bench), f"scores_{kind}.jsonl"))}
          for m in ("base", L)}
    em = {m: load_emb(fam, m, bench, "dinov2") for m in ("base", L)}
    for pid, p in meta.items():
        js = sorted(j for (i, j) in sc[L] if i == pid and (i, j) in sc["base"])
        if len(js) < 4:
            continue
        rows = {m: [sc[m][(pid, j)] for j in js] for m in ("base", L)}
        if kind == "geneval":
            keys = {m: [md.geneval_mode_key(p, r) for r in rows[m]] for m in rows}
            lab = md.mode_labels(keys)
        else:
            keys = {m: [md.ocr_mode_key(r) for r in rows[m]] for m in rows}
            E = {m: np.stack([em[m][(pid, j)] for j in js]) for m in rows} if tau is not None and all(em.values()) else None
            lab = md.mode_labels(keys, E, tau)
        cor = {m: np.array([bool(r["correct"]) for r in rows[m]]) for m in rows}
        X = np.stack([em[L][(pid, j)] for j in js]) if em[L] else None
        for q in combinations(range(len(js)), 4):
            q = list(q)
            def modes(sel):  # sel: list of (member, idx)
                return len({lab[m][i] for m, i in sel if lab[m][i] >= 0})
            best = None
            for pick in combinations(q, 2):
                sel = [(L, i) for i in pick] + [("base", i) for i in q if i not in pick]
                sc_ = (sum(cor[m][i] for m, i in sel), modes(sel))
                if best is None or sc_ > best[0]:
                    best = (sc_, [js[i] for i in pick])
            wrong = [(rows[L][i].get("reason") if kind == "geneval" else rows[L][i].get("key")) for i in q if not cor[L][i]]
            sim = float((X[q] @ X[q].T)[np.triu_indices(4, 1)].mean()) if X is not None else None
            out.append(dict(bench=bench, kind=kind, id=pid, prompt=p["prompt"], tag=p.get("tag", "ocr"), seeds=[js[i] for i in q],
                            correct_base=int(cor["base"][q].sum()), correct_lora=int(cor[L][q].sum()),
                            correct_mosaic=int(best[0][0]), mosaic_lora_seeds=best[1],
                            modes_base=modes([("base", i) for i in q]), modes_lora=modes([(L, i) for i in q]),
                            modes_mosaic=int(best[0][1]), lora_sim=sim,
                            lora_same_error=bool(max([wrong.count(w) for w in set(wrong)], default=0) >= 2)))
os.makedirs(os.path.join(ROOT, "results", "teaser_mining"), exist_ok=True)
with open(os.path.join(ROOT, "results", "teaser_mining", "quartets.jsonl"), "w") as f:
    for r in out:
        f.write(json.dumps(r) + "\n")
good = [r for r in out if r["correct_mosaic"] > r["correct_lora"] and r["modes_mosaic"] > r["modes_lora"]]
print(f"[quartets] {len(out)} quartets, {len(good)} with MOSAIC strictly better in correct and modes, "
      f"{len({(r['bench'], r['id']) for r in good})} prompts")
