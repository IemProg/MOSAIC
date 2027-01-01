"""Verifier check against agent-made blind labels (NOT human labels; human kit: code/human_study/handcheck50/) before it decides Q2 (PLAN_v3 §6).

  select : seeded (seed 0) sample of 50 GenEval200 images, stratified ~8-9 per category over {base, KL, no-KL}
           (uniform within stratum; not chosen by any score) -> results/metrics/verifier/handcheck/sample.jsonl
           and a contact sheet per 10 images (sheet_XX.jpg, tile number + prompt) for visual labelling
  score  : Qwen3-VL Soft-TIFA + VQAScore on the sample (GPU, ~1 min) -> handcheck/qwen.jsonl
  report : compares hand labels (handcheck/labels.jsonl: {idx, human_correct, note}) with GenEval, Soft-TIFA,
           VQAScore -> handcheck/REPORT.md
python -m mosaic.metrics.verifier_handcheck select|score|report
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np

from ..analyze import load_scores
from ..io import append_jsonl, load_prompts, read_jsonl
from ..paths import IMAGES, RESULTS

D = os.path.join(RESULTS, "metrics", "verifier", "handcheck")
MEMBERS = ["base", "geneval_kl", "geneval_nokl"]
TAGS = ["single_object", "two_object", "counting", "colors", "position", "color_attr"]
PER_TAG = [8, 8, 9, 8, 9, 8]   # 50; counting and position get one more (hardest for detectors and VLMs)


def select():
    from PIL import Image, ImageDraw
    rng = np.random.default_rng(0)
    meta = {p["id"]: p for p in load_prompts("geneval200")}
    ge = {m: load_scores("sd35m", m, "geneval200", "geneval") for m in MEMBERS}
    rows = []
    for tag, n in zip(TAGS, PER_TAG):
        pool = sorted((m, i, j) for m in MEMBERS for (i, j) in ge[m] if meta[i]["tag"] == tag)
        for t in rng.choice(len(pool), n, replace=False):
            m, i, j = pool[t]
            rows.append(dict(idx=len(rows), member=m, id=i, j=j, tag=tag, prompt=meta[i]["prompt"],
                             path=os.path.join(IMAGES, "sd35m", m, "geneval200", i, f"{j:03d}.jpg"),
                             geneval=bool(ge[m][(i, j)]["correct"])))
    # shuffle display order so labelling is blind to member / category order
    order = rng.permutation(len(rows))
    os.makedirs(D, exist_ok=True)
    with open(os.path.join(D, "sample.jsonl"), "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    for s in range(0, len(rows), 10):
        sheet = Image.new("RGB", (5 * 384, 2 * 430), "white")
        dr = ImageDraw.Draw(sheet)
        for t, o in enumerate(order[s:s + 10]):
            r = rows[o]
            im = Image.open(r["path"]).convert("RGB").resize((384, 384))
            x, y = (t % 5) * 384, (t // 5) * 430
            sheet.paste(im, (x, y + 46))
            dr.text((x + 4, y + 2), f"#{r['idx']}", fill="black")
            dr.text((x + 4, y + 20), r["prompt"].replace("a photo of ", "")[:60], fill="black")
        sheet.save(os.path.join(D, f"sheet_{s // 10:02d}.jpg"), quality=92)
    print(f"{len(rows)} images -> {D}")


def score():
    from PIL import Image
    from .verifier_score import Qwen, YES, answers_for, geneval_atoms
    meta = {p["id"]: p for p in load_prompts("geneval200")}
    rows = read_jsonl(os.path.join(D, "sample.jsonl"))
    q = Qwen()
    out = []
    for r in rows:
        im = Image.open(r["path"]).convert("RGB")
        qa = geneval_atoms(meta[r["id"]])
        pairs = [(im, f"{qq} Answer in one word.") for qq, _ in qa]
        pairs.append((im, f'Does this image show "{r["prompt"]}"? Answer the question with Yes or No.'))
        P = q.probs(pairs)
        atoms = [float(P[t, q.ids(answers_for(qq, a))].sum()) for t, (qq, a) in enumerate(qa)]
        out.append(dict(idx=r["idx"], atoms=atoms, questions=[x for x, _ in qa],
                        softtifa=bool(all(a > 0.5 for a in atoms)), vqascore=float(P[len(qa), q.ids(YES)].sum())))
    p = os.path.join(D, "qwen.jsonl")
    if os.path.exists(p):
        os.remove(p)
    append_jsonl(p, out)
    print("scored", len(out))


def _kappa(a, b):
    a, b = np.asarray(a, bool), np.asarray(b, bool)
    po = np.mean(a == b); pa, pb = a.mean(), b.mean()
    pe = pa * pb + (1 - pa) * (1 - pb)
    return float((po - pe) / (1 - pe)) if pe < 1 else 1.0, float(po)


def report():
    rows = {r["idx"]: r for r in read_jsonl(os.path.join(D, "sample.jsonl"))}
    qw = {r["idx"]: r for r in read_jsonl(os.path.join(D, "qwen.jsonl"))}
    lab = {r["idx"]: r for r in read_jsonl(os.path.join(D, "labels.jsonl"))}
    idx = sorted(set(rows) & set(qw) & set(lab))
    h = [lab[i]["human_correct"] for i in idx]
    L = ["# Verifier check against AGENT-MADE BLIND LABELS (50 seeded-random GenEval200 images, stratified by category; labels "
         "made by the WS M agent, a vision-language model, NOT a human, blind to member and verifier output; verdict = does the "
         "image satisfy every requirement of the prompt). Human labels: code/human_study/handcheck50/.", "",
         f"n = {len(idx)}; agent-label positive rate {np.mean(h):.2f}", "",
         "| verifier | agreement with agent-made blind label | Cohen's kappa | false accepts | false rejects |", "|---|---|---|---|---|"]
    for name, v in (("GenEval detector", [rows[i]["geneval"] for i in idx]),
                    ("Soft-TIFA Qwen3-VL (all atoms > 0.5)", [qw[i]["softtifa"] for i in idx]),
                    ("VQAScore Qwen3-VL >= 0.7", [qw[i]["vqascore"] >= 0.7 for i in idx])):
        k, po = _kappa(h, v)
        fa = sum(1 for a, b in zip(h, v) if b and not a); fr = sum(1 for a, b in zip(h, v) if a and not b)
        L.append(f"| {name} | {po:.2f} | {k:.2f} | {fa} | {fr} |")
    L += ["", "| # | member | tag | prompt | agent label | GenEval | Soft-TIFA | atoms | VQA | note |", "|---|---|---|---|---|---|---|---|---|---|"]
    for i in idx:
        r, q, l = rows[i], qw[i], lab[i]
        L.append(f"| {i} | {r['member']} | {r['tag']} | {r['prompt']} | {int(l['human_correct'])} | {int(r['geneval'])} | "
                 f"{int(q['softtifa'])} | {', '.join(f'{a:.2f}' for a in q['atoms'])} | {q['vqascore']:.2f} | {l.get('note', '')} |")
    open(os.path.join(D, "REPORT.md"), "w").write("\n".join(L) + "\n")
    print("\n".join(L[:10]))


if __name__ == "__main__":
    {"select": select, "score": score, "report": report}[sys.argv[1]]()
