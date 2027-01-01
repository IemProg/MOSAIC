"""Verify the E6 GenEval reward server against our geneval-env scorer (results/.../scores_geneval.jsonl).

Run in the flowgrpo env (the trainer's client side) while e6_geneval_server.py serves on --url:
PYTHONNOUSERSITE=1 python code/scripts/e6_verify_server.py --n 24 [--url http://127.0.0.1:18095]
Sends pilot images (geneval200, KL LoRA, all six categories) through the exact training client
(GenevalModeReward: JPEG re-encode, pickle protocol) and compares soft score / official binary / strict /
scene signature / mode key with the stored pilot scores (scored from the q92 JPEGs without re-encoding, so small
differences can come from the extra JPEG pass only). Writes results/e6/reward_server_check.json.
"""
import argparse
import json
import os
import sys
import time

import numpy as np

_ROOT = os.environ.get("MOSAIC_ROOT", os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
sys.path.insert(0, os.path.join(_ROOT, "code", "third_party", "flow_grpo"))
sys.path.insert(0, os.path.join(_ROOT, "code"))
from flow_grpo import mosaic_geneval as e6  # noqa: E402
from mosaic.io import load_prompts, read_jsonl, read_jsonl_glob  # noqa: E402
from mosaic.modes import geneval_mode_key  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--url", default="http://127.0.0.1:18095")
ap.add_argument("--n", type=int, default=24)
ap.add_argument("--batch", type=int, default=64, help="images per request (64 = training client)")
ap.add_argument("--raw", action="store_true", help="send the stored JPEG bytes unchanged (exactness check)")
ap.add_argument("--member", default="geneval_kl")
ap.add_argument("--out", default=os.path.join(_ROOT, "results", "e6", "reward_server_check.json"))
a = ap.parse_args()

from PIL import Image  # noqa: E402

rd = os.path.join(_ROOT, "results", "sd35m", a.member, "geneval200")
meta = {p["id"]: p for p in load_prompts("geneval200")}
scores = {(r["id"], r["j"]): r for r in read_jsonl(os.path.join(rd, "scores_geneval.jsonl"))}
idx = {(r["id"], r["j"]): r for r in read_jsonl_glob(os.path.join(rd, "index", "*.jsonl"))}
by_tag = {}
for key in sorted(scores):
    t = scores[key]["tag"]
    if key in idx and key[1] < 2:
        by_tag.setdefault(t, []).append(key)
pick = []
while len(pick) < a.n and any(by_tag.values()):
    for t in sorted(by_tag):
        if by_tag[t] and len(pick) < a.n:
            pick.append(by_tag[t].pop(0))
arr = np.stack([np.array(Image.open(idx[k]["path"]).convert("RGB")) for k in pick])
metas = [{kk: meta[k[0]][kk] for kk in ("tag", "include", "prompt") if kk in meta[k[0]]} | {"exclude": meta[k[0]].get("exclude", [])}
         for k in pick]
client = e6.GenevalModeReward(url=a.url, batch_size=a.batch)
t0 = time.time()
if a.raw:   # original stored JPEG bytes, no re-encode: must reproduce the stored scores exactly (same code path)
    r = {k: [] for k in ("scores", "rewards", "strict_rewards", "correct", "sig", "dets")}
    for b0 in range(0, len(pick), a.batch):
        rr = client.query_bytes([open(idx[k]["path"], "rb").read() for k in pick[b0:b0 + a.batch]], metas[b0:b0 + a.batch])
        for k in r:
            r[k] += list(rr[k])
else:
    r = client.query(arr, metas)
dt = time.time() - t0
rows, agree = [], dict(score=0, correct=0, strict=0, sig=0, mode=0)
for i, k in enumerate(pick):
    s = scores[k]
    W, H = arr.shape[2], arr.shape[1]
    m_srv = geneval_mode_key(meta[k[0]], dict(correct=r["correct"][i], sig=r["sig"][i], dets=r["dets"][i]), size=(W, H))
    m_ref = geneval_mode_key(meta[k[0]], s, size=(W, H))
    row = dict(id=k[0], j=k[1], tag=s["tag"], score_srv=r["scores"][i], score_ref=s["score"],
               correct_srv=r["correct"][i], correct_ref=s["correct"], strict_srv=bool(r["strict_rewards"][i]),
               strict_ref=s["strict_correct"], binary_reward_srv=r["rewards"][i], sig_srv=r["sig"][i], sig_ref=s["sig"],
               mode_srv=m_srv, mode_ref=m_ref)
    agree["score"] += abs(row["score_srv"] - row["score_ref"]) < 1e-6
    agree["correct"] += row["correct_srv"] == row["correct_ref"]
    agree["strict"] += row["strict_srv"] == row["strict_ref"]
    agree["sig"] += row["sig_srv"] == row["sig_ref"]
    agree["mode"] += row["mode_srv"] == row["mode_ref"]
    rows.append(row)
    flag = "" if (row["correct_srv"] == row["correct_ref"] and abs(row["score_srv"] - row["score_ref"]) < 1e-6) else "  <-- differs"
    print(f"{k[0]} j={k[1]} {s['tag']:<14} score {row['score_srv']:.3f}/{row['score_ref']:.3f} "
          f"correct {row['correct_srv']}/{row['correct_ref']} mode {m_srv} | {m_ref}{flag}")
summ = dict(n=len(pick), member=a.member, mode="raw" if a.raw else f"client q{client.jpeg_quality}", seconds=dt, sec_per_img=dt / len(pick),
            agreement={k: v / len(pick) for k, v in agree.items()},
            mean_score_srv=float(np.mean(r["scores"])), mean_score_ref=float(np.mean([scores[k]["score"] for k in pick])),
            note="ref = pilot scores of the stored q92 JPEG; srv = training client path (extra JPEG q75 re-encode)",
            rows=rows)
os.makedirs(os.path.dirname(a.out), exist_ok=True)
out = a.out.replace(".json", "_raw.json") if a.raw else a.out
json.dump(summ, open(out, "w"), indent=1)
print(json.dumps({k: summ[k] for k in ("n", "sec_per_img", "agreement", "mean_score_srv", "mean_score_ref")}))
