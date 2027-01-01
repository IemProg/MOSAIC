"""E6 evaluation prompts: 100 of GenEval150 (E2 prompts = geneval200 round-robin shards 0-5 of 8), stratified by
category (quota round(100 n_tag / 150)), first by sha256(id) within each category. All are official GenEval test
prompts, disjoint from the Flow-GRPO GenEval training prompts (checked: 0 of 150 in train_metadata.jsonl).
python3 code/scripts/e6_make_bench.py  -> results/e6/geneval150_e6eval100.jsonl (frozen; do not regenerate)
"""
import collections
import hashlib
import json
import os

R = os.environ.get("MOSAIC_ROOT", os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
out = f"{R}/results/e6/geneval150_e6eval100.jsonl"
P = [json.loads(l) for l in open(f"{R}/data/prompts/geneval200.jsonl")]
ge150 = [p for i in range(6) for p in P[i::8]]
train = {json.loads(l)["prompt"] for l in open(f"{R}/code/third_party/flow_grpo/dataset/geneval/train_metadata.jsonl")}
assert not any(p["prompt"] in train for p in ge150)
tags = collections.Counter(p["tag"] for p in ge150)
quota = {t: round(100 * n / 150) for t, n in tags.items()}
assert sum(quota.values()) == 100
pick = []
for t in sorted(quota):
    c = sorted([p for p in ge150 if p["tag"] == t], key=lambda p: hashlib.sha256(p["id"].encode()).hexdigest())
    pick += c[: quota[t]]
pick.sort(key=lambda p: p["id"])
if os.path.exists(out):
    old = [json.loads(l)["id"] for l in open(out)]
    assert old == [p["id"] for p in pick], "frozen prompt file differs"
    print("unchanged", out)
else:
    with open(out, "w") as f:
        for p in pick:
            f.write(json.dumps(p) + "\n")
    print("wrote", out, len(pick), quota)
