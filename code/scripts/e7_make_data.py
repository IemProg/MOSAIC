"""E7 training prompts (frozen): 512 Flow-GRPO GenEval *training* prompts (dataset/geneval/train_metadata.jsonl),
stratified by category with quotas proportional to the
category's share of the (repeated) training entries, first by sha256(prompt) within a category, ids e7t_<sha8>; disjoint from the GenEval test prompts used for evaluation.
-> results/e7/e7train512.jsonl (mosaic bench, for the cached tuned pool)
-> results/e7/dataset/{train,test}_metadata.jsonl (Flow-GRPO GenevalPromptDataset format, with the id field)
"""
import hashlib
import json
import os

R = os.environ.get("MOSAIC_ROOT", os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
src = f"{R}/code/third_party/flow_grpo/dataset/geneval/train_metadata.jsonl"
test = {json.loads(l)["prompt"] for l in open(f"{R}/code/third_party/flow_grpo/dataset/geneval/test_metadata.jsonl")}
seen, rows = set(), []
for l in open(src):
    m = json.loads(l)
    if m["prompt"] in seen or m["prompt"] in test:
        continue
    seen.add(m["prompt"])
    rows.append(m)
import collections
freq = collections.Counter(json.loads(l)["tag"] for l in open(src))
tot = sum(freq.values())
quota = {t: int(round(512 * n / tot)) for t, n in freq.items()}
quota[max(quota, key=quota.get)] += 512 - sum(quota.values())
rows.sort(key=lambda m: hashlib.sha256(m["prompt"].encode()).hexdigest())
pick = []
for t, q in sorted(quota.items()):
    pick += [m for m in rows if m["tag"] == t][:q]
pick.sort(key=lambda m: hashlib.sha256(m["prompt"].encode()).hexdigest())
out = f"{R}/results/e7/e7train512.jsonl"
os.makedirs(f"{R}/results/e7/dataset", exist_ok=True)
recs = []
for m in pick:
    r = dict(id="e7t_" + hashlib.sha256(m["prompt"].encode()).hexdigest()[:8], **m)
    recs.append(r)
assert len({r["id"] for r in recs}) == 512
if os.path.exists(out):
    assert [json.loads(l)["id"] for l in open(out)] == [r["id"] for r in recs], "frozen file differs"
    print("unchanged")
else:
    with open(out, "w") as f:
        for r in recs:
            f.write(json.dumps(r) + "\n")
    with open(f"{R}/results/e7/dataset/train_metadata.jsonl", "w") as f:
        for r in recs:
            f.write(json.dumps(r) + "\n")
    with open(f"{R}/results/e7/dataset/test_metadata.jsonl", "w") as f:
        for r in recs[:16]:
            f.write(json.dumps(r) + "\n")
    import collections
    print("wrote", out, collections.Counter(r["tag"] for r in recs))
