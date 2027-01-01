"""GenEval reward server for Flow-GRPO training (E6), run in the `geneval` env next to the trainer.

PYTHONNOUSERSITE=1 PYTHONPATH=code \
  python -u code/scripts/e6_geneval_server.py --port 18085 [--device cuda]

Wire protocol = yifan123/reward-server app_geneval.py (what flow_grpo.rewards.geneval_score speaks):
POST /  body = pickle.dumps({"images": [JPEG bytes], "meta_datas": [GenEval metadata dicts], "only_strict": bool})
reply   = pickle.dumps({"scores", "rewards", "strict_rewards", "group_rewards", "group_strict_rewards"})
  scores          Flow-GRPO soft GenEval reward (the training reward J)
  rewards         official GenEval binary (1.0/0.0)      -- always computed here (upstream: 0 if only_strict)
  strict_rewards  Flow-GRPO strict (exact counts)
plus three extra keys used by the E6 mode-novelty bonus (ignored by the upstream client):
  correct (bool list), sig (scene signature strings), dets (class -> [[x1,y1,x2,y2,score], ...])
GET / -> b"ok" once the models are loaded (readiness probe for the job script).

Scoring logic = mosaic.score_geneval.GenEvalScorer (copied from reward-server gen_eval.py; same detector,
thresholds, CLIP colour classifier), so training rewards and our evaluation scores are the same function.
stdlib http.server (the geneval env has no flask); requests are served one at a time (one GPU model).
"""
from __future__ import annotations

import argparse
import io
import os
import pickle
import sys
import time
import traceback
from collections import defaultdict
from http.server import BaseHTTPRequestHandler, HTTPServer

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

REQUIRED = ["single_object", "two_object", "counting", "colors", "position", "color_attr"]
SCORER = None
STATS = dict(requests=0, images=0, seconds=0.0)


SUB = int(os.environ.get("E6_SERVER_SUBBATCH", 8))


def compute(images, metas):
    import torch
    rows = []
    for b0 in range(0, len(images), SUB):   # bounded GPU memory per detector call
        rows += SCORER.score(images[b0:b0 + SUB], metas[b0:b0 + SUB])
    torch.cuda.empty_cache()                 # an idle server keeps only its weights (shares the GPU with the trainer)
    scores, rewards, strict = [], [], []
    g_rew, g_strict = defaultdict(list), defaultdict(list)
    for r, m in zip(rows, metas):
        scores.append(float(r["score"]))
        rewards.append(1.0 if r["correct"] else 0.0)
        strict.append(1.0 if r["strict_correct"] else 0.0)
        for key in REQUIRED:   # upstream convention: -10 marks "not this category"
            g_rew[key].append(rewards[-1] if key == m["tag"] else -10.0)
            g_strict[key].append(strict[-1] if key == m["tag"] else -10.0)
    return {"scores": scores, "rewards": rewards, "strict_rewards": strict,
            "group_rewards": dict(g_rew), "group_strict_rewards": dict(g_strict),
            "correct": [bool(r["correct"]) for r in rows], "sig": [r["sig"] for r in rows],
            "dets": [r["dets"] for r in rows]}


class Handler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):  # quiet
        pass

    def do_GET(self):
        self.send_response(200)
        self.end_headers()
        self.wfile.write(b"ok")

    def do_POST(self):
        from PIL import Image
        t0 = time.time()
        try:
            n = int(self.headers.get("Content-Length", 0))
            data = pickle.loads(self.rfile.read(n))
            images = [Image.open(io.BytesIO(b), formats=["jpeg"]).convert("RGB") for b in data["images"]]
            metas = list(data["meta_datas"])
            body, code = pickle.dumps(compute(images, metas)), 200
            STATS["requests"] += 1
            STATS["images"] += len(images)
            STATS["seconds"] += time.time() - t0
            if STATS["requests"] % 20 == 1:
                print(f"[e6-server] req {STATS['requests']} imgs {STATS['images']} "
                      f"{STATS['seconds'] / max(STATS['images'], 1):.3f} s/img", flush=True)
        except Exception:
            body, code = traceback.format_exc().encode(), 500
            print(body.decode(), flush=True)
        self.send_response(code)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


def main():
    global SCORER
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=18085)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    from mosaic.score_geneval import GenEvalScorer
    t0 = time.time()
    SCORER = GenEvalScorer(device=a.device)
    print(f"[e6-server] models loaded on {a.device} in {time.time() - t0:.0f}s; listening {a.host}:{a.port} "
          f"pid={os.getpid()}", flush=True)
    HTTPServer((a.host, a.port), Handler).serve_forever()


if __name__ == "__main__":
    main()
