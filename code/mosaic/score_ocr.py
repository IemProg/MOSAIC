"""OCR scorer (Flow-GRPO protocol; run in the `geneval` env which has paddleocr 2.9.1 on CPU).

python -m mosaic.score_ocr --family sd35m --members base,text_kl --bench ocr150 --workers 8

Per image: ocr (raw recognised text, lines joined), norm (lowercase, no spaces), reward (Flow-GRPO
soft score 1 - min(edit distance, len)/len, with 1 if the target is a substring), correct
(reward == 1, i.e. the normalised target appears in the normalised OCR string; this is the
Flow-GRPO accuracy criterion), exact (normalised OCR string == normalised target after
stripping punctuation), key (normalised string with punctuation stripped: the OCR "answer" used as
the novelty / mode key), lines ([[x1,y1,...,x4,y4], text, conf] per detected line), size [W, H].
"""
from __future__ import annotations

import argparse
import os
import re
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from concurrent.futures.process import BrokenProcessPool

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from mosaic.io import append_jsonl, load_prompts, read_jsonl, read_jsonl_glob  # noqa: E402
from mosaic.paths import run_dir  # noqa: E402
from mosaic.tags import member_tag  # noqa: E402

_OCR = None


def norm(s: str) -> str:
    return s.replace(" ", "").lower()


def strip_punct(s: str) -> str:
    return re.sub(r"[^0-9a-z]", "", s.lower())


def ocr_reward(recognized: str, target: str):
    """Exactly flow_grpo/ocr.py OcrScorer.__call__ for one image."""
    from Levenshtein import distance
    rec, tgt = norm(recognized), norm(target)
    dist = 0 if tgt in rec else distance(rec, tgt)
    dist = min(dist, len(tgt))
    return 1 - dist / len(tgt)


def _init():
    global _OCR
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    from paddleocr import PaddleOCR
    _OCR = PaddleOCR(use_angle_cls=False, lang="en", use_gpu=False, show_log=False)


def _work(item):
    import numpy as np
    from PIL import Image
    path, target = item
    try:
        im = Image.open(path).convert("RGB")
        W, H = im.size
        res = _OCR.ocr(np.array(im), cls=False)
        text = "".join([r[1][0] if r[1][1] > 0 else "" for r in res[0]]) if res and res[0] else ""
        lines = [[[round(float(v), 1) for pt in r[0] for v in pt], r[1][0], round(float(r[1][1]), 4)]
                 for r in (res[0] or [])] if res else []
        err = ""
    except Exception as e:  # same fallback as Flow-GRPO: maximum penalty
        text, err, lines, W, H = "", str(e)[:200], [], 0, 0
    reward = ocr_reward(text, target)
    return dict(ocr=text, norm=norm(text), key=strip_punct(text), reward=float(reward),
                correct=bool(reward == 1.0), exact=strip_punct(text) == strip_punct(target), err=err,
                lines=lines, size=[W, H])


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--family", required=True)
    ap.add_argument("--members", required=True)
    ap.add_argument("--bench", required=True)
    ap.add_argument("--tag", default="")
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args(argv)
    meta = {p["id"]: p for p in load_prompts(args.bench)}
    bench = os.path.basename(args.bench).replace(".jsonl", "")
    sep = ";" if ";" in args.members else ","
    pool = ProcessPoolExecutor(args.workers, initializer=_init)
    for m in args.members.split(sep):
        tag = member_tag(m)
        rd = run_dir(args.family, tag, bench, args.tag)
        idx = read_jsonl_glob(os.path.join(rd, "index", "*.jsonl"))
        outp = os.path.join(rd, "scores_ocr.jsonl")
        done = {(r["id"], r["j"]) for r in read_jsonl(outp)} if os.path.exists(outp) else set()
        todo, seen = [], set()
        for r in idx:
            k = (r["id"], r["j"])
            if k not in done and k not in seen:
                seen.add(k); todo.append(r)
        print(f"[ocr] {tag}: {len(idx)} indexed, {len(done)} scored, {len(todo)} to score", flush=True)
        t0 = time.time()
        CH = 256
        for c0 in range(0, len(todo), CH):
            rows = todo[c0: c0 + CH]
            items = [(r["path"], meta[r["id"]]["target"]) for r in rows]
            for attempt in range(3):   # a crashed worker (e.g. OOM) breaks the pool: rebuild it and retry the chunk
                try:
                    res = list(pool.map(_work, items, timeout=1800))
                    break
                except (BrokenProcessPool, TimeoutError) as e:
                    print(f"  pool failure ({type(e).__name__}), rebuilding (attempt {attempt + 1})", flush=True)
                    pool.shutdown(wait=False, cancel_futures=True)
                    pool = ProcessPoolExecutor(args.workers, initializer=_init)
            else:
                raise RuntimeError("OCR pool failed 3 times on one chunk")
            append_jsonl(outp, [dict(id=r["id"], j=r["j"], target=meta[r["id"]]["target"], **s) for r, s in zip(rows, res)])
            print(f"  {c0 + len(rows)}/{len(todo)} {(time.time() - t0) / (c0 + len(rows)):.3f}s/img", flush=True)
    pool.shutdown()
    print("[ocr] DONE", flush=True)


if __name__ == "__main__":
    main()
