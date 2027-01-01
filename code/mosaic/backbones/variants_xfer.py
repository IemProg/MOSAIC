"""Prompt rewrites for the TRANSFER prompt set (D2, 2026-11-16): the v1 generator of WS-H (mosaic.highacc.variants: same LLM
Qwen2.5-7B-Instruct, same instruction, parser, rule checks, n = 16, seed0 = 2027, padding with the original prompt) applied unchanged to
the GenEval prompts of data/prompts/geneval_xfer150.jsonl (none of them is in GenEval150). Only the prompt list differs from v1.

python -m mosaic.backbones.variants_xfer [--bench geneval_xfer150] [--out_set 1x]   -> results/highacc/variants/v1x.jsonl
"""
import argparse
import os

from ..highacc.variants import OUT_DIR, Rewriter, build
from ..io import append_jsonl, load_prompts, read_jsonl


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--bench", default="geneval_xfer150"); ap.add_argument("--out_set", default="1x")
    ap.add_argument("--n", type=int, default=16); ap.add_argument("--bs", type=int, default=12)
    a = ap.parse_args(argv)
    metas = load_prompts(a.bench)
    out = os.path.join(OUT_DIR, f"v{a.out_set}.jsonl")
    done = {r["id"] for r in read_jsonl(out)} if os.path.exists(out) else set()
    metas = [m for m in metas if m["id"] not in done]
    if not metas:
        print("[variants_xfer] nothing to do")
        return
    rw = Rewriter()
    for b0 in range(0, len(metas), a.bs * 2):   # same chunking as mosaic.highacc.variants.main
        append_jsonl(out, build(metas[b0:b0 + 2 * a.bs], rw, n=a.n, bs=a.bs))
    print("[variants_xfer] DONE", flush=True)


if __name__ == "__main__":
    main()
