"""VLM-attribute mode definition (WS M, R4-iii; GRADE-style open attributes). mosaic env, 1 GPU.

Qwen3-VL-8B answers closed multiple-choice questions about attributes the GenEval prompt leaves OPEN; the answer is
the option with the largest first-token probability (summed over spellings). The mode of a correct image is the tuple
of answers (computed for every image; correctness is applied at analysis time):
  colour of every named object whose colour the prompt does not specify (11 colours),
  rendering style (photo / drawing / render), background (indoor / outdoor / plain), framing (close-up / medium / wide).
Outputs results/metrics/modes_robustness/vlm/<family>/<member>/<bench>/attrs.jsonl {id, j, attrs: {q: answer}, probs}

python -m mosaic.metrics.vlm_attrs --family sd35m --bench geneval200 --members base [--limit_prompts 1] [--bs 32]
"""
from __future__ import annotations

import argparse
import os
import time

from ..io import append_jsonl, load_prompts, read_jsonl, read_jsonl_glob
from ..paths import RESULTS, run_dir
from ..tags import member_tag

COLOURS = ["red", "orange", "yellow", "green", "blue", "purple", "pink", "brown", "black", "white", "gray"]
FIXED = {
    "style": ("Is this image a photograph, a drawing, or a 3D render? Answer with one word: photo, drawing, or render.",
              ["photo", "drawing", "render"]),
    "background": ("Is the background of this image indoor, outdoor, or a plain/studio backdrop? "
                   "Answer with one word: indoor, outdoor, or plain.", ["indoor", "outdoor", "plain"]),
    "framing": ("Is the main subject shown in a close-up, a medium shot, or a wide shot? "
                "Answer with one word: close, medium, or wide.", ["close", "medium", "wide"]),
}


def questions(meta):
    qs = {}
    specified = {r["class"] for r in meta["include"] if "color" in r}
    for c in dict.fromkeys(r["class"] for r in meta["include"]):
        if c not in specified:
            qs[f"colour:{c}"] = (f"What is the main colour of the {c} in this image? Answer with one word from: "
                                 + ", ".join(COLOURS) + ".", COLOURS)
    qs.update(FIXED)
    return qs


def out_path(family, member, bench):
    return os.path.join(RESULTS, "metrics", "modes_robustness", "vlm", family, member_tag(member), bench, "attrs.jsonl")


def main(argv=None):
    from PIL import Image
    from .verifier_score import Qwen
    ap = argparse.ArgumentParser()
    ap.add_argument("--family", default="sd35m")
    ap.add_argument("--bench", default="geneval200")
    ap.add_argument("--members", required=True)
    ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--limit_prompts", type=int, default=0)
    args = ap.parse_args(argv)
    meta = {p["id"]: p for p in load_prompts(args.bench)}
    q = Qwen()
    opt_ids = {}

    def ids_for(o):
        if o not in opt_ids:
            opt_ids[o] = q.ids([o, o.capitalize(), " " + o, " " + o.capitalize()])
        return opt_ids[o]

    sep = ";" if ";" in args.members else ","
    for m in args.members.split(sep):
        idx = read_jsonl_glob(os.path.join(run_dir(args.family, member_tag(m), args.bench), "index", "*.jsonl"))
        rows = sorted({(r["id"], r["j"]): r for r in idx}.values(), key=lambda r: (r["id"], r["j"]))
        if args.limit_prompts:
            keep = sorted({r["id"] for r in rows})[:args.limit_prompts]
            rows = [r for r in rows if r["id"] in keep]
        outp = out_path(args.family, m, args.bench)
        done = {(r["id"], r["j"]) for r in read_jsonl(outp)} if os.path.exists(outp) else set()
        rows = [r for r in rows if (r["id"], r["j"]) not in done]
        print(f"[vlmattr] {m}: {len(rows)} to score", flush=True)
        t0, i = time.time(), 0
        while i < len(rows):
            chunk, n = [], 0
            while i < len(rows) and (not chunk or n < args.bs):
                chunk.append(rows[i]); n += len(questions(meta[rows[i]["id"]])); i += 1
            pairs, spans = [], []
            for r in chunk:
                im = Image.open(r["path"]).convert("RGB")
                qs = questions(meta[r["id"]])
                spans.append((len(pairs), list(qs.items())))
                pairs += [(im, text) for text, _ in qs.values()]
            P = q.probs(pairs)
            out = []
            for r, (s0, qs) in zip(chunk, spans):
                attrs, probs = {}, {}
                for t, (name, (_, opts)) in enumerate(qs):
                    pr = {o: float(P[s0 + t, ids_for(o)].sum()) for o in opts}
                    attrs[name] = max(pr, key=pr.get); probs[name] = pr
                out.append(dict(id=r["id"], j=r["j"], attrs=attrs, probs=probs))
            append_jsonl(outp, out)
            if i % 640 < len(chunk):
                print(f"  {i}/{len(rows)} {i / (time.time() - t0):.2f} img/s", flush=True)
    print("[vlmattr] DONE", flush=True)


if __name__ == "__main__":
    main()
