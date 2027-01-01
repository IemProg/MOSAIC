"""VLM attribute modes for diversity_v3 (WS-B, pre-registered in results/audit/PROTOCOL.md before any audit number).

Each image gets the arg-max answer (first-token probability summed over spellings, Qwen3-VL-8B-Instruct, same
judge and code path as mosaic.score_vqa) to five closed questions; the mode of a CORRECT image is the tuple
(style, setting, framing, light[, colour if the prompt leaves the subject's colour open]).

python -m mosaic.backbones.vlm_attrs --family flux --members base,pickscore_shi --bench diversity_v3
-> results/<family>/<member_tag>/<bench>/scores_vlmattr.jsonl  {id, j, attrs: {name: answer}, probs: {name: {opt: p}}}
"""
from __future__ import annotations

import argparse
import os

from ..io import append_jsonl, load_prompts, read_jsonl, read_jsonl_glob
from ..paths import run_dir
from ..tags import member_tag

COLOURS = ["red", "orange", "yellow", "green", "blue", "purple", "pink", "brown", "black", "white", "gray"]
QUESTIONS = {
    "style": ("Is this image a photograph, a painting, a drawing, or a 3D render? "
              "Answer with one word: photo, painting, drawing, or render.", ["photo", "painting", "drawing", "render"]),
    "setting": ("Is the background of this image indoor, outdoor, or a plain/studio backdrop? "
                "Answer with one word: indoor, outdoor, or plain.", ["indoor", "outdoor", "plain"]),
    "framing": ("Is the {subject} shown in a close-up, a medium shot, or a wide shot? "
                "Answer with one word: close, medium, or wide.", ["close", "medium", "wide"]),
    "light": ("Is the lighting in this image daylight, sunset, night, or studio light? "
              "Answer with one word: daylight, sunset, night, or studio.", ["daylight", "sunset", "night", "studio"]),
    "colour": ("What is the main color of the {subject}? Answer with one word: "
               + ", ".join(COLOURS) + ".", COLOURS),
}
ATTRS_MAIN = ("style", "setting", "framing", "light", "colour")
ATTRS_COARSE = ("style", "setting", "colour")


def spellings(o):
    return [o, o.capitalize(), " " + o, " " + o.capitalize()]


def questions_for(meta):
    out = []
    for name, (q, opts) in QUESTIONS.items():
        if name == "colour" and not meta.get("colour_open", True):
            continue
        out.append((name, q.format(subject=meta.get("subject") or "main subject"), opts))
    return out


def mode_key(row, attrs=ATTRS_MAIN):
    """Mode key of one scored image (call only for correct images)."""
    a = row["attrs"]
    return "|".join(f"{k}={a[k]}" for k in attrs if k in a)


def main(argv=None):
    from PIL import Image
    from ..score_vqa import QwenJudge
    ap = argparse.ArgumentParser()
    ap.add_argument("--family", required=True)
    ap.add_argument("--members", required=True)
    ap.add_argument("--bench", required=True)
    ap.add_argument("--tag", default="")
    args = ap.parse_args(argv)
    meta = {p["id"]: p for p in load_prompts(args.bench)}
    judge = QwenJudge()
    sep = ";" if ";" in args.members else ","
    for m in args.members.split(sep):
        rd = run_dir(args.family, member_tag(m), args.bench, args.tag)
        idx = read_jsonl_glob(os.path.join(rd, "index", "*.jsonl"))
        outp = os.path.join(rd, "scores_vlmattr.jsonl")
        done = {(r["id"], r["j"]) for r in read_jsonl(outp)} if os.path.exists(outp) else set()
        todo = [r for r in {(r["id"], r["j"]): r for r in idx}.values() if (r["id"], r["j"]) not in done]
        print(f"[vlmattr] {m}: {len(todo)} to score", flush=True)
        buf = []
        for r in todo:
            im = Image.open(r["path"]).convert("RGB")
            qs = questions_for(meta[r["id"]])
            P = judge.first_token_probs(im, [q for _, q, _ in qs])
            attrs, probs = {}, {}
            for i, (name, _, opts) in enumerate(qs):
                pr = {o: judge.prob_of(P[i], spellings(o)) for o in opts}
                probs[name] = pr
                attrs[name] = max(pr, key=pr.get)
            buf.append(dict(id=r["id"], j=r["j"], attrs=attrs, probs=probs))
            if len(buf) >= 64:
                append_jsonl(outp, buf); buf = []
        if buf:
            append_jsonl(outp, buf)
    print("[vlmattr] DONE", flush=True)


if __name__ == "__main__":
    main()
