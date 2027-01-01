"""Prompt variants for OPEN-ATTRIBUTE prompts (diversity_v3*; WS-B, lead request 2026-10-28). mosaic env, 1 GPU.

Same design as WS-H's mosaic.highacc.variants (imported, not forked: its LLM loader `Rewriter`, `parse_list` and word
lists): every variant is "<original prompt>, <suffix>", the suffix only fills attributes the prompt leaves open, and a
rule validator rejects any suffix that could contradict the prompt. Correctness is ALWAYS judged against the original
prompt (index rows keep the original id; Soft-TIFA reads its atoms from the id).

Open attributes = the VLM-attribute dimensions of mosaic.backbones.vlm_attrs (style, setting, framing, light, and the
subject's colour when `colour_open`). An attribute the prompt already fixes is closed:
  style   closed if the prompt names a medium/style word (STYLE)       -> no STYLE words in the suffix
  setting closed if the prompt names a place (PLACE) or its atoms ask "in/on/by ..." -> no PLACE words
  light   closed if the prompt names a time of day / light (LIGHT)     -> no LIGHT words
  colour  closed if colour_open is False                               -> no colour words
Always rejected: other objects / people (WS-H lists; place nouns are allowed only while the setting is open), numbers,
spatial relations, negations, digits, > 25 words. GenEval2 prompts (counts) keep WS-H's full object list.

python -m mosaic.backbones.variants_open --bench diversity_v3_100 --out_set 2 [--ids a,b] [--n 16]
  -> results/highacc/variants/v2.jsonl  {id, prompt, variants (n), n_valid_llm, rejected, open, model, seed0, bench, generator}
"""
from __future__ import annotations

import argparse
import json
import os
import re

from ..highacc import variants as H          # WS-H: LLM loader, list parser, word lists
from ..io import append_jsonl, load_prompts, read_jsonl
from .vlm_attrs import COLOURS as VA_COLOURS

STYLE = ["photo", "photograph", "photographic", "photography", "painting", "painted", "oil", "watercolor", "watercolour",
         "illustration", "illustrated", "drawing", "drawn", "sketch", "cartoon", "comic", "anime", "3d", "render",
         "rendered", "cgi", "digital art", "pixel", "lego", "sculpture", "statue", "poster", "film", "analog", "polaroid",
         "sepia", "black-and-white", "monochrome", "vintage", "retro", "realistic", "hyperrealistic", "cinematic", "macro",
         "fisheye", "screenshot", "engraving", "woodcut", "pastel", "crayon", "charcoal", "pencil", "ink", "clay",
         "origami", "embroidery", "mosaic", "stained glass", "graffiti", "art"]
PLACE = ["indoor", "indoors", "outdoor", "outdoors", "studio", "backdrop", "background", "room", "kitchen", "street", "city",
         "forest", "field", "beach", "sea", "ocean", "lake", "river", "mountain", "mountains", "desert", "garden", "park",
         "sky", "space", "snow", "snowy", "meadow", "road", "floor", "window", "wall", "water", "grass", "woods", "jungle",
         "countryside", "village", "town", "rooftop", "shore", "coast", "cave", "island", "hill", "hills", "valley",
         "trail", "path", "pool", "farm", "landscape", "scene", "setting", "surface", "tabletop", "counter", "shelf"]
LIGHT = ["sunset", "sunrise", "dawn", "dusk", "night", "nighttime", "midnight", "noon", "daylight", "daytime", "morning",
         "evening", "afternoon", "twilight", "golden hour", "moonlight", "moonlit", "sunlight", "sunlit", "candlelight",
         "neon", "backlit", "backlight", "lighting", "light", "lit", "shadow", "shadows", "overcast", "foggy", "misty"]
PLACE_OBJ = set(PLACE) | {"city", "cityscape", "urban", "alley", "town", "village", "beach", "park", "garden", "forest",
                          "forested", "jungle", "orchard", "field", "meadow", "road", "street", "kitchen", "window",
                          "windows", "table"}
COLOUR_WORDS = sorted(set(H.COLORS) | set(VA_COLOURS))


def _has(text, w):
    return H._has(text, w)


def open_attrs(meta):
    p = meta["prompt"].lower()
    atoms = " ".join(q.lower().replace(" in the image", "") for q, _ in meta.get("vqa_list", []))
    return dict(style=not any(_has(p, w) for w in STYLE),
                setting=not (any(_has(p, w) for w in PLACE) or re.search(r"\b(in|on|by|at|over|through|crossing)\b (a|an|the)\b", p)
                             or re.search(r"\b(in|on) (a|an|the) ", atoms)),
                light=not any(_has(p, w) for w in LIGHT),
                colour=bool(meta.get("colour_open", True)))


def validate_suffix(meta, suffix, op):
    s = suffix.lower().strip()
    if not s:
        return "empty"
    if len(s.split()) > 25:
        return "too long"
    if re.search(r"[0-9]", s):
        return "digit"
    prompt = meta["prompt"].lower()
    counts = meta.get("source") == "GenEval2"
    for w in H.EXTRA_OBJ + [c for c in H.COCO]:
        if _has(prompt, w) or _has(prompt, w.rstrip("s")):
            continue
        if w in PLACE_OBJ and op["setting"] and not counts:
            continue                                    # a place is the open setting, not an extra object
        if op["style"] and any(_has(w, x) for x in STYLE):
            continue                                    # "painting" / "poster" name the open style, not an object
        for form in (w, w + "s", w + "es"):
            if _has(s, form):
                return f"object:{w}"
    for lst, name in ((H.NUMBERS, "number"), (H.SPATIAL, "spatial"), (H.NEG, "negation")):
        for w in lst:
            if _has(s, w):
                return f"{name}:{w}"
    for key, lst in (("style", STYLE), ("setting", PLACE), ("light", LIGHT), ("colour", COLOUR_WORDS)):
        if not op[key]:
            for w in lst:
                if _has(s, w) and not _has(prompt, w):
                    return f"closed-{key}:{w}"
    return None


USER = """Original prompt: "{prompt}"

Write {n_ask} different continuations that will be appended after a comma to the original prompt. Each continuation fills
ONLY attributes the prompt leaves open, choosing a different combination each time from:
{lines}
Strict rules: do NOT add any other object, animal, person, plant or food; do NOT use numbers or words like "pair",
"group", "several"; do NOT use spatial words (left, right, above, below, on, next to, behind, in front); do NOT use
negations; do NOT change anything the prompt states; at most 20 words each. Make the continuations as different from each
other as possible. Answer with a JSON list of {n_ask} strings and nothing else."""


def attr_lines(meta, op):
    subj = meta.get("subject") or "main subject"
    L = []
    if op["setting"]:
        L.append('- background or setting (e.g. "against a plain studio backdrop", "on a foggy mountain", "in a sunny meadow"),')
    if op["light"]:
        L.append('- lighting or time of day (e.g. "at golden hour", "under soft overcast light", "at night"),')
    if op["style"]:
        L.append('- medium or style (e.g. "film photograph", "watercolor painting", "3D render", "pencil sketch"),')
    L.append('- framing or viewpoint (e.g. "close-up shot", "wide shot", "seen from above", "low-angle view"),')
    if op["colour"]:
        L.append(f'- the colour of the {subj} (e.g. "the {subj} is bright yellow"), since the prompt does not specify it.')
    else:
        L.append("- (the prompt fixes the colours: use NO colour words at all)")
    return "\n".join(L)


def build(metas, rw, n=16, n_ask=20, tries=4, seed0=2028, bs=12):
    import torch
    rows = []
    for b0 in range(0, len(metas), bs):
        mb = metas[b0:b0 + bs]
        ops = {m["id"]: open_attrs(m) for m in mb}
        acc = {m["id"]: [] for m in mb}
        rej = {m["id"]: [] for m in mb}
        for t in range(tries):
            need = [m for m in mb if len(acc[m["id"]]) < n]
            if not need:
                break
            texts = [rw.tok.apply_chat_template(
                [{"role": "system", "content": H.SYSTEM},
                 {"role": "user", "content": USER.format(prompt=m["prompt"], n_ask=n_ask, lines=attr_lines(m, ops[m["id"]]))}],
                tokenize=False, add_generation_prompt=True) for m in need]
            enc = rw.tok(texts, return_tensors="pt", padding=True).to(rw.device)
            torch.manual_seed(seed0 + 1000 * t + b0)
            with torch.no_grad():
                out = rw.model.generate(**enc, max_new_tokens=900, do_sample=True, temperature=0.9, top_p=0.95)
            outs = [rw.tok.decode(o[enc["input_ids"].shape[1]:], skip_special_tokens=True) for o in out]
            for m, o in zip(need, outs):
                for s in H.parse_list(o):
                    s = re.sub(r"^\s*" + re.escape(m["prompt"].rstrip(".")) + r"\.?\s*,?\s*", "", s, flags=re.I)
                    why = validate_suffix(m, s, ops[m["id"]])
                    if why is None and s.lower() not in {x.lower() for x in acc[m["id"]]} and len(acc[m["id"]]) < n:
                        acc[m["id"]].append(s)
                    elif why is not None:
                        rej[m["id"]].append([s, why])
        for m in mb:
            sx = acc[m["id"]]
            base = m["prompt"].rstrip(".")
            vs = [f"{base}, {x}" for x in sx] + [m["prompt"]] * (n - len(sx))     # pad with the original prompt
            rows.append(dict(id=m["id"], prompt=m["prompt"], variants=vs, n_valid_llm=len(sx), rejected=rej[m["id"]][:40],
                             open=ops[m["id"]], model="Qwen2.5-7B-Instruct", seed0=seed0, generator="mosaic.backbones.variants_open"))
        print(f"[variants_open] {min(b0 + bs, len(metas))}/{len(metas)}: valid " + ", ".join(str(len(acc[m['id']])) for m in mb), flush=True)
    return rows


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--bench", required=True)
    ap.add_argument("--out_set", default="2")
    ap.add_argument("--ids", default="")
    ap.add_argument("--n", type=int, default=16)
    ap.add_argument("--bs", type=int, default=12)
    a = ap.parse_args(argv)
    metas = load_prompts(a.bench)
    if a.ids:
        metas = [m for m in metas if m["id"] in a.ids.split(",")]
    out = os.path.join(H.OUT_DIR, f"v{a.out_set}.jsonl")
    done = {r["id"] for r in read_jsonl(out)} if os.path.exists(out) else set()
    metas = [m for m in metas if m["id"] not in done]
    rw = H.Rewriter()
    for i in range(0, len(metas), a.bs):
        rows = build(metas[i:i + a.bs], rw, n=a.n, bs=a.bs)
        for r in rows:
            r["bench"] = a.bench
        append_jsonl(out, rows)
    rows = read_jsonl(out)
    print(json.dumps(dict(out=out, prompts=len(rows), mean_valid=sum(r["n_valid_llm"] for r in rows) / max(1, len(rows)),
                          full=sum(r["n_valid_llm"] >= a.n for r in rows)), indent=1))


if __name__ == "__main__":
    main()
