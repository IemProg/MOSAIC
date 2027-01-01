"""[WS-B copy of mosaic.highacc.variants (WS-H), 2026-11-04: single-attribute rewrite ablation (user request).
--family style|setting|view|colour: the suffix may contain ONLY that family; the original validator is kept unchanged and a
cross-family rule rejects any word of the other families (STYLE_W / PLACE_W / VIEW_W / colour words). colour: only prompts
whose colour is open (no 'color' in any include); others are skipped (no row). 8 variants per prompt. Output v4<f>.jsonl,
f = s/b/v/c. seed0 = 2041.]

Prompt diversification for open attributes (mosaic env, 1 GPU, local LLM; no API calls).

A local instruction LLM (Qwen2.5-7B-Instruct, weights in $MOSAIC_DATA/models, standard transformers loader) writes, for
each GenEval prompt, variants of the form  "<original prompt>, <suffix>"  where the suffix only fills attributes the
prompt leaves open: background / setting, lighting, photographic style, framing / viewpoint, and the colour of named
objects whose colour the prompt does not specify. Because every variant starts with the original prompt verbatim, a
variant can never drop or rewrite what the prompt asks for; the suffix is then rule-checked (validate_suffix) so that it
cannot contradict it either: no other COCO objects or people, no numbers, no spatial-relation words, no negations, no
colour words at all when the prompt specifies colours, no colour for a class whose colour is given, <= 25 words.
Correctness is ALWAYS judged against the original prompt (index rows keep the original prompt id; the scorers read the
prompt from the id).

python -m mosaic.highacc.variants --out_set 1 [--n 16] [--ids ...]   -> results/highacc/variants/v1.jsonl
  rows: {id, prompt, variants (n strings), n_valid_llm, rejected: [[suffix, reason], ...], seed, model}
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys

from ..io import append_jsonl, load_prompts, read_jsonl
from ..paths import DATA, RESULTS

LLM = os.path.join(DATA, "models", "Qwen--Qwen2.5-7B-Instruct")
OUT_DIR = os.path.join(RESULTS, "highacc", "variants")

COCO = ["person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck", "boat", "traffic light",
        "fire hydrant", "stop sign", "parking meter", "bench", "bird", "cat", "dog", "horse", "sheep", "cow", "elephant",
        "bear", "zebra", "giraffe", "backpack", "umbrella", "handbag", "tie", "suitcase", "frisbee", "skis", "snowboard",
        "sports ball", "kite", "baseball bat", "baseball glove", "skateboard", "surfboard", "tennis racket", "bottle",
        "wine glass", "cup", "fork", "knife", "spoon", "bowl", "banana", "apple", "sandwich", "orange", "broccoli",
        "carrot", "hot dog", "pizza", "donut", "cake", "chair", "couch", "potted plant", "bed", "dining table", "toilet",
        "tv", "laptop", "mouse", "remote", "keyboard", "cell phone", "microwave", "oven", "toaster", "sink",
        "refrigerator", "book", "clock", "vase", "scissors", "teddy bear", "hair drier", "toothbrush"]
# words that name (or strongly imply) COCO objects / people beyond the class names themselves
EXTRA_OBJ = ["people", "man", "woman", "men", "women", "child", "children", "kid", "kids", "boy", "girl", "crowd",
             "hand", "hands", "rider", "driver", "table", "sofa", "plant", "plants", "flower", "flowers", "tree", "trees",
             "animal", "animals", "vehicle", "vehicles", "ball", "phone", "television", "monitor", "screen", "computer",
             "glass", "glasses", "mug", "plate", "plates", "fruit", "fruits", "food", "dish", "toy", "toys", "pet", "pets",
             "shelf", "shelves", "store", "shop", "display", "market", "collection", "pile", "group", "many", "several",
             "rows", "row", "pair", "pairs", "others", "another", "other", "more", "multiple", "various", "lots", "reflection",
             "reflections", "mirror", "picture", "pictures", "poster", "posters", "painting", "paintings", "photo of a", "bag",
             "bags", "box", "boxes", "chairs", "lamp", "window", "windows", "road", "street", "traffic", "parking", "kitchen",
             "dining", "bathroom", "bedroom", "living room", "garage", "farm", "zoo", "stable", "pasture", "herd", "flock",
             # populated places / scenes that bring extra instances (counting!) or extra objects (smoke test, 2026-10-26)
             "bustling", "busy", "crowded", "city", "cityscape", "urban", "alley", "town", "village", "market", "mall",
             "party", "festival", "audience", "team", "family", "friends", "parade", "concert", "station", "airport",
             "harbor", "harbour", "beach", "park", "restaurant", "cafe", "café", "office", "classroom", "library",
             "gallery", "museum", "garden", "forest", "forested", "jungle", "orchard", "field", "meadow"]
NUMBERS = ["one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "single", "couple", "dozen",
           "both", "few", "twin", "trio", "solo", "alone", "lone", "only"]
SPATIAL = ["left", "right", "above", "below", "under", "underneath", "beneath", "over", "on top", "atop", "beside",
           "next to", "behind", "in front", "near", "between", "among", "inside", "on a", "on the", "top", "bottom"]
NEG = ["no", "not", "without", "none", "never", "nothing", "empty", "missing"]
COLORS = ["red", "orange", "yellow", "green", "blue", "purple", "pink", "brown", "black", "white", "gray", "grey", "golden",
          "gold", "silver", "beige", "tan", "teal", "turquoise", "violet", "magenta", "cyan", "navy", "maroon", "crimson",
          "scarlet", "amber", "ivory", "cream", "olive", "lime", "lavender", "indigo", "colorful", "colourful", "pastel",
          "monochrome", "black-and-white", "sepia", "rainbow", "multicolored", "dark", "bright", "pale"]


def _has(text, word):
    return re.search(r"(?<![a-z])" + re.escape(word) + r"(?![a-z])", text) is not None


def validate_suffix(meta, suffix: str):
    """None if the suffix is admissible for this prompt, else the reason."""
    s = suffix.lower().strip()
    if not s:
        return "empty"
    if len(s.split()) > 25:
        return "too long"
    if re.search(r"[0-9]", s):
        return "digit"
    named = {r["class"] for r in meta["include"]}
    for c in COCO:
        if c in named:
            continue
        for form in (c, c + "s", c + "es"):
            if _has(s, form):
                return f"object:{c}"
    for w in EXTRA_OBJ:
        if _has(s, w):
            return f"object-word:{w}"
    for w in NUMBERS:
        if _has(s, w):
            return f"number:{w}"
    for w in SPATIAL:
        if _has(s, w):
            return f"spatial:{w}"
    for w in NEG:
        if _has(s, w):
            return f"negation:{w}"
    colour_given = any("color" in r for r in meta["include"])
    if colour_given:
        for w in COLORS:
            if _has(s, w):
                return f"colour-word:{w}"
    # named classes may only be mentioned to give them a colour (and only when the prompt leaves it open)
    for r in meta["include"]:
        c = r["class"]
        if _has(s, c) or _has(s, c + "s"):
            if "color" in r:
                return f"recolours-specified:{c}"
    return None


SYSTEM = ("You rewrite image-generation prompts. You never change what the prompt asks for; you only add details that the "
          "prompt leaves open.")
FAMILIES = {
    "style": ("lighting and photographic or artistic style (e.g. \"soft morning light\", \"film photograph\", \"watercolor painting\", "
              "\"high-key lighting\", \"3D render\", \"dramatic side lighting\")"),
    "setting": ("background or setting only (e.g. \"against a plain studio backdrop\", \"outdoors in open air\", \"in a minimalist "
                "interior\", \"in a snowy landscape\", \"in a desert\")"),
    "view": ("viewpoint and framing only (e.g. \"close-up shot\", \"wide shot\", \"aerial view\", \"low-angle view\", "
             "\"side view\", \"centered composition\")"),
    "colour": "the colour of the named objects only (e.g. \"the {cls} is bright yellow\"), since the prompt does not specify it",
}
USER = """Original prompt: "{prompt}"

Write {n_ask} different continuations that will be appended after a comma to the original prompt. Each continuation may describe
ONLY {what}. Do NOT describe anything else.
Strict rules: do NOT mention any other object, animal, person, furniture, plant, or food; do NOT use numbers or words
like "pair", "group", "several"; do NOT use spatial words (left, right, above, below, on, next to, behind, in front, under, over,
top); do NOT use negations; at most 15 words each. Make the continuations as different from each other as possible.
Answer with a JSON list of {n_ask} strings and nothing else."""

STYLE_W = ["photo", "photograph", "photographic", "photography", "painting", "painted", "oil", "watercolor", "watercolour",
           "illustration", "drawing", "sketch", "cartoon", "comic", "anime", "3d", "render", "cgi", "digital", "film", "analog",
           "polaroid", "vintage", "retro", "realistic", "cinematic", "pencil", "ink", "charcoal", "pastel", "style", "art",
           "light", "lighting", "lit", "sunlight", "sunset", "sunrise", "dusk", "dawn", "night", "daylight", "morning", "evening",
           "golden hour", "shadow", "shadows", "high-key", "low-key", "moody", "glow", "glowing", "neon", "backlit", "candlelight"]
PLACE_W = ["indoor", "indoors", "outdoor", "outdoors", "studio", "backdrop", "background", "room", "interior", "landscape",
           "sky", "snow", "snowy", "desert", "mountain", "mountains", "sea", "ocean", "lake", "river", "water", "field", "grass",
           "meadow", "beach", "forest", "city", "street", "garden", "park", "space", "setting", "scene", "surface", "wall", "floor"]
VIEW_W = ["close-up", "closeup", "close up", "wide", "aerial", "angle", "view", "shot", "framing", "framed", "overhead",
          "perspective", "composition", "macro", "fisheye", "zoom", "zoomed", "distant", "bird's-eye", "eye-level", "centered",
          "off-center", "symmetrical", "cropped", "panoramic", "portrait"]
FAMILY_WORDS = {"style": STYLE_W, "setting": PLACE_W, "view": VIEW_W, "colour": None}


def cross_family(fam, suffix):
    s = suffix.lower()
    for f, words in FAMILY_WORDS.items():
        if f == fam:
            continue
        if f == "colour":
            words = COLORS
        for w in words:
            if _has(s, w):
                return f"other-family:{f}:{w}"
    return None


def colour_line(meta):
    if any("color" in r for r in meta["include"]):
        return "- (the prompt fixes the colours: use NO colour words at all)"
    cls = list(dict.fromkeys(r["class"] for r in meta["include"]))
    names = " and ".join(f'the {c}' for c in cls)
    return f"- the colour of {names} (e.g. \"the {cls[0]} is bright yellow\"), since the prompt does not specify it."


def parse_list(text):
    m = re.search(r"\[.*\]", text, re.S)
    if not m:
        return []
    try:
        v = json.loads(m.group(0))
    except json.JSONDecodeError:
        return []
    return [str(x).strip().strip(",").strip() for x in v if isinstance(x, (str, int, float))]


class Rewriter:
    def __init__(self, device="cuda", family="style"):
        self.family = family
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.tok = AutoTokenizer.from_pretrained(LLM, padding_side="left")
        self.model = AutoModelForCausalLM.from_pretrained(LLM, torch_dtype=torch.bfloat16).to(device).eval()
        self.device = device

    def generate(self, metas, n_ask, seed, temperature=0.9):
        import torch
        texts = [self.tok.apply_chat_template(
            [{"role": "system", "content": SYSTEM},
             {"role": "user", "content": USER.format(prompt=m["prompt"], n_ask=n_ask, what=FAMILIES[self.family].format(cls=m["include"][0]["class"]))}],
            tokenize=False, add_generation_prompt=True) for m in metas]
        enc = self.tok(texts, return_tensors="pt", padding=True).to(self.device)
        torch.manual_seed(seed)
        with torch.no_grad():
            out = self.model.generate(**enc, max_new_tokens=900, do_sample=True, temperature=temperature, top_p=0.95)
        return [self.tok.decode(o[enc["input_ids"].shape[1]:], skip_special_tokens=True) for o in out]


def build(metas, rw, n=8, n_ask=14, tries=4, seed0=2041, bs=12):
    rows = []
    for b0 in range(0, len(metas), bs):
        mb = metas[b0:b0 + bs]
        acc = {m["id"]: [] for m in mb}
        rej = {m["id"]: [] for m in mb}
        for t in range(tries):
            need = [m for m in mb if len(acc[m["id"]]) < n]
            if not need:
                break
            outs = rw.generate(need, n_ask, seed0 + 1000 * t + b0)
            for m, o in zip(need, outs):
                for s in parse_list(o):
                    s = re.sub(r"^\s*" + re.escape(m["prompt"]) + r"\s*,?\s*", "", s, flags=re.I)   # if the LLM repeated it
                    why = validate_suffix(m, s) or cross_family(rw.family, s)
                    if why is None and s.lower() not in {x.lower() for x in acc[m["id"]]} and len(acc[m["id"]]) < n:
                        acc[m["id"]].append(s)
                    elif why is not None:
                        rej[m["id"]].append([s, why])
        for m in mb:
            sx = acc[m["id"]]
            nv = len(sx)
            vs = [f"{m['prompt']}, {x}" for x in sx] + [m["prompt"]] * (n - nv)   # pad with the original prompt
            rows.append(dict(id=m["id"], prompt=m["prompt"], variants=vs, n_valid_llm=nv, rejected=rej[m["id"]][:40],
                             model="Qwen2.5-7B-Instruct", seed0=seed0, family=rw.family, generator="mosaic.backbones.variants_ablate"))
        print(f"[variants] {min(b0 + bs, len(metas))}/{len(metas)}: valid " +
              ", ".join(str(len(acc[m['id']])) for m in mb), flush=True)
    return rows


def main(argv=None):
    from ..compose.splits import prompts_for
    ap = argparse.ArgumentParser()
    ap.add_argument("--family", required=True, choices=list(FAMILIES))
    ap.add_argument("--ids", default="")
    ap.add_argument("--n", type=int, default=8)
    ap.add_argument("--bs", type=int, default=12)
    args = ap.parse_args(argv)
    metas = prompts_for("all")
    if args.family == "colour":
        metas = [m for m in metas if not any("color" in r for r in m["include"])]
    if args.ids:
        metas = [m for m in metas if m["id"] in args.ids.split(",")]
    out = os.path.join(OUT_DIR, "v4" + {"style": "s", "setting": "b", "view": "v", "colour": "c"}[args.family] + ".jsonl")   # fixed: 'setting'[0] collided with 'style' (smoke 2026-11-05)
    done = {r["id"] for r in read_jsonl(out)} if os.path.exists(out) else set()
    metas = [m for m in metas if m["id"] not in done]
    if not metas:
        print("[variants_ablate] nothing to do"); return
    rw = Rewriter(family=args.family)
    for b0 in range(0, len(metas), args.bs * 2):
        append_jsonl(out, build(metas[b0:b0 + 2 * args.bs], rw, n=args.n, bs=args.bs))
    print("[variants_ablate] DONE", out, flush=True)


if __name__ == "__main__":
    sys.exit(main())
