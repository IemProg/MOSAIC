"""Contact sheets for eyeballing the 'house style': per prompt, rows base / kl / nokl / nft, seeds 0-7, each tile
captioned with correctness and the protocol layout bin.  python3 code/scripts/drift_verify/grids.py OUTDIR"""
import glob, json, os, sys, hashlib
import numpy as np
from PIL import Image, ImageDraw
ROOT = os.environ.get("MOSAIC_ROOT", os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..")))
sys.path.insert(0, os.path.join(ROOT, "code"))
from mosaic.analyze import load_scores, run_dir, member_tag
from mosaic.compose.splits import geneval150
from mosaic.io import load_prompts, read_jsonl
sys.path.insert(0, os.path.dirname(__file__))
OUT = sys.argv[1]; os.makedirs(OUT, exist_ok=True)
META = {p["id"]: p for p in load_prompts("geneval200")}
G150 = [p["id"] for p in geneval150()]
MEM = {"base": ("base", "geneval150_e2"), "kl": ("geneval_kl", "geneval200"), "nokl": ("geneval_nokl", "geneval200"), "nft": ("nft_multi|cfg=1.0", "geneval150_e2")}
PATH = {}
for k, (m, b) in MEM.items():
    for f in glob.glob(os.path.join(run_dir("sd35m", member_tag(m), b, ""), "index", "*.jsonl")):
        for r in read_jsonl(f):
            if "path" in r:
                PATH[(k, r["id"], r["j"])] = r["path"]
SC = {k: load_scores("sd35m", m, b, "geneval") for k, (m, b) in MEM.items()}
exec(open(os.path.join(os.path.dirname(__file__), "_layout.py")).read())
# deterministic sample: 8 two_object, 6 color_attr, 3 single_object, 3 colors (smallest sha256 of id)
pick = []
for tag, n in (("two_object", 8), ("color_attr", 6), ("single_object", 3), ("colors", 3)):
    ids = sorted([p for p in G150 if META[p]["tag"] == tag], key=lambda i: hashlib.sha256(i.encode()).hexdigest())
    pick += ids[:n]
T = 112
for s in range(0, len(pick), 4):
    sheet = Image.new("RGB", (8 * T + 40, 4 * (4 * (T + 14) + 22)), "white")
    dr = ImageDraw.Draw(sheet)
    y = 0
    for p in pick[s:s + 4]:
        dr.text((2, y + 4), f"{p} [{META[p]['tag']}] {META[p]['prompt']}", fill="black"); y += 22
        for k in MEM:
            dr.text((2, y + T // 2), k[:4], fill="black")
            for j in range(8):
                im = Image.open(PATH[(k, p, j)]).convert("RGB").resize((T, T))
                sheet.paste(im, (40 + j * T, y))
                r = SC[k][(p, j)]
                lay = my_layout(META[p], r)
                dr.text((40 + j * T + 2, y + T), ("OK " if r["correct"] else "x ") + (lay or "-"), fill="green" if r["correct"] else "red")
            y += T + 14
    sheet.save(os.path.join(OUT, f"sheet_{s // 4}.jpg"), quality=85)
print(pick)
