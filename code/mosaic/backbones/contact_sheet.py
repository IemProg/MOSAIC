"""Contact sheet of sampled images: rows = members, columns = (prompt, j). python -m mosaic.backbones.contact_sheet
--family flux --members base,pickscore_shi --bench smoke_v3 --tag smoke --out results/audit/smoke/flux_lora.jpg"""
import argparse, os
from PIL import Image, ImageDraw
from ..io import read_jsonl_glob
from ..paths import run_dir
from ..tags import member_tag

def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--family", required=True); ap.add_argument("--members", required=True)
    ap.add_argument("--bench", required=True); ap.add_argument("--tag", default=""); ap.add_argument("--out", required=True)
    ap.add_argument("--size", type=int, default=192); ap.add_argument("--max_cols", type=int, default=12)
    a = ap.parse_args(argv)
    sep = ";" if ";" in a.members else ","
    mems = [m for m in a.members.split(sep) if m]
    rows = {m: sorted({(r["id"], r["j"]): r for r in read_jsonl_glob(os.path.join(run_dir(a.family, member_tag(m), a.bench, a.tag), "index", "*.jsonl"))}.values(),
                      key=lambda r: (r["id"], r["j"]))[: a.max_cols] for m in mems}
    cols = max(len(v) for v in rows.values()); s = a.size; lw = 150
    sheet = Image.new("RGB", (lw + cols * s, len(mems) * s), "white"); dr = ImageDraw.Draw(sheet)
    for i, m in enumerate(mems):
        dr.text((4, i * s + s // 2), m[:22], fill="black")
        for c, r in enumerate(rows[m]):
            sheet.paste(Image.open(r["path"]).convert("RGB").resize((s, s)), (lw + c * s, i * s))
    os.makedirs(os.path.dirname(a.out), exist_ok=True); sheet.save(a.out, quality=85); print("wrote", a.out)

if __name__ == "__main__":
    main()
