"""Rule-based candidate selection for data/prompts/diversity_v3.jsonl (WS-B). Prints candidates; atoms are then
written by hand in build_div_v3.py. Selection = smallest sha256('div_v3|' + source_id) inside each filtered pool."""
import csv, hashlib, json, os, sys
from pathlib import Path

_REPO = Path(__file__).resolve().parents[3]
if str(_REPO / "code") not in sys.path:
    sys.path.insert(0, str(_REPO / "code"))
from mosaic.paths import DATA, PROMPTS

SRC = os.path.join(DATA, "untrusted", "prompts_v3")
H = lambda s: hashlib.sha256(("div_v3|" + s).encode()).hexdigest()
parti = list(csv.DictReader(open(f"{SRC}/PartiPrompts.tsv"), delimiter="\t"))
P_CATS = {"Animals", "People", "Artifacts", "Vehicles", "Food & Beverage", "Outdoor Scenes", "Indoor Scenes", "Produce & Plants"}
pool = [(f"parti_{i:04d}", x["Prompt"].strip(), x["Category"], x["Challenge"]) for i, x in enumerate(parti)
        if x["Challenge"] in ("Basic", "Simple Detail") and x["Category"] in P_CATS and 2 <= len(x["Prompt"].split()) <= 9]
db = list(csv.DictReader(open(f"{SRC}/drawbench.csv")))
D_CATS = {"Colors", "Conflicting", "DALL-E", "Reddit", "Descriptions", "Gary Marcus et al. "}
dpool = [(f"drawbench200_{i:03d}", x["Prompts"].strip(), x["Category"].strip(), "") for i, x in enumerate(db)
         if x["Category"] in D_CATS and len(x["Prompts"].split()) <= 14]
g2 = [json.loads(l) for l in open(os.path.join(PROMPTS, "geneval2.jsonl"))]
g400 = {json.loads(l)["id"] for l in open(os.path.join(PROMPTS, "geneval2_400.jsonl"))}
gpool = [(p["id"], p["prompt"], "geneval2", ",".join(p["skills"])) for p in g2 if p["atom_count"] <= 3 and p["id"] not in g400]
n = dict(parti=int(sys.argv[1]), db=int(sys.argv[2]), g2=int(sys.argv[3]))
for name, pl, k in (("parti", pool, n["parti"]), ("db", dpool, n["db"]), ("g2", gpool, n["g2"])):
    print(f"## {name}: pool {len(pl)}")
    for r in sorted(pl, key=lambda r: H(r[0]))[:k]:
        print("\t".join(r))
