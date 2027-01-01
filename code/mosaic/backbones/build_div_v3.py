"""Build data/prompts/diversity_v3.jsonl (WS-B, review R2): 150 'underspecified' prompts with a held-out VQA verifier.

Selection (rule-based, select_div_v3.py): smallest sha256('div_v3|'+source_id) within each filtered pool
  - PartiPrompts (nateraw/parti-prompts@944b156, Apache-2.0): Challenge in {Basic, Simple Detail}, 8 concrete
    categories, 2-9 words -> first 100 after excluding real persons (1 dropped: 'Salvador Dali').
  - DrawBench (sayakpaul/drawbench@ad794cb, original 200 prompts): categories Colors, Conflicting, DALL-E, Reddit,
    Descriptions, Gary Marcus; <=14 words -> first 30 after excluding trademarks / fictional IP / real persons /
    famous artworks / required on-image text (5 dropped: Darth Vader, Burger King, Mona Lisa, super mario, iOS app).
  - GenEval2 (facebookresearch/GenEval2@a6e82d2): atom_count <= 3, every count in {one,two,three}, NOT in
    geneval2_400 (disjoint from E1c) -> first 20.
Verifier atoms (vqa_list, every answer 'Yes' except GenEval2 counts) state ONLY what the prompt specifies, phrased
like GenEval2 so that mosaic.score_vqa --task soft_tifa (Qwen3-VL-8B) reads them unchanged. Correct = every
atom P > 0.5 (the GenEval2 binary rule used in E1c). 'subject' names the main entity for the VLM attribute modes;
'colour_open' = the prompt does not fix the subject's colour.
"""
import csv, hashlib, json, os, sys
from pathlib import Path

_REPO = Path(__file__).resolve().parents[3]
if str(_REPO / "code") not in sys.path:
    sys.path.insert(0, str(_REPO / "code"))
from mosaic.paths import DATA, PROMPTS

SRC = os.path.join(DATA, "untrusted", "prompts_v3")
OUT = os.path.join(PROMPTS, "diversity_v3.jsonl")
H = lambda s: hashlib.sha256(("div_v3|" + s).encode()).hexdigest()

def Y(*qs):
    return [[q, "Yes"] for q in qs]

def isthere(x):
    return f"Is there {x} in the image?"

# id -> (subject, colour_open, atoms)
PARTI = {
 "parti_0118": ("intersection", True, Y("Does the image show a city street intersection?")),
 "parti_1211": ("avocado", False, Y(isthere("an avocado"), "Is the avocado on a table?")),
 "parti_0218": ("laptop", True, Y(isthere("a laptop screen"))),
 "parti_0228": ("rabbit", True, Y(isthere("a rabbit"))),
 "parti_1300": ("harp", False, Y(isthere("a harp"), "Is the harp gold?", "Is the harp ornate?")),
 "parti_1206": ("cocktail", False, Y(isthere("a cocktail"), "Is the cocktail a bloody mary?")),
 "parti_1334": ("supervillain", True, Y(isthere("a supervillain"), "Is the image in a comic book style?")),
 "parti_0150": ("mountain", True, Y(isthere("a mountain"))),
 "parti_0245": ("trash bin", True, Y(isthere("a trash bin"))),
 "parti_0057": ("poster", True, Y("Is this image a propaganda poster?")),
 "parti_1188": ("pumpkin", False, Y(isthere("a pumpkin"), "Is there a candle inside the pumpkin?")),
 "parti_1202": ("hammer", True, Y(isthere("a hammer"), "Is the hammer on a table?")),
 "parti_0194": ("race car", True, Y(isthere("a Formula 1 race car"))),
 "parti_1285": ("shoe", False, Y(isthere("a shoe"), "Is the shoe black?", "Is there a lightning bolt on the shoe?")),
 "parti_1168": ("towel", False, Y(isthere("a towel"), "Is the towel black?", "Is there a dog on the towel?")),
 "parti_1229": ("cash", True, Y("Is there cash money in the image?", "Is the cash on a stone floor?")),
 "parti_1270": ("airplane", True, Y(isthere("an airplane"), "Is the airplane small?")),
 "parti_0192": ("path", True, Y(isthere("a stone path"))),
 "parti_0267": ("family", True, Y("Does the image show a family?")),
 "parti_1222": ("mountain", True, Y(isthere("a mountain"), "Is there a cloud hanging over the mountain?")),
 "parti_1228": ("iguana", True, Y(isthere("an iguana"), "Is the iguana crossing a street?")),
 "parti_1126": ("sea", True, Y("Does the image show a sunset?", isthere("the sea"))),
 "parti_1216": ("violin", True, Y(isthere("a violin"), isthere("an apple"), "Is the violin next to the apple?")),
 "parti_1243": ("volcano", True, Y(isthere("a volcano"), "Is the volcano erupting?", isthere("a small town"))),
 "parti_0086": ("clock", True, Y(isthere("a clock"))),
 "parti_1123": ("train", False, Y(isthere("a train"), "Is the train green?", "Is the train on tracks?")),
 "parti_0208": ("chest", True, Y(isthere("a chest (a storage box)"))),
 "parti_1104": ("van", True, Y(isthere("a van"), "Is the van parked on grass?")),
 "parti_0259": ("team", True, Y("Does the image show a team of people?")),
 "parti_0204": ("crown", True, Y(isthere("a crown"))),
 "parti_0213": ("Earth", True, Y("Does the image show the planet Earth?")),
 "parti_1236": ("toast", True, Y(isthere("a piece of toast"), "Are there slices of mango on the toast?")),
 "parti_0083": ("space elevator", True, Y(isthere("a space elevator"))),
 "parti_1198": ("pig", True, Y(isthere("a pig"), "Is the pig in a forest?")),
 "parti_0216": ("tornado", True, Y(isthere("a tornado"))),
 "parti_0137": ("hammer", True, Y(isthere("a hammer"))),
 "parti_0098": ("train", True, Y(isthere("a train"))),
 "parti_1224": ("wine bottles", True, Y("Are there wine bottles in the image?")),
 "parti_0171": ("sweatshirt", True, Y(isthere("a sweatshirt"))),
 "parti_0082": ("panda", False, Y(isthere("a panda"))),
 "parti_0101": ("whale", True, Y(isthere("a whale"))),
 "parti_0195": ("taxi", True, Y(isthere("a taxi"))),
 "parti_1297": ("piano", True, Y(isthere("a grand piano"), isthere("a bench"), "Is the bench white?")),
 "parti_1279": ("beer", False, Y(isthere("a pint glass of beer"), "Is the glass full?")),
 "parti_1135": ("robot", True, Y(isthere("a robot"), isthere("a soccer ball"), "Is the robot kicking the soccer ball?")),
 "parti_1113": ("bowl", True, Y(isthere("a bowl of pho (noodle soup)"), "Is there chicken in the soup?")),
 "parti_1311": ("woman", True, Y(isthere("an elderly woman"))),
 "parti_0104": ("flag", True, Y(isthere("a flag"))),
 "parti_1316": ("family", True, Y("Does the image show a family?", "Is the family on a road trip?")),
 "parti_1330": ("woman", True, Y(isthere("a woman"), "Is the woman running on a trail?")),
 "parti_0184": ("stegosaurus", True, Y(isthere("a stegosaurus"))),
 "parti_1231": ("hat", False, Y(isthere("a baseball hat"), "Is the hat black?")),
 "parti_0207": ("goat", True, Y(isthere("a goat"))),
 "parti_1195": ("horse", True, Y(isthere("a horse"), "Is the horse in a field?")),
 "parti_1267": ("moose", True, Y(isthere("a moose"), isthere("a fox"), "Is the moose standing over the fox?")),
 "parti_1197": ("tiger", False, Y(isthere("a tiger"), "Is the tiger in a field?")),
 "parti_0188": ("sticky note", False, Y(isthere("a sticky note"), "Is the sticky note yellow?")),
 "parti_0063": ("coral", True, Y(isthere("brain coral"))),
 "parti_1136": ("cat", True, Y(isthere("a cat"), isthere("a window"), "Is the cat looking out of the window?")),
 "parti_1275": ("pitcher", True, Y(isthere("a pitcher"), "Is the pitcher filled with orange juice?")),
 "parti_1327": ("man", True, Y(isthere("a man"), "Does the man look angry?")),
 "parti_0147": ("banana", True, Y(isthere("a banana"))),
 "parti_0225": ("moose", True, Y(isthere("a moose"))),
 "parti_1146": ("clock", False, Y(isthere("a clock"), "Is the clock green?")),
 "parti_0094": ("bench", True, Y(isthere("a bench"))),
 "parti_1227": ("milk container", True, Y(isthere("a milk container"), "Is the milk container inside a refrigerator?")),
 "parti_1186": ("horse", True, Y(isthere("a horse"), isthere("a comic book"), "Is the horse reading the comic book?")),
 "parti_1333": ("man", True, Y(isthere("a man"), isthere("a door"), "Is the man banging on the door?")),
 "parti_0073": ("hedgehog", True, Y(isthere("a hedgehog"))),
 "parti_0158": ("koi fish", True, Y(isthere("a koi fish"))),
 "parti_0193": ("deck", True, Y(isthere("a wooden deck"))),
 "parti_0112": ("canal", True, Y(isthere("a canal"))),
 "parti_1242": ("road", True, Y(isthere("a road"), "Is the road damaged as if by an earthquake?")),
 "parti_0116": ("house", True, Y(isthere("a house"))),
 "parti_0130": ("sword", True, Y(isthere("a sword"))),
 "parti_0186": ("styracosaurus", True, Y(isthere("a horned dinosaur"))),
 "parti_1150": ("restaurant", True, Y("Does the image show the inside of a fancy restaurant?")),
 "parti_1151": ("tiger", False, Y(isthere("a tiger"), "Are there flowers in the image?", "Is the tiger standing near the flowers?")),
 "parti_0191": ("ostrich", True, Y(isthere("an ostrich"))),
 "parti_1134": ("robots", True, Y("Are there robots in the image?", "Are the robots meditating?")),
 "parti_0240": ("sky", True, Y("Is there a contrail or chemtrail in the sky?")),
 "parti_0264": ("person", True, Y(isthere("a person"))),
 "parti_1256": ("tree", True, Y(isthere("a small tree"), "Is the tree covered in white blossoms?")),
 "parti_0111": ("kangaroo", True, Y(isthere("a kangaroo"))),
 "parti_1293": ("fire hydrant", False, Y(isthere("a fire hydrant"), "Is the fire hydrant red?", "Is the fire hydrant next to a brick wall?")),
 "parti_0221": ("lizard", True, Y(isthere("a lizard"))),
 "parti_1257": ("chest", True, Y(isthere("a chest (a storage box)"), "Does the chest look antique?")),
 "parti_0062": ("snail", True, Y(isthere("a snail"))),
 "parti_1125": ("fire hydrant", False, Y(isthere("a fire hydrant"), "Is the fire hydrant red?", "Is the fire hydrant on grass?")),
 "parti_0219": ("airplane", True, Y(isthere("an airplane"))),
 "parti_1153": ("bird", True, Y(isthere("a bird"), "Is the bird standing on a stick?")),
 "parti_0117": ("fish", True, Y(isthere("a fish"))),
 "parti_1165": ("towel", False, Y(isthere("a towel"), "Is the towel white?")),
 "parti_1332": ("girl", True, Y(isthere("a girl"), isthere("a swimming pool"), "Is the girl diving into the pool?")),
 "parti_0097": ("owl", True, Y(isthere("an owl"))),
 "parti_0180": ("turkey", True, Y(isthere("a turkey (the bird)"))),
 "parti_0210": ("toy cars", True, Y("Are there toy cars in the image?")),
 "parti_1239": ("ostrich", True, Y(isthere("an ostrich"), isthere("a couch"), "Is the ostrich standing on the couch?")),
 "parti_1203": ("screwdriver", True, Y(isthere("a screwdriver"), "Is the screwdriver on a table?")),
 "parti_0091": ("teapot", True, Y(isthere("a teapot"))),
}
DB = {
 "drawbench200_061": ("clock", True, Y(isthere("a clock"), "Is the clock on a table?")),
 "drawbench200_159": ("couple", True, Y("Are there two astronauts in the image?", "Is the image a painting in the style of American Gothic?")),
 "drawbench200_063": ("elephant", False, Y(isthere("an elephant"), isthere("a mouse"), "Is the elephant red?", "Is the mouse blue?", "Is the elephant sitting on the mouse?")),
 "drawbench200_026": ("pizza", True, Y(isthere("a pizza"), isthere("an oven"))),
 "drawbench200_016": ("bird", False, Y(isthere("a bird"), isthere("a bear"), "Is the bird blue?", "Is the bear brown?")),
 "drawbench200_011": ("sandwich", False, Y(isthere("a sandwich"), "Is the sandwich orange?")),
 "drawbench200_076": ("boat", True, Y(isthere("a boat"), "Is the boat on water?")),
 "drawbench200_006": ("banana", False, Y(isthere("a banana"), "Is the banana green?")),
 "drawbench200_007": ("banana", False, Y(isthere("a banana"), "Is the banana red?")),
 "drawbench200_012": ("giraffe", False, Y(isthere("a giraffe"), "Is the giraffe pink?")),
 "drawbench200_005": ("dog", False, Y(isthere("a dog"), "Is the dog blue?")),
 "drawbench200_024": ("book", False, Y(isthere("a book"), isthere("a vase"), "Is the book red?", "Is the vase yellow?")),
 "drawbench200_014": ("giraffe", False, Y(isthere("a giraffe"), "Is the giraffe brown?")),
 "drawbench200_008": ("banana", False, Y(isthere("a banana"), "Is the banana black?")),
 "drawbench200_071": ("turtle", True, Y(isthere("a turtle"), "Is the turtle in a forest?", "Does the image look like it was taken with a fisheye lens?")),
 "drawbench200_176": ("mouse", True, Y(isthere("a mouse"), isthere("a mushroom"), "Is the mouse using the mushroom as an umbrella?")),
 "drawbench200_169": ("giraffe", True, Y(isthere("a giraffe sculpture"))),
 "drawbench200_080": ("chair", True, Y(isthere("a chair"))),
 "drawbench200_000": ("car", False, Y(isthere("a car"), "Is the car red?")),
 "drawbench200_144": ("bear", True, Y(isthere("a grizzly bear"), "Is the bear in a classroom?")),
 "drawbench200_173": ("car", True, Y(isthere("a car"), isthere("a soccer ball"))),
 "drawbench200_178": ("pyramid", True, Y(isthere("a pyramid"), "Is the pyramid made of falafel?", "Is there a solar eclipse in the sky?")),
 "drawbench200_004": ("dog", False, Y(isthere("a dog"), "Is the dog red?")),
 "drawbench200_010": ("sandwich", False, Y(isthere("a sandwich"), "Is the sandwich black?")),
 "drawbench200_023": ("cup", False, Y(isthere("a cup"), isthere("a cell phone"), "Is the cup blue?", "Is the cell phone green?")),
 "drawbench200_058": ("sphere", True, Y(isthere("a sphere"), "Does the sphere have a kitchen tile texture?")),
 "drawbench200_100": ("pear", True, Y(isthere("a pear"), "Is the pear cut into pieces?", "Are the pieces arranged in a ring?")),
 "drawbench200_034": ("fish", True, Y(isthere("a fish"), isthere("a pelican"), "Is the fish eating the pelican?")),
 "drawbench200_029": ("cow", True, Y(isthere("a cow"), "Is the cow hovering in the air?", "Are there aliens in the image?")),
 "drawbench200_033": ("penguin", False, Y(isthere("a penguin"), "Is the penguin rainbow colored?")),
}
G2_IDS = ["geneval2_0079", "geneval2_0058", "geneval2_0098", "geneval2_0028", "geneval2_0017", "geneval2_0033",
          "geneval2_0081", "geneval2_0088", "geneval2_0090", "geneval2_0012", "geneval2_0041", "geneval2_0071",
          "geneval2_0056", "geneval2_0085", "geneval2_0068", "geneval2_0092", "geneval2_0070", "geneval2_0023",
          "geneval2_0042", "geneval2_0069"]
COLOURS = {"red", "orange", "yellow", "green", "blue", "purple", "pink", "brown", "black", "white", "gray", "grey"}


def main():
    parti = list(csv.DictReader(open(f"{SRC}/PartiPrompts.tsv"), delimiter="\t"))
    db = list(csv.DictReader(open(f"{SRC}/drawbench.csv")))
    g2 = {json.loads(l)["id"]: json.loads(l) for l in open(os.path.join(PROMPTS, "geneval2.jsonl"))}
    rows = []
    for sid, (subj, copen, atoms) in PARTI.items():
        x = parti[int(sid.split("_")[1])]
        rows.append(dict(id=f"div3_{sid}", prompt=x["Prompt"].strip(), source="PartiPrompts", source_id=sid,
                         source_category=x["Category"], source_challenge=x["Challenge"], subject=subj,
                         colour_open=copen, vqa_list=atoms))
    for sid, (subj, copen, atoms) in DB.items():
        x = db[int(sid.split("_")[1])]
        rows.append(dict(id=f"div3_{sid}", prompt=x["Prompts"].strip(), source="DrawBench", source_id=sid,
                         source_category=x["Category"].strip(), subject=subj, colour_open=copen, vqa_list=atoms))
    for gid in G2_IDS:
        p = g2[gid]
        subj = p["vqa_list"][-1][0].split("any ")[-1].split(" in the")[0] if p["vqa_list"] else ""
        copen = not any(w in COLOURS for w in p["prompt"].split())
        rows.append(dict(id=f"div3_{gid}", prompt=p["prompt"], source="GenEval2", source_id=gid,
                         source_category=",".join(p["skills"]), subject=subj, colour_open=copen,
                         vqa_list=p["vqa_list"]))
    assert len(rows) == 150 and len({r["id"] for r in rows}) == 150, len(rows)
    with open(OUT, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    print(f"wrote {OUT}: {len(rows)} prompts, {sum(r['colour_open'] for r in rows)} colour-open, "
          f"{sum(len(r['vqa_list']) for r in rows) / len(rows):.2f} atoms/prompt")


if __name__ == "__main__":
    main()
