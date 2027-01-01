"""CPU analysis of the flip check -> results/ideas/drift/flipcheck/REPORT.{md,json}.
Agreement original vs mirrored (correct, strict_correct), overall / per tag, with prompt-bootstrap CI; layout-bin swap:
for >= 2 named classes the expected mirrored relation swaps 'left of' <-> 'right of' (above/below unchanged, size bin
unchanged); for one class the 3x3 column c -> 2 - c.  Also the share of 'left of|0.5-2' vs 'right of|0.5-2' among
correct images, original vs mirrored (a verifier preference for one side would show here).
python3 code/scripts/drift_verify/flipcheck_report.py"""
import collections, hashlib, json, os, sys
import numpy as np
ROOT = os.environ.get("MOSAIC_ROOT", os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..")))
sys.path.insert(0, os.path.join(ROOT, "code"))
from mosaic.io import load_prompts, read_jsonl
from mosaic.compose.splits import geneval150
exec(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "_layout.py")).read())
OUTD = os.path.join(ROOT, "results/ideas/drift/flipcheck")
CODE_SHA = hashlib.sha256(open(__file__, "rb").read()).hexdigest()[:16]
META = {p["id"]: p for p in load_prompts("geneval200")}
G150 = [p["id"] for p in geneval150()]
OLD = {(r["id"], r["j"]): r for r in read_jsonl(os.path.join(ROOT, "results/sd35m/base/geneval150_e2/scores_geneval.jsonl"))}
NEW = {(r["id"], r["j"]): r for r in read_jsonl(os.path.join(OUTD, "scores_mirror.jsonl"))}
keys = [k for k in NEW if k in OLD and k[0] in META]
shas = sorted({NEW[k].get("code_sha") for k in keys})


def swap(l, single):
    rel, sz = l.split("|")
    if single:
        return f"{2 - int(rel[0])}{rel[1]}|{sz}"
    parts = rel.split("+")
    m = {"left of": "right of", "right of": "left of"}
    return "+".join(sorted(m.get(x, x) for x in parts)) + "|" + sz


def ci(byp, B=1000):
    ps = sorted(byp); x = [np.mean(byp[p]) for p in ps]
    w = [len(byp[p]) for p in ps]
    est = np.average(x, weights=w)
    r = np.random.default_rng(0); bs = []
    for _ in range(B):
        i = r.integers(0, len(ps), len(ps)); bs.append(np.average(np.array(x)[i], weights=np.array(w)[i]))
    return [float(est), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5)), int(sum(w))]


res = dict(code_sha=CODE_SHA, scorer_run_code_sha=shas, n=len(keys))
groups = {"all": lambda t: True, "two_object": lambda t: t == "two_object", "color_attr": lambda t: t == "color_attr",
          "two_object+color_attr": lambda t: t in ("two_object", "color_attr")}
for t in sorted({META[k[0]]["tag"] for k in keys}):
    groups[t] = (lambda tt: (lambda x: x == tt))(t)
md = ["# Flip-invariance of the GenEval verifier (base SD3.5-M GenEval150, all 32 seeds)", "",
      f"report code_sha {CODE_SHA}; scoring code_sha {shas}; images {len(keys)}; mirrored = PIL FLIP_LEFT_RIGHT, lossless PNG; "
      "scorer mosaic.score_geneval unchanged. CI: prompt bootstrap.", "",
      "| group | images | same `correct` [CI] | same `strict_correct` [CI] | acc original | acc mirrored | layout bin swaps as expected (both correct) |",
      "|---|---|---|---|---|---|---|"]
res["groups"] = {}
for g, f in groups.items():
    ks = [k for k in keys if f(META[k[0]]["tag"])]
    if not ks:
        continue
    a1, a2, sw = collections.defaultdict(list), collections.defaultdict(list), []
    for k in ks:
        o, n = OLD[k], NEW[k]
        a1[k[0]].append(o["correct"] == n["correct"]); a2[k[0]].append(o["strict_correct"] == n["strict_correct"])
        if o["correct"] and n["correct"]:
            lo, ln = my_layout(META[k[0]], o), my_layout(META[k[0]], n)
            if lo and ln:
                single = len(dict.fromkeys(r["class"] for r in META[k[0]]["include"])) == 1
                sw.append(ln == swap(lo, single))
    c1, c2 = ci(a1), ci(a2)
    accO = np.mean([OLD[k]["correct"] for k in ks]); accN = np.mean([NEW[k]["correct"] for k in ks])
    res["groups"][g] = dict(n=len(ks), same_correct=c1, same_strict=c2, acc_orig=float(accO), acc_mirror=float(accN),
                            layout_swap_ok=float(np.mean(sw)) if sw else None, layout_n=len(sw))
    md.append(f"| {g} | {len(ks)} | {c1[0]*100:.1f}% [{c1[1]*100:.1f}, {c1[2]*100:.1f}] | {c2[0]*100:.1f}% [{c2[1]*100:.1f}, {c2[2]*100:.1f}] | "
              f"{accO:.3f} | {accN:.3f} | {np.mean(sw)*100 if sw else float('nan'):.1f}% (n={len(sw)}) |")
# side preference of the verifier
md += ["", "Left/right bins among correct images (two_object + color_attr): original vs mirrored", ""]
for side in ("orig", "mirror"):
    c = collections.Counter()
    for k in keys:
        if META[k[0]]["tag"] in ("two_object", "color_attr"):
            r = OLD[k] if side == "orig" else NEW[k]
            if r["correct"]:
                c[my_layout(META[k[0]], r)] += 1
    tot = sum(c.values())
    res[f"lr_{side}"] = {l: c[l] / tot for l in ("left of|0.5-2", "right of|0.5-2")}
    md.append(f"- {side}: left of|0.5-2 {c['left of|0.5-2'] / tot:.3f}, right of|0.5-2 {c['right of|0.5-2'] / tot:.3f} (n={tot})")
g = res["groups"]
md += ["", f"Sentence: the verifier scores mirrored images identically in {g['all']['same_correct'][0]*100:.1f}% of cases "
       f"({g['two_object']['same_correct'][0]*100:.1f}% on two-object, {g['color_attr']['same_correct'][0]*100:.1f}% on colour-attribute prompts); "
       f"accuracy original {g['all']['acc_orig']:.3f} vs mirrored {g['all']['acc_mirror']:.3f}.", ""]
json.dump(res, open(os.path.join(OUTD, "REPORT.json"), "w"), indent=1)
open(os.path.join(OUTD, "REPORT.md"), "w").write("\n".join(md) + "\n")
print("\n".join(md))
