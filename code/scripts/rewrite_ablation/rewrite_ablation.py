"""WS-R2: where and why LLM prompt rewrites (pv1 / pv3) cost accuracy, and where they add variety. CPU only, mosaic env.

python code/scripts/rewrite_ablation/rewrite_ablation.py [--B 2000] [--k 8]
  -> results/highacc/rewrite_ablation/{ablation.json, tables.md, lexicon.json, fig_*.png}

Data: the 150 E2 GenEval prompts (every prompt the pv1 / pv3 pools were sampled on; identical to analysis_final.py's P = 150),
16 seeds per prompt (j < 16; the tuned and base pools have 32 seeds, only j < 16 are used). Same seed (id, j) across members:
every member at (id, j) starts from the same initial noise, so image-level contrasts are also seed-paired.
Variant used by each image: index row field `prompt_used` (checked against results/highacc/variants/v{1,3}.jsonl variants[j]);
padded rows (prompt_used == original prompt, LLM produced < 16 valid suffixes) are tagged `none`.
Correctness: GenEval detector (scores_geneval.jsonl) unless stated; Soft-TIFA (Qwen3-VL) in part E.
Distinct correct images at k (unbiased, from n = 16): sum over correct modes of 1 - C(n - c, k) / C(n, k), under
  main   = modes protocol v1 without background (mosaic.modes.geneval_mode_key: layout cell/size or relation/area ratio + open colours)
  layout = the layout component only (open colours dropped)
  dinov2 = one key per correct image, refined by DINOv2 clusters (tau = 0.34) of the pooled correct images of ALL members listed below.
CIs: 95% percentile bootstrap over prompts (paired: the same resampled prompts for every member).
MOSAIC: final.json (k = 8) chosen held-out allocation is modally pv1-L|a=0.75 x8 in view a (acc >= tuned - 2 pts) and pv1-L|a=0.5 x8 in
view u, so MOSAIC's view-a grid on this menu IS the pv1 + alpha 0.75 member (column pv1@0.75); no separate column is computed.
"""
import argparse
import json
import os
import re
import sys
from math import comb

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", ".."))
sys.path.insert(0, os.path.join(HERE, ".."))
import analysis_provenance as prov  # noqa: E402
from mosaic import modes as md  # noqa: E402
from mosaic.analyze import load_scores  # noqa: E402
from mosaic.coverage import cluster_labels  # noqa: E402
from mosaic.embed import load_emb  # noqa: E402
from mosaic.io import load_prompts, read_jsonl  # noqa: E402
from mosaic.metrics.verifier_analysis import load_v  # noqa: E402
from mosaic.paths import RESULTS, run_dir  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--B", type=int, default=2000)
ap.add_argument("--k", type=int, default=8)
ap.add_argument("--tau", type=float, default=0.34)
ap.add_argument("--out", default=os.path.join(RESULTS, "highacc", "rewrite_ablation"))
a_ = ap.parse_args()
N, K, FAM, BENCH = 16, a_.k, "sd35m", "geneval200"
# short name -> pool directory (member tag)
MEM = {"tuned": "geneval_nokl", "base": "base", "pv1": "pv1-geneval_nokl", "pv1@0.75": "pv1-geneval_nokl__a0.75",
       "pv1@0.5": "pv1-geneval_nokl__a0.5", "pv3": "pv3-geneval_nokl", "L@0.75": "geneval_nokl__a0.75", "L@0.5": "geneval_nokl__a0.5"}
SHOW = ["tuned", "pv1", "pv1@0.75", "pv1@0.5", "pv3", "L@0.75", "L@0.5", "base"]
REWRITE = {"pv1": "v1", "pv1@0.75": "v1", "pv1@0.5": "v1", "pv3": "v3"}
CATS = ["single_object", "two_object", "counting", "colors", "position", "color_attr"]
os.makedirs(a_.out, exist_ok=True)

meta = {p["id"]: p for p in load_prompts(BENCH)}
sc = {s: load_scores(FAM, m, BENCH, "geneval") for s, m in MEM.items()}
st = {s: load_v(FAM, m, BENCH, "softtifa_qwen3vl") for s, m in MEM.items()}
emb = {s: load_emb(FAM, m, BENCH, "dinov2") for s, m in MEM.items()}
used = {}
for s, m in MEM.items():
    d = os.path.join(run_dir(FAM, m, BENCH), "index")
    used[s] = {(r["id"], r["j"]): r.get("prompt_used", meta[r["id"]]["prompt"]) for f in sorted(os.listdir(d)) for r in read_jsonl(os.path.join(d, f))}
ids = sorted(pid for pid in meta if all((pid, j) in sc[s] and (pid, j) in st[s] and (pid, j) in emb[s] and (pid, j) in used[s]
                                        for s in MEM for j in range(N)))
P = len(ids)
cat = np.array([meta[p]["tag"] for p in ids])
print(f"[R2] P = {P}", {c: int((cat == c).sum()) for c in CATS}, flush=True)
VAR = {v: {r["id"]: r for r in read_jsonl(os.path.join(RESULTS, "highacc", "variants", f"{v}.jsonl"))} for v in ("v1", "v3")}
# verify the variant mapping: prompt_used == variants[j]
mism = {s: sum(used[s][(p, j)] != VAR[v][p]["variants"][j] for p in ids for j in range(N)) for s, v in REWRITE.items()}
print("[R2] prompt_used != variants[j]:", mism, flush=True)


def suffix(pid, s, j):
    u, p0 = used[s][(pid, j)], meta[pid]["prompt"]
    if u == p0:
        return None
    assert u.startswith(p0 + ", "), (pid, s, j, u)
    return u[len(p0) + 2:]


# ------------------------------------------------------------------ per image arrays
COR = {s: np.array([[bool(sc[s][(p, j)]["correct"]) for j in range(N)] for p in ids]) for s in MEM}
CST = {s: np.array([[bool(st[s][(p, j)]["correct"]) for j in range(N)] for p in ids]) for s in MEM}
KEY = {s: [[md.geneval_mode_key(meta[p], sc[s][(p, j)]) for j in range(N)] for p in ids] for s in MEM}


def layout_of(k):
    return None if k is None else k.split("/")[0]


DLAB = {s: -np.ones((P, N), int) for s in MEM}   # pooled DINOv2 cluster of each correct image (-1 = incorrect)
for pi, p in enumerate(ids):
    own, E = [], []
    for s in MEM:
        for j in range(N):
            if COR[s][pi, j]:
                own.append((s, j)); E.append(emb[s][(p, j)])
    if E:
        cl = cluster_labels(np.stack(E), a_.tau)
        for (s, j), c in zip(own, cl):
            DLAB[s][pi, j] = c


def distinct(labels, k=K, n=N):
    """unbiased expected number of distinct modes among k of the n images (labels: list, None/-1 = not correct)."""
    cnt = {}
    for x in labels:
        if x is not None and x != -1:
            cnt[x] = cnt.get(x, 0) + 1
    return float(sum(1 - comb(n - c, k) / comb(n, k) for c in cnt.values()))


DC = {d: {s: np.array([distinct(f(s, pi)) for pi in range(P)]) for s in MEM} for d, f in (
    ("main", lambda s, pi: KEY[s][pi]), ("layout", lambda s, pi: [layout_of(x) for x in KEY[s][pi]]),
    ("dinov2", lambda s, pi: list(DLAB[s][pi])))}
ACC = {s: COR[s].mean(1) for s in MEM}
ACCST = {s: CST[s].mean(1) for s in MEM}
rng = np.random.default_rng(0)


def boot_idx(mask):
    w = np.where(mask)[0]
    return [w[rng.integers(0, len(w), len(w))] for _ in range(a_.B)]


BI = {c: boot_idx(cat == c) for c in CATS}
BI["all"] = boot_idx(np.ones(P, bool))
CATM = {c: cat == c for c in CATS}
CATM["all"] = np.ones(P, bool)


def mci(x, c):
    """mean and 95% CI over prompts of the per-prompt array x on category c."""
    bs = [x[i].mean() for i in BI[c]]
    return [float(x[CATM[c]].mean()), float(np.quantile(bs, 0.025)), float(np.quantile(bs, 0.975))]


R = dict(P=P, ids=ids, n_seeds=N, k=K, tau=a_.tau, members=MEM, n_per_cat={c: int(CATM[c].sum()) for c in CATS},
         variant_mapping_mismatches=mism)

# ------------------------------------------------------------------ A. by category
A = {}
for c in CATS + ["all"]:
    A[c] = {}
    for s in SHOW:
        e = dict(acc=mci(ACC[s], c), acc_softtifa=mci(ACCST[s], c), **{f"dc_{d}": mci(DC[d][s], c) for d in DC})
        if s != "tuned":
            e["d_acc"] = mci(ACC[s] - ACC["tuned"], c)
            e["d_acc_softtifa"] = mci(ACCST[s] - ACCST["tuned"], c)
            for d in DC:
                e[f"d_dc_{d}"] = mci(DC[d][s] - DC[d]["tuned"], c)
        A[c][s] = e
    # LoRA-strength recovery: pv1@0.75 - pv1 accuracy
    A[c]["recovery_pv1@0.75_minus_pv1"] = mci(ACC["pv1@0.75"] - ACC["pv1"], c)
    A[c]["recovery_pv1@0.5_minus_pv1"] = mci(ACC["pv1@0.5"] - ACC["pv1"], c)
    A[c]["alpha_only_L@0.75_minus_tuned"] = mci(ACC["L@0.75"] - ACC["tuned"], c)
R["A_by_category"] = A
# reconciliation: tuned accuracy on all 32 of its seeds (the preliminary category numbers used this reference)
_t32 = np.array([[bool(sc["tuned"][(p, j)]["correct"]) for j in range(32)] for p in ids]).mean(1)
R["A_tuned_acc_32seeds"] = {c: float(_t32[CATM[c]].mean()) for c in CATS + ["all"]}
R["A_d_acc_vs_tuned32"] = {c: {s: float((ACC[s] - _t32)[CATM[c]].mean()) for s in ("pv1", "pv1@0.75", "pv3")} for c in CATS + ["all"]}

# ------------------------------------------------------------------ B. by suffix attribute (transparent keyword lexicon)
COLOURS = ["red", "orange", "yellow", "green", "blue", "purple", "pink", "brown", "black", "white", "gray", "grey", "golden", "gold",
           "silver", "beige", "tan", "teal", "turquoise", "violet", "magenta", "cyan", "navy", "maroon", "crimson", "scarlet", "amber",
           "ivory", "cream", "olive", "lime", "lavender", "indigo", "emerald", "roan", "charcoal", "copper", "bronze", "burgundy", "ruby",
           "sapphire", "chestnut", "coral", "mint", "khaki", "rust", "jet", "pearl"]
# phrases that contain a colour word but describe the whole image or the scene, removed before the object-colour test
NOT_OBJ_COLOUR = [r"black[- ]and[- ]white", r"golden hour", r"golden light", r"golden glow", r"(?:%s) (?:backdrop|background|wall|sky|curtain|rug|"
                  r"light|lighting|lights|glow|tones?|hues?|sunlight|walls|floor|surface|fabric|cloth|sand|water|smoke|fog|mist|haze|neon)" % "|".join(COLOURS)]
LEX = {
    "setting": [r"against", r"backdrop", r"background", r"outdoors?", r"outside", r"indoors?", r"interior", r"room", r"wall", r"landscape",
                r"sky", r"desert", r"snowy", r"snow", r"setting", r"set (?:in|against)", r"studio", r"lake", r"mountains?", r"underwater",
                r"warehouse", r"space", r"cave", r"barn", r"valley", r"waterfall", r"loft", r"hallway", r"cabin", r"workshop", r"greenhouse",
                r"courtyard", r"rainforest", r"ocean", r"sea", r"river", r"riverbank", r"countryside", r"hill", r"cliff", r"industrial", r"rustic",
                r"winter", r"autumn", r"rain", r"rainy", r"thunderstorm", r"storm", r"fog", r"foggy", r"mist", r"misty", r"steam", r"open air",
                r"home", r"apartment", r"attic", r"basement", r"yard", r"backyard", r"hospital", r"factory", r"nature", r"floor", r"surface",
                r"brick", r"concrete", r"wooden", r"curtain", r"rug", r"dewdrops", r"leaves", r"ground", r"water", r"oasis", r"cluttered"],
    "lighting": [r"light", r"lighting", r"lights", r"lit", r"sunlight", r"daylight", r"sunlit", r"dusk", r"dawn", r"sunset", r"sunrise",
                 r"twilight", r"night", r"nighttime", r"morning", r"evening", r"afternoon", r"midday", r"noon", r"shadows?", r"backlit",
                 r"backlighting", r"glow", r"glowing", r"high-key", r"low-key", r"candlelight", r"moonlight", r"silhouetted?", r"overcast",
                 r"golden hour", r"neon", r"dim", r"dimly", r"harsh", r"fluorescent", r"illuminated", r"spotlight", r"sun", r"shade"],
    "style": [r"film", r"photograph", r"photography", r"photo", r"vintage", r"bokeh", r"focus", r"blurred", r"blur", r"exposure", r"lens",
              r"sepia", r"grayscale", r"greyscale", r"black[- ]and[- ]white", r"monochrome", r"painting", r"painted", r"watercolou?r",
              r"illustration", r"minimalist", r"abstract", r"pastel", r"vibrant", r"tones?", r"hues?", r"contrast", r"motion", r"cinematic",
              r"hdr", r"filmed", r"captured", r"style", r"retro", r"polaroid", r"grainy", r"grain", r"saturated", r"muted", r"surreal",
              r"dreamy", r"cold-toned", r"warm-toned", r"high-resolution", r"detailed", r"sharp", r"texture", r"textured", r"matte", r"glossy",
              r"metallic", r"camera", r"shot on", r"render", r"rendered", r"3d", r"cartoon", r"sketch", r"artistic", r"magazine"],
    "view:close-up": [r"close-up", r"closeup", r"close up", r"macro", r"extreme close", r"detail shot", r"details"],
    "view:wide": [r"wide shot", r"wide-angle", r"wide angle", r"wide view", r"panoramic", r"long shot", r"full shot", r"distant"],
    "view:aerial/high": [r"aerial", r"high-angle", r"high angle", r"bird'?s[- ]eye", r"top-down", r"overhead view", r"from overhead", r"drone"],
    "view:low-angle": [r"low-angle", r"low angle", r"worm'?s[- ]eye", r"from (?:below|the ground)"],
    "view:side/profile": [r"side view", r"side profile", r"profile", r"side angle", r"three-quarter", r"front view", r"rear view"],
    "view:composition": [r"composition", r"framing", r"framed", r"centered", r"off-center", r"symmetrical", r"asymmetrical", r"asymmetric",
                         r"rule of thirds", r"perspective", r"angle", r"view", r"shot"],
}
VIEW = [f for f in LEX if f.startswith("view:")]
FAMS = ["setting", "lighting", "style"] + VIEW + ["object colour"]


def _w(pat):
    return re.compile(r"(?<![a-z])(?:" + pat + r")(?![a-z])")


LEXC = {f: [_w(x) for x in v] for f, v in LEX.items()}
NOC = [_w(x) for x in NOT_OBJ_COLOUR]
COLC = _w("|".join(COLOURS))


def tag(pid, sfx):
    """families of one suffix (multi-label). view:composition only when no specific view family fired (its words are generic)."""
    if sfx is None:
        return ["none"]
    s = sfx.lower()
    out = [f for f in LEX if f != "view:composition" and any(r.search(s) for r in LEXC[f])]
    if not any(f in out for f in VIEW) and any(r.search(s) for r in LEXC["view:composition"]):
        out.append("view:composition")
    s2 = s
    for r in NOC:
        s2 = r.sub(" ", s2)
    named = {r["class"] for r in meta[pid]["include"]}
    if COLC.search(s2) or any(re.search(r"(?<![a-z])the " + re.escape(c) + r"s?(?:'s)? (?:is|are|has)", s) for c in named):
        out.append("object colour")
    return out or ["other"]


json.dump(dict(lexicon=LEX, colour_words=COLOURS, not_object_colour_phrases=NOT_OBJ_COLOUR,
               rule="multi-label; view:composition only if no specific view family fires; object colour = a colour word outside the "
                    "not-object phrases, or 'the <named class> is/are/has ...'; padded original prompt = none; nothing fired = other"),
          open(os.path.join(a_.out, "lexicon.json"), "w"), indent=1)

TUNED_KEYS = [set(x for x in KEY["tuned"][pi] if x is not None) for pi in range(P)]
TUNED_LAY = [set(layout_of(x) for x in TUNED_KEYS[pi]) for pi in range(P)]


def novelty(pi, k):
    """correct image's main mode vs the tuned model's 16 images: 'in tuned' | 'colour-only' (layout seen in tuned) | 'new layout'."""
    if k in TUNED_KEYS[pi]:
        return "in tuned"
    return "colour-only" if layout_of(k) in TUNED_LAY[pi] else "new layout"


def img_table(s):
    rows = []
    for pi, p in enumerate(ids):
        for j in range(N):
            sx = suffix(p, s, j)
            rows.append(dict(pi=pi, j=j, cat=cat[pi], fams=tag(p, sx), sfx=sx, nwords=0 if sx is None else len(sx.split()),
                             cor=bool(COR[s][pi, j]), cst=bool(CST[s][pi, j]), cor_t=bool(COR["tuned"][pi, j]),
                             nov=novelty(pi, KEY[s][pi][j]) if COR[s][pi, j] else None))
    return rows


IMG = {s: img_table(s) for s in REWRITE}
# print the lexicon tagging on a sample for transparency
smp = np.random.default_rng(1)
ex = [IMG["pv1"][i] for i in smp.choice(len(IMG["pv1"]), 25, replace=False)] + [IMG["pv3"][i] for i in smp.choice(len(IMG["pv3"]), 10, replace=False)]
R["lexicon_examples"] = [[r["sfx"], r["fams"]] for r in ex]
for r in ex:
    print(f"  [{', '.join(r['fams'])}]  {r['sfx']}")


def fam_stats(rows, fam, catset=None):
    """image-level accuracy of images whose suffix has family fam, minus the same prompt's tuned accuracy (16 seeds);
    novelty shares among its correct images; cluster bootstrap over prompts."""
    sel = [r for r in rows if fam in r["fams"] and (catset is None or r["cat"] in catset)]
    if not sel:
        return None
    pis = np.array([r["pi"] for r in sel])
    d = np.array([r["cor"] - ACC["tuned"][r["pi"]] for r in sel], float)
    dst = np.array([r["cst"] - ACCST["tuned"][r["pi"]] for r in sel], float)
    cor = np.array([r["cor"] for r in sel])
    nov = np.array([r["nov"] or "" for r in sel])
    up = np.unique(pis)
    by = {u: np.where(pis == u)[0] for u in up}
    bd, bc, bn = [], [], []
    for _ in range(a_.B):
        ii = np.concatenate([by[u] for u in up[rng.integers(0, len(up), len(up))]])
        bd.append(d[ii].mean())
        bc.append(np.mean(nov[ii][cor[ii]] == "colour-only") if cor[ii].any() else np.nan)
        bn.append(np.mean(nov[ii][cor[ii]] == "new layout") if cor[ii].any() else np.nan)
    q = lambda x: [float(np.nanquantile(x, 0.025)), float(np.nanquantile(x, 0.975))]  # noqa: E731
    nc = max(int(cor.sum()), 1)
    return dict(n_img=len(sel), n_prompts=int(len(up)), acc=float(cor.mean()), d_acc=float(d.mean()), d_acc_ci=q(bd),
                d_acc_softtifa=float(dst.mean()),
                share_in_tuned=float(np.sum(nov == "in tuned") / nc), share_colour_only=float(np.sum(nov == "colour-only") / nc),
                share_colour_only_ci=q(bc), share_new_layout=float(np.sum(nov == "new layout") / nc), share_new_layout_ci=q(bn))


Bres = {}
for s in REWRITE:
    Bres[s] = {"_all_": {f: fam_stats(IMG[s], f) for f in FAMS + ["none", "other"]}}
    for c in CATS:
        Bres[s][c] = {f: fam_stats(IMG[s], f, {c}) for f in FAMS + ["none"]}
    Bres[s]["family_rates"] = {f: float(np.mean([f in r["fams"] for r in IMG[s]])) for f in FAMS + ["none", "other"]}
    # open-colour prompts only: the only prompts where a colour-only new mode is possible under the main definition
    Bres[s]["_open_"] = {f: fam_stats(IMG[s], f, {"single_object", "two_object", "counting", "position"}) for f in FAMS + ["none", "other"]}


def ols_fam(rows, catset=None):
    """linear probability model: correct_img - tuned_acc(prompt) ~ sum_f beta_f [f in suffix] (+ intercept = no-family baseline);
    disentangles co-occurring families. Cluster bootstrap CI over prompts."""
    sel = [r for r in rows if catset is None or r["cat"] in catset]
    fams = [f for f in FAMS if sum(f in r["fams"] for r in sel) >= 30]
    X = np.array([[1.0] + [float(f in r["fams"]) for f in fams] for r in sel])
    y = np.array([r["cor"] - ACC["tuned"][r["pi"]] for r in sel], float)
    pis = np.array([r["pi"] for r in sel])
    up = np.unique(pis)
    by = {u: np.where(pis == u)[0] for u in up}
    b0 = np.linalg.lstsq(X, y, rcond=None)[0]
    bs = []
    for _ in range(min(a_.B, 1000)):
        ii = np.concatenate([by[u] for u in up[rng.integers(0, len(up), len(up))]])
        bs.append(np.linalg.lstsq(X[ii], y[ii], rcond=None)[0])
    bs = np.array(bs)
    return {nm: dict(beta=float(b0[i]), ci=[float(np.quantile(bs[:, i], 0.025)), float(np.quantile(bs[:, i], 0.975))], n=int(X[:, i].sum()))
            for i, nm in enumerate(["intercept"] + fams)}


Bols = {s: {"_all_": ols_fam(IMG[s]), **{c: ols_fam(IMG[s], {c}) for c in ("counting", "position", "two_object")}} for s in ("pv1", "pv3", "pv1@0.75")}
R["B_by_family"] = Bres
R["B_ols"] = Bols

# ------------------------------------------------------------------ C. openness
OPEN = np.array([not any("color" in r for r in meta[p]["include"]) for p in ids])
CATM["open"], CATM["fixed"] = OPEN, ~OPEN
BI["open"], BI["fixed"] = boot_idx(OPEN), boot_idx(~OPEN)
Cres = {}
for grp in ("open", "fixed"):
    Cres[grp] = dict(n=int(CATM[grp].sum()), cats={c: int(((cat == c) & CATM[grp]).sum()) for c in CATS})
    for s in ("pv1", "pv1@0.75", "pv1@0.5", "pv3", "L@0.75"):
        Cres[grp][s] = {**{f"d_dc_{d}": mci(DC[d][s] - DC[d]["tuned"], grp) for d in DC}, "d_acc": mci(ACC[s] - ACC["tuned"], grp),
                        "dc_main": mci(DC["main"][s], grp), "dc_layout": mci(DC["layout"][s], grp)}
    Cres[grp]["tuned"] = {"dc_main": mci(DC["main"]["tuned"], grp), "dc_layout": mci(DC["layout"]["tuned"], grp), "acc": mci(ACC["tuned"], grp)}
# within open-colour prompts: share of pv1's gain in main distinct that is colour (main gain - layout gain)
R["C_openness"] = Cres

# ------------------------------------------------------------------ D. suffix length and n valid variants
from scipy.stats import spearmanr  # noqa: E402

Dres = {}
for s, v in REWRITE.items():
    nvalid = np.array([VAR[v][p]["n_valid_llm"] for p in ids])
    nrej = np.array([len(VAR[v][p]["rejected"]) for p in ids])
    mlen = np.array([np.mean([r["nwords"] for r in IMG[s][pi * N:(pi + 1) * N] if r["sfx"] is not None] or [0]) for pi in range(P)])
    y = dict(d_acc=ACC[s] - ACC["tuned"], d_dc_main=DC["main"][s] - DC["main"]["tuned"], d_dc_layout=DC["layout"][s] - DC["layout"]["tuned"])
    Dres[s] = dict(n_valid_dist={int(a): int(b) for a, b in zip(*np.unique(nvalid, return_counts=True))},
                   n_rejected_mean=float(nrej.mean()), n_rejected_capped_at_40=int((nrej >= 40).sum()), mean_suffix_words=float(mlen.mean()))
    for xn, x in (("mean_suffix_words", mlen), ("n_rejected", nrej), ("n_valid_llm", nvalid)):
        for yn, yy in y.items():
            rho = spearmanr(x, yy).statistic
            bs = [spearmanr(x[i], yy[i]).statistic for i in BI["all"][:1000]]
            Dres[s][f"rho[{xn},{yn}]"] = [float(rho), float(np.nanquantile(bs, 0.025)), float(np.nanquantile(bs, 0.975))]
            # within-category (partial out category: rank-correlate category-demeaned values)
            xd = x - np.array([x[cat == c].mean() for c in cat]); yd = yy - np.array([yy[cat == c].mean() for c in cat])
            Dres[s][f"rho_within_cat[{xn},{yn}]"] = float(spearmanr(xd, yd).statistic)
    # image level: suffix length bins vs accuracy minus tuned
    rows = [r for r in IMG[s] if r["sfx"] is not None]
    bins = [(1, 4), (5, 8), (9, 12), (13, 99)]
    Dres[s]["img_len_bins"] = {f"{lo}-{hi}": dict(n=len(rr), d_acc=float(np.mean([r["cor"] - ACC["tuned"][r["pi"]] for r in rr])))
                               for lo, hi in bins for rr in [[r for r in rows if lo <= r["nwords"] <= hi]] if rr}
    # padded (original prompt) vs suffix images in the same member
    pad = [r for r in IMG[s] if r["sfx"] is None]
    Dres[s]["padded_images"] = dict(n=len(pad), d_acc=float(np.mean([r["cor"] - ACC["tuned"][r["pi"]] for r in pad])) if pad else None)
R["D_length_validity"] = Dres

# ------------------------------------------------------------------ E. detector vs Soft-TIFA
Eres = {}
for s in ["tuned", "pv1", "pv1@0.75", "pv1@0.5", "pv3", "L@0.75", "L@0.5", "base"]:
    g, t = COR[s].ravel(), CST[s].ravel()
    e = dict(det_rej_st_acc=float(np.mean(~g & t)), det_acc_st_rej=float(np.mean(g & ~t)), agree=float(np.mean(g == t)),
             acc_det=float(g.mean()), acc_st=float(t.mean()))
    e["per_cat"] = {c: dict(det_rej_st_acc=float(np.mean(~COR[s][CATM[c]] & CST[s][CATM[c]])),
                            det_acc_st_rej=float(np.mean(COR[s][CATM[c]] & ~CST[s][CATM[c]]))) for c in CATS}
    x = (~COR[s] & CST[s]).mean(1) - (~COR["tuned"] & CST["tuned"]).mean(1)
    e["d_det_rej_st_acc_vs_tuned"] = mci(x, "all")
    Eres[s] = e
for s in REWRITE:
    Eres[s]["by_family"] = {}
    for f in FAMS + ["none"]:
        rr = [r for r in IMG[s] if f in r["fams"]]
        if len(rr) >= 30:
            # same-seed tuned image as reference
            Eres[s]["by_family"][f] = dict(n=len(rr), det_rej_st_acc=float(np.mean([(not r["cor"]) and r["cst"] for r in rr])),
                                           tuned_same_seed=float(np.mean([(not COR["tuned"][r["pi"], r["j"]]) and CST["tuned"][r["pi"], r["j"]] for r in rr])))
R["E_detector_vs_softtifa"] = Eres
prov.stamp(R, __file__)
json.dump(R, open(os.path.join(a_.out, "ablation.json"), "w"), indent=1, default=float)

# ------------------------------------------------------------------ tables
f2 = lambda x: f"{x[0]:.2f} [{x[1]:.2f}, {x[2]:.2f}]"  # noqa: E731
fs = lambda x: f"{x[0]:+.2f} [{x[1]:+.2f}, {x[2]:+.2f}]"  # noqa: E731
fp = lambda x: f"{100 * x[0]:.1f}"  # noqa: E731
fdp = lambda x: f"{100 * x[0]:+.1f} [{100 * x[1]:+.1f}, {100 * x[2]:+.1f}]"  # noqa: E731
L = [f"# WS-R2 rewrite ablation tables (P = {P}, n = {N} seeds, k = {K}, B = {a_.B}; code sha {R['code_sha']['combined'][:12]})", ""]
L += ["## A1. Accuracy (GenEval detector, %) and change vs tuned (pts, 95% CI)", "",
      "| category | n | tuned | " + " | ".join(SHOW[1:]) + " |", "|---" * (len(SHOW) + 2) + "|"]
for c in CATS + ["all"]:
    L.append(f"| {c} | {CATM[c].sum()} | {fp(A[c]['tuned']['acc'])} | " + " | ".join(f"{fp(A[c][s]['acc'])} ({fdp(A[c][s]['d_acc'])})" for s in SHOW[1:]) + " |")
L += ["", "LoRA-strength recovery of rewrite accuracy (pts): pv1@0.75 − pv1 | pv1@0.5 − pv1 | L@0.75 − tuned (no rewrite)", "",
      "| category | pv1@0.75 − pv1 | pv1@0.5 − pv1 | L@0.75 − tuned |", "|---|---|---|---|"]
for c in CATS + ["all"]:
    L.append(f"| {c} | {fdp(A[c]['recovery_pv1@0.75_minus_pv1'])} | {fdp(A[c]['recovery_pv1@0.5_minus_pv1'])} | {fdp(A[c]['alpha_only_L@0.75_minus_tuned'])} |")
for d in DC:
    L += ["", f"## A2-{d}. Expected distinct correct images at k = {K} ({d}); cell: value (change vs tuned, 95% CI)", "",
          "| category | tuned | " + " | ".join(SHOW[1:]) + " |", "|---" * (len(SHOW) + 1) + "|"]
    for c in CATS + ["all"]:
        L.append(f"| {c} | {A[c]['tuned'][f'dc_{d}'][0]:.2f} | " + " | ".join(f"{A[c][s][f'dc_{d}'][0]:.2f} ({fs(A[c][s][f'd_dc_{d}'])})" for s in SHOW[1:]) + " |")
L += ["", "## A3. Soft-TIFA accuracy change vs tuned (pts)", "", "| category | tuned | " + " | ".join(SHOW[1:]) + " |", "|---" * (len(SHOW) + 1) + "|"]
for c in CATS + ["all"]:
    L.append(f"| {c} | {fp(A[c]['tuned']['acc_softtifa'])} | " + " | ".join(fdp(A[c][s]['d_acc_softtifa']) for s in SHOW[1:]) + " |")
for s in ("pv1", "pv3"):
    L += ["", f"## B-{s}. Suffix families (all categories): image accuracy − same prompt's tuned accuracy (pts); novelty of the correct images' main modes vs tuned's 16 images", "",
          "| family | images (rate) | prompts | acc | Δacc det | Δacc Soft-TIFA | in tuned | colour-only new | new layout |", "|---|---|---|---|---|---|---|---|---|"]
    for f in FAMS + ["none", "other"]:
        x = Bres[s]["_all_"][f]
        if x:
            L.append(f"| {f} | {x['n_img']} ({100 * Bres[s]['family_rates'][f]:.0f}%) | {x['n_prompts']} | {100 * x['acc']:.1f} | {100 * x['d_acc']:+.1f} "
                     f"[{100 * x['d_acc_ci'][0]:+.1f}, {100 * x['d_acc_ci'][1]:+.1f}] | {100 * x['d_acc_softtifa']:+.1f} | {100 * x['share_in_tuned']:.0f}% | "
                     f"{100 * x['share_colour_only']:.0f}% | {100 * x['share_new_layout']:.0f}% |")
    L += ["", f"Open-colour prompts only (single_object, two_object, counting, position; {s}):", "",
          "| family | images | Δacc det | in tuned | colour-only new [CI] | new layout [CI] |", "|---|---|---|---|---|---|"]
    for f in FAMS + ["none", "other"]:
        x = Bres[s]["_open_"][f]
        if x and x["n_img"] >= 20:
            L.append(f"| {f} | {x['n_img']} | {100 * x['d_acc']:+.1f} [{100 * x['d_acc_ci'][0]:+.1f}, {100 * x['d_acc_ci'][1]:+.1f}] | {100 * x['share_in_tuned']:.0f}% | "
                     f"{100 * x['share_colour_only']:.0f}% [{100 * x['share_colour_only_ci'][0]:.0f}, {100 * x['share_colour_only_ci'][1]:.0f}] | "
                     f"{100 * x['share_new_layout']:.0f}% [{100 * x['share_new_layout_ci'][0]:.0f}, {100 * x['share_new_layout_ci'][1]:.0f}] |")
    L += ["", f"Per category Δacc (pts) by family ({s}); n images in parentheses", "", "| family | " + " | ".join(CATS) + " |", "|---" * (len(CATS) + 1) + "|"]
    for f in FAMS + ["none"]:
        L.append(f"| {f} | " + " | ".join((f"{100 * x['d_acc']:+.1f} [{100 * x['d_acc_ci'][0]:+.0f}, {100 * x['d_acc_ci'][1]:+.0f}] ({x['n_img']})" if x and x["n_img"] >= 20 else "--")
                                         for c in CATS for x in [Bres[s][c][f]]) + " |")
for s in ("pv1", "pv3", "pv1@0.75"):
    L += ["", f"## B-OLS-{s}. Linear probability model, Δacc (pts) per family, jointly fitted (intercept = suffix with none of the fitted families / padded)", "",
          "| term | all | counting | position | two_object |", "|---|---|---|---|---|"]
    terms = list(Bols[s]["_all_"].keys())
    for t in terms:
        L.append(f"| {t} | " + " | ".join((f"{100 * Bols[s][c][t]['beta']:+.1f} [{100 * Bols[s][c][t]['ci'][0]:+.0f}, {100 * Bols[s][c][t]['ci'][1]:+.0f}] (n={Bols[s][c][t]['n']})"
                                           if t in Bols[s][c] else "--") for c in ("_all_", "counting", "position", "two_object")) + " |")
L += ["", "## C. Openness: change vs tuned in distinct correct at k (main / layout / dinov2) and accuracy", ""]
for grp in ("open", "fixed"):
    L.append(f"- **{grp} colours** (n = {Cres[grp]['n']}; {Cres[grp]['cats']}): tuned main {Cres[grp]['tuned']['dc_main'][0]:.2f}, layout {Cres[grp]['tuned']['dc_layout'][0]:.2f}")
    for s in ("pv1", "pv1@0.75", "pv1@0.5", "pv3", "L@0.75"):
        x = Cres[grp][s]
        L.append(f"  - {s}: main {fs(x['d_dc_main'])}, layout {fs(x['d_dc_layout'])}, dinov2 {fs(x['d_dc_dinov2'])}, Δacc {fdp(x['d_acc'])}")
L += ["", "## D. Suffix length / validity (Spearman over prompts, 95% CI; within-category rho in brackets)", ""]
for s in ("pv1", "pv3"):
    x = Dres[s]
    L.append(f"- **{s}**: n_valid {x['n_valid_dist']}; mean rejected {x['n_rejected_mean']:.1f} (capped at 40 for {x['n_rejected_capped_at_40']} prompts); mean suffix {x['mean_suffix_words']:.1f} words")
    for k_, v_ in x.items():
        if k_.startswith("rho["):
            L.append(f"  - {k_}: {v_[0]:+.2f} [{v_[1]:+.2f}, {v_[2]:+.2f}] (within-cat {x['rho_within_cat' + k_[3:]]:+.2f})")
    L.append(f"  - image-level Δacc by suffix length: " + ", ".join(f"{b}: {100 * v['d_acc']:+.1f} (n={v['n']})" for b, v in x["img_len_bins"].items())
             + f"; padded original prompt: {x['padded_images']}")
L += ["", "## E. Detector vs Soft-TIFA (image level)", "", "| member | acc det | acc ST | det rejects & ST accepts | det accepts & ST rejects | Δ(det-rej&ST-acc) vs tuned, per prompt |",
      "|---|---|---|---|---|---|"]
for s, e in Eres.items():
    L.append(f"| {s} | {100 * e['acc_det']:.1f} | {100 * e['acc_st']:.1f} | {100 * e['det_rej_st_acc']:.1f} | {100 * e['det_acc_st_rej']:.1f} | {fdp(e['d_det_rej_st_acc_vs_tuned'])} |")
L += ["", "Per category, % det-rejects & ST-accepts: " + "; ".join(f"{s}: " + ", ".join(f"{c} {100 * Eres[s]['per_cat'][c]['det_rej_st_acc']:.1f}" for c in CATS) for s in ("tuned", "pv1", "pv3", "pv1@0.75"))]
for s in ("pv1", "pv3"):
    L += ["", f"By family ({s}): % det-rejects & ST-accepts (same-seed tuned image): " + ", ".join(
        f"{f} {100 * v['det_rej_st_acc']:.1f} ({100 * v['tuned_same_seed']:.1f})" for f, v in Eres[s]["by_family"].items())]
L += ["", "Reconciliation: tuned accuracy on its 32 seeds " + ", ".join(f"{c} {100 * v:.1f}" for c, v in R["A_tuned_acc_32seeds"].items())
      + "; Δacc vs tuned-32 (pts): " + "; ".join(f"{c}: " + ", ".join(f"{s} {100 * v:+.1f}" for s, v in d.items()) for c, d in R["A_d_acc_vs_tuned32"].items())]
open(os.path.join(a_.out, "tables.md"), "w").write("\n".join(L) + "\n")
print("\n".join(L))

# ------------------------------------------------------------------ figure: per-category accuracy change and distinct-correct change
import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

COL = {"pv1": "#2a78d6", "pv1@0.75": "#eb6834", "pv3": "#1baf7a"}   # reference categorical slots 1-3, fixed order
LBL = {"pv1": "rewrites (pv1)", "pv1@0.75": "rewrites + LoRA 0.75 (MOSAIC view a)", "pv3": "colour-free rewrites (pv3)"}
fig, axs = plt.subplots(1, 3, figsize=(12, 4.0), sharey=True)
y = np.arange(len(CATS))
for ax, (key, ttl, sc_) in zip(axs, (("d_acc", "accuracy change vs tuned (pts)", 100), ("d_dc_main", "Δ distinct correct @8, main", 1),
                                    ("d_dc_layout", "Δ distinct correct @8, layout only", 1))):
    for i, s in enumerate(COL):
        v = np.array([A[c][s][key] for c in CATS]) * sc_
        ax.errorbar(v[:, 0], y + (i - 1) * 0.22, xerr=[v[:, 0] - v[:, 1], v[:, 2] - v[:, 0]], fmt="o", ms=5, lw=1.5, capsize=0,
                    color=COL[s], label=LBL[s])
    ax.axvline(0, color="#52514e", lw=0.8)
    ax.set_title(ttl, fontsize=10, color="#0b0b0b")
    ax.grid(axis="x", color="#e6e5e1", lw=0.6)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
axs[0].set_yticks(y, CATS)
axs[0].invert_yaxis()
h, l_ = axs[0].get_legend_handles_labels()
fig.legend(h, l_, fontsize=9, frameon=False, loc="lower center", ncol=3)
fig.tight_layout(rect=(0, 0.08, 1, 1))
fig.savefig(os.path.join(a_.out, "fig_by_category.png"), dpi=150, facecolor="#fcfcfb")
print("[R2] wrote", a_.out)
