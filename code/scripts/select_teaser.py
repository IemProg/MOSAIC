"""Select the Fig. 1 teaser example from the scored pilot (figures agent, 2026-10-24).

Runs at the end of the pilot analysis (called from scripts/pilot_report.py) or by hand:
    cd code && PYTHONPATH=. python scripts/select_teaser.py

For every scored (benchmark, prompt) and every disjoint quartet of paired seeds (j = 0-3, 4-7, ...)
it builds the three 2x2 grids of the teaser -- base, reward LoRA, MOSAIC (per-seed choice, 2 LoRA +
2 base, the choice maximising #correct then #modes then #correct base tiles) -- and keeps quartets with
  (i)   LoRA quartet shares one composition: mean pairwise DINOv2 cosine >= the 80th percentile of all
        LoRA quartets of that benchmark, AND either >= 2 LoRA images fail with the SAME error (GenEval
        `reason` string / OCR normalised text) or all 4 LoRA images are correct;
  (ii)  MOSAIC has STRICTLY more correct images than the LoRA grid AND strictly more distinct correct
        modes (lead, 2026-10-24; earlier rule allowed equal counts with +2 modes) (frozen mode protocol v1, configs/modes.yaml; labels pooled over all n images
        of both members, DINOv2 component when configs/modes_calibrated.json and embeddings exist);
  (iii) unambiguous verdicts (heuristic): OCR -- correct tiles exact (reward 1.0), wrong tiles
        reward <= 0.75 (no near-miss spellings); GenEval -- no colour-based failure in any shown tile and
        every detection of a named class in the shown tiles has confidence >= 0.45.
Ranking: (correct_MOSAIC - correct_LoRA, distinct-mode gap, LoRA DINOv2 similarity), ties -> simpler
prompt (OCR target <= 20 chars; GenEval tag counting > position > color_attr > two_object > colors).
One quartet per prompt. If fewer than 5 quartets pass (i)-(iii), the list is filled with the best
failing ones, flagged with the criteria they miss.

Writes results/pilot/teaser/candidates.json (make_teaser.py grid schema + diagnostics, best first) and
MOSAIC/figures/previews/teaser_top{1..5}.png. make_teaser.py uses candidates[0] unless
results/pilot/teaser/grid.json exists (manual choice: copy the chosen candidate's "grid" there).
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from collections import defaultdict
from itertools import combinations

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from mosaic import modes as md                       # noqa: E402
from mosaic.embed import load_emb                    # noqa: E402
from mosaic.io import load_prompts, read_jsonl        # noqa: E402
from mosaic.paths import ROOT, run_dir                # noqa: E402

RUNS = [  # (family, LoRA member, bench, scorer)
    ("sd35m", "geneval_kl", "geneval200", "geneval"),
    ("sd35m", "text_kl", "ocr150", "ocr"),
]
OUT = os.path.join(ROOT, "results", "pilot", "teaser")
PREV = os.path.join(ROOT, "MOSAIC", "figures", "previews")
FIGURES_PY = os.environ.get("FIGURES_PYTHON", sys.executable)
TAG_RANK = {"counting": 0, "position": 1, "color_attr": 2, "two_object": 3, "colors": 4, "single_object": 6}
N_TOP = 5


def _scores(fam, mem, bench, kind):
    p = os.path.join(run_dir(fam, mem, bench), f"scores_{kind}.jsonl")
    return {(r["id"], r["j"]): r for r in read_jsonl(p)} if os.path.exists(p) else {}


def _index(fam, mem, bench):
    d = os.path.join(run_dir(fam, mem, bench), "index")
    out = {}
    if os.path.isdir(d):
        for f in sorted(os.listdir(d)):
            for r in read_jsonl(os.path.join(d, f)):
                out[(r["id"], r["j"])] = r["path"]
    return out


def _err_key(row, kind):
    return row.get("reason", "") if kind == "geneval" else row.get("key", "")


def _clear(row, meta, kind):
    """Heuristic: is the verifier's verdict on this tile visually unambiguous?"""
    if kind == "ocr":
        return row.get("reward", 0) >= 0.999 if row["correct"] else row.get("reward", 0) <= 0.75
    if not row["correct"] and "color" in row.get("reason", "").lower():
        return False
    named = {r["class"] for r in meta.get("include", [])}
    for c in named:
        for b in row.get("dets", {}).get(c, []):
            if len(b) > 4 and b[4] < 0.45:
                return False
    return True


def _mos_assign(L, B, lab_L, lab_B):
    """Per-seed member choice, forced 2+2: max #correct, then #modes, then #correct base tiles."""
    best = None
    for nl in (2,):   # forced 2+2, as in results/teaser_mining/REPORT.md
        for lpos in combinations(range(4), nl):
            rows = [(L[t], lab_L[t]) if t in lpos else (B[t], lab_B[t]) for t in range(4)]
            v = (sum(r["correct"] for r, _ in rows), len({l for _, l in rows if l >= 0}), nl == 2,
                 sum(r["correct"] for t, (r, _) in enumerate(rows) if t not in lpos))
            if best is None or v > best[0]:
                best = (v, ["L" if t in lpos else "B" for t in range(4)])
    (c, m, _, cb), a = best
    return (c, m, cb), a


_EMB = {}


def _embed_paths(paths):
    """DINOv2 CLS embeddings on CPU for sources without emb_dinov2.npz (teaser mining)."""
    todo = [p for p in paths if p not in _EMB]
    if todo:
        import torch
        from PIL import Image
        from transformers import AutoImageProcessor, AutoModel
        if "model" not in _EMB:
            os.environ.setdefault("HF_HUB_OFFLINE", "1")
            _EMB["proc"] = AutoImageProcessor.from_pretrained("facebook/dinov2-base")
            _EMB["model"] = AutoModel.from_pretrained("facebook/dinov2-base").eval()
        for i in range(0, len(todo), 16):
            ims = [Image.open(p).convert("RGB") for p in todo[i:i + 16]]
            with torch.no_grad():
                f = _EMB["model"](**_EMB["proc"](images=ims, return_tensors="pt")).last_hidden_state[:, 0]
            f = torch.nn.functional.normalize(f.float(), dim=-1).numpy()
            for p, e in zip(todo[i:i + 16], f):
                _EMB[p] = e
    return np.stack([_EMB[p] for p in paths])


def _short_prompt(meta, maxlen=95):
    p = meta["prompt"]
    if len(p) <= maxlen:
        return p
    tgt = meta.get("target")
    if tgt and tgt in p:
        before = p[:p.index(tgt)].rstrip('"“ ').split()[-5:]
        return "…" + " ".join(before) + " ‘" + tgt + "’…"
    return p[:maxlen].rsplit(" ", 1)[0] + " …"


# ------------------------------------------------------------------ sources
def source_runs(fam, lora, bench, kind, prompts_bench=None, origin="pilot"):
    """Standard layout results/<fam>/<member>/<bench>/{index,scores_<kind>.jsonl,emb_dinov2.npz}."""
    sb, sl = _scores(fam, "base", bench, kind), _scores(fam, lora, bench, kind)
    if not sb or not sl:
        print(f"[select_teaser] {fam}/{bench}: not scored yet, skipped")
        return None
    try:
        meta = {p["id"]: p for p in load_prompts(prompts_bench or bench)}
    except FileNotFoundError:
        meta = {}
    return dict(fam=fam, lora=lora, bench=bench, kind=kind, origin=origin, sb=sb, sl=sl,
                ib=_index(fam, "base", bench), il=_index(fam, lora, bench),
                eb=load_emb(fam, "base", bench, "dinov2"), el=load_emb(fam, lora, bench, "dinov2"),
                tau=md.load_tau(prompts_bench or bench), meta=meta)


MINING = os.path.join(ROOT, "results", "teaser_mining", "candidates.jsonl")


def source_mining():
    """results/teaser_mining/candidates.jsonl (codebase teaser-mining job). Accepted row forms:
    one row per image  {id, j, member ("base" | LoRA tag), path, correct, [kind|bench], [prompt], [reason|key|
    reward|dets|lines|ocr|tag|target|include]}  -- or rows pointing at standard run dirs
    {family, member, bench, kind} (then the standard loader is used). Returns a list of sources."""
    if not os.path.exists(MINING):
        return []
    rows = read_jsonl(MINING)
    if rows and "path" not in rows[0] and "bench" in rows[0]:
        out, seen = [], set()
        for r in rows:
            key = (r.get("family", "sd35m"), r["member"], r["bench"], r.get("kind", "geneval"))
            if key in seen or key[1] == "base":
                continue
            seen.add(key)
            s_ = source_runs(*key, origin="mining")
            if s_:
                out.append(s_)
        return out
    groups = defaultdict(lambda: dict(sb={}, sl={}, ib={}, il={}, meta={}, lora=None))
    for r in rows:
        kind = r.get("kind") or ("ocr" if str(r.get("id", "")).startswith("ocr") or "target" in r else "geneval")
        g = groups[kind]
        k = (r["id"], int(r["j"]))
        if r.get("member", "base") == "base":
            g["sb"][k] = r; g["ib"][k] = r["path"]
        else:
            g["lora"] = r["member"]; g["sl"][k] = r; g["il"][k] = r["path"]
        if r["id"] not in g["meta"]:
            g["meta"][r["id"]] = {f: r[f] for f in ("prompt", "tag", "target", "include", "n_chars") if f in r}
    out = []
    for kind, g in groups.items():
        # fill prompt metadata from the benchmark files when the rows do not carry it
        for b in ("geneval", "ocr", "geneval200", "ocr150"):
            try:
                for p in load_prompts(b):
                    if p["id"] in g["meta"]:
                        g["meta"][p["id"]] = {**p, **g["meta"][p["id"]]}
            except FileNotFoundError:
                pass
        out.append(dict(fam="sd35m", lora=g["lora"], bench="teaser_mining", kind=kind, origin="mining",
                        sb=g["sb"], sl=g["sl"], ib=g["ib"], il=g["il"], eb=None, el=None,
                        tau=None, meta=g["meta"]))
    return out


def candidates_for(src):
    fam, lora, bench, kind = src["fam"], src["lora"], src["bench"], src["kind"]
    sb, sl, ib, il, eb, el, tau, meta = (src[k] for k in ("sb", "sl", "ib", "il", "eb", "el", "tau", "meta"))
    by = defaultdict(set)
    for k in set(sb) & set(sl) & set(ib) & set(il):
        by[k[0]].add(k[1])
    out = []
    for pid, js in by.items():
        js = sorted(js)
        m = meta.get(pid, {"prompt": pid})
        # frozen mode protocol, pooled over all images of both members for this prompt
        if kind == "geneval":
            keyf = lambda r: md.geneval_mode_key(m, r, size=tuple(r.get("size", (512, 512))))
        else:
            keyf = md.ocr_mode_key
        keys = {"L": [keyf(sl[(pid, j)]) for j in js], "B": [keyf(sb[(pid, j)]) for j in js]}
        emb = None
        if kind == "ocr" and tau is not None and el and eb and all((pid, j) in el and (pid, j) in eb for j in js):
            emb = {"L": np.stack([el[(pid, j)] for j in js]), "B": np.stack([eb[(pid, j)] for j in js])}
        lab = md.mode_labels(keys, emb, tau)
        pos = {j: t for t, j in enumerate(js)}
        for g in range(0, len(js) - 3, 4):
            q = js[g:g + 4]
            L = [sl[(pid, j)] for j in q]; B = [sb[(pid, j)] for j in q]
            lL = [int(lab["L"][pos[j]]) for j in q]; lB = [int(lab["B"][pos[j]]) for j in q]
            (cM, mM, _), assign = _mos_assign(L, B, lL, lB)
            cL = sum(r["correct"] for r in L)
            mL = len({x for x in lL if x >= 0})
            if el and all((pid, j) in el for j in q):
                X = np.stack([el[(pid, j)] for j in q])
            else:
                X = _embed_paths([il[(pid, j)] for j in q])
            X = X / np.linalg.norm(X, axis=1, keepdims=True)
            sim = float((X @ X.T)[np.triu_indices(4, 1)].mean())
            wrong = [_err_key(r, kind) for r in L if not r["correct"]]
            same_err = max([wrong.count(w) for w in set(wrong)], default=0)
            shown = L + B
            clear = all(_clear(r, m, kind) for r in shown)
            simple = (0 if m.get("n_chars", 99) <= 20 else 1) if kind == "ocr" else TAG_RANK.get(m.get("tag"), 5)
            out.append(dict(origin=src["origin"], bench=bench, kind=kind, family=fam, lora=lora, id=pid, seeds=q, tag=m.get("tag", kind),
                            correct_L=cL, correct_B=sum(r["correct"] for r in B), correct_M=cM,
                            modes_L=mL, modes_M=mM, lora_sim=sim, same_error=same_err, clear=clear,
                            simple=simple, mosaic=assign,
                            grid=dict(kind=kind, prompt=_short_prompt(m), base=[ib[(pid, j)] for j in q],
                                      lora=[il[(pid, j)] for j in q], mosaic=assign,
                                      base_correct=[bool(r["correct"]) for r in B],
                                      lora_correct=[bool(r["correct"]) for r in L],
                                      source=f"{fam}/{lora}/{bench}/{pid} seeds {q} (select_teaser)")))
    sims = [c["lora_sim"] for c in out if c["lora_sim"] is not None]
    thr = float(np.percentile(sims, 80)) if sims else None
    for c in out:
        miss = []
        if thr is not None and (c["lora_sim"] is None or c["lora_sim"] < thr):
            miss.append("i:composition")
        if not (c["same_error"] >= 2 or c["correct_L"] == 4):
            miss.append("i:same-error-or-all-correct")
        if not (c["correct_M"] > c["correct_L"] and c["modes_M"] > c["modes_L"]):
            miss.append("ii:mosaic-not-better")
        if not c["clear"]:
            miss.append("iii:ambiguous")
        c["sim_threshold"] = thr
        c["missing"] = miss
    return out


def rank_key(c):
    return (-(c["correct_M"] - c["correct_L"]), -(c["modes_M"] - c["modes_L"]), -(c["lora_sim"] or 0), c["simple"])


SMOKE = [("sd35m", "geneval_kl", "smoke4__smoke", "geneval", "smoke4"),
         ("sd35m", "text_kl", "ocr150__smoke", "ocr", "ocr150")]


def pick(cands, n, need_pass=True):
    ok = sorted([c for c in cands if not c["missing"]], key=rank_key)
    rest = sorted([c for c in cands if c["missing"]], key=lambda c: (len(c["missing"]),) + rank_key(c))
    top, seen = [], set()
    for c in ok + ([] if need_pass else rest):
        if (c["bench"], c["id"]) in seen:
            continue
        seen.add((c["bench"], c["id"])); top.append(c)
        if len(top) == n:
            break
    return top, len(ok)


def main():
    srcs = source_mining() + [s_ for s_ in (source_runs(*r) for r in RUNS) if s_]
    real = [c for s_ in srcs for c in candidates_for(s_)]
    smoke = [c for r in SMOKE for s_ in [source_runs(*r[:4], prompts_bench=r[4], origin="smoke")] if s_
             for c in candidates_for(s_)]
    os.makedirs(OUT, exist_ok=True)
    # gallery list (supplementary): favourable rows across categories + honest failure rows
    # (>= 2 position prompts, 1 counting, 1 OCR where the forced 2+2 grid loses correct images)
    pool = real or smoke
    gal, seen = [], set()

    def _add(c):
        if (c["bench"], c["id"]) not in seen:
            seen.add((c["bench"], c["id"])); gal.append(c)
    fav = sorted([c for c in pool if c["correct_M"] > c["correct_L"] and c["modes_M"] > c["modes_L"]], key=rank_key)
    per_tag = defaultdict(int)
    for c in fav:
        if per_tag[c["tag"]] < 2 and len(gal) < 6:
            per_tag[c["tag"]] += 1; _add(c)
    worse = sorted([c for c in pool if c["correct_M"] < c["correct_L"]],
                   key=lambda c: (c["correct_M"] - c["correct_L"], c["modes_M"] - c["modes_L"]))
    for tag, n in (("position", 2), ("counting", 1), ("ocr", 1), ("two_object", 1)):
        for c in [c for c in worse if c["tag"] == tag][:n * 3]:
            if sum(g["tag"] == tag and g["correct_M"] < g["correct_L"] for g in gal) < n:
                _add(c)
    if not any(c["correct_M"] <= c["correct_L"] for c in gal):
        for c in sorted(pool, key=lambda c: c["correct_M"] - c["correct_L"])[:1]:
            _add(c)
    if len(gal) < 8:
        for c in pick(pool, 12, need_pass=False)[0]:
            if len(gal) < 10:
                _add(c)
    json.dump(dict(origin="real" if real else "smoke", rows=gal[:12]), open(os.path.join(OUT, "gallery.json"), "w"),
              indent=1)
    print(f"[select_teaser] gallery: {len(gal[:12])} rows from {'pilot/mining' if real else 'smoke runs'}")
    if real:
        top, n_ok = pick(real, N_TOP, need_pass=False)
        json.dump(dict(n_quartets=len(real), n_pass=n_ok, modes_sha256=md.modes_hash(), candidates=top),
                  open(os.path.join(OUT, "candidates.json"), "w"), indent=1)
        for n, c in enumerate(top, 1):
            print(f"[select_teaser] #{n} {c['origin']}:{c['bench']}/{c['id']} seeds {c['seeds']}: correct L/B/M "
                  f"{c['correct_L']}/{c['correct_B']}/{c['correct_M']}, modes L/M {c['modes_L']}/{c['modes_M']}, "
                  f"sim {c['lora_sim']}, missing {c['missing'] or 'none'} | {c['grid']['prompt']}")
        print(f"[select_teaser] {n_ok} of {len(real)} quartets pass (i)-(iii); wrote {OUT}/candidates.json")
    else:
        print("[select_teaser] no pilot/mining scores yet; teaser keeps its fallback candidate")
    py = FIGURES_PY if os.path.exists(FIGURES_PY) else sys.executable
    fig = os.path.join(ROOT, "MOSAIC", "figures")
    subprocess.run([py, os.path.join(fig, "make_teaser.py")] + (["--top-previews"] if real else []), check=False)
    subprocess.run([py, os.path.join(fig, "make_gallery.py")], check=False)


if __name__ == "__main__":
    main()
