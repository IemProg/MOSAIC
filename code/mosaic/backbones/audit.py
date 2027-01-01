"""WS-B audit v3 analysis (protocol: results/audit/PROTOCOL.md, frozen before any audit number was computed).

Per pair (S = reward-tuned, C = base), n = 16 paired images per prompt, k = 1..16:
  pass@k (unbiased), correct-mode coverage@k (unbiased, modes pooled over S and C), paired prompt bootstrap
  (B = 1000) CIs of S - C and of the MOSAIC held-out split gain (split + better endpoint chosen on a random half of
  the prompts, evaluated on the other half, H = 10 halvings inside each resample), collapse indicator
  k_collapse = smallest k with CI(cov_S - cov_C) entirely < 0; pass loss = some k with CI(pass_S - pass_C) < 0.
python -m mosaic.backbones.audit --pair flux-pick            -> results/audit/<pair>/{summary.json, REPORT.md}
python -m mosaic.backbones.audit --table                     -> results/audit/AUDIT.md (+ audit_table.json)
"""
from __future__ import annotations

import argparse
import glob
import hashlib
import json
import os
import subprocess
import sys
import time

import numpy as np

from .. import coverage as cv
from .. import modes as md
from .. import passk as pk
from ..embed import load_emb
from ..io import load_prompts, read_jsonl, read_jsonl_glob
from ..paths import RESULTS, ROOT, run_dir
from ..tags import member_tag
from . import vlm_attrs as va

AUDIT = os.path.join(RESULTS, "audit")
N = 16
TAU_DINO = 0.34          # configs/modes_calibrated.json geneval200 (cosine distance, model space), PROTOCOL.md
TAU_OCR = 0.26           # configs/modes_calibrated.json ocr150

# pair -> spec. S/C = (member, bench dir, tag). ids = bench whose prompt ids are kept (None = all common ids).
G150 = "geneval150_e2"
PAIRS = {
    "sd35-geneval-kl":   dict(family="sd35m", S=("geneval_kl", "geneval200", ""), C=("base", "geneval200", ""), meta="geneval200", ids=G150, ver="geneval", backbone="SD3.5-M", reward="GenEval", rtype="compositional", method="Flow-GRPO (KL)"),
    "sd35-geneval-nokl": dict(family="sd35m", S=("geneval_nokl", "geneval200", ""), C=("base", "geneval200", ""), meta="geneval200", ids=G150, ver="geneval", backbone="SD3.5-M", reward="GenEval", rtype="compositional", method="Flow-GRPO (no KL)"),
    "sd35-ocr-kl":       dict(family="sd35m", S=("text_kl", "ocr150", ""), C=("base", "ocr150", ""), meta="ocr150", ids=None, ver="ocr", backbone="SD3.5-M", reward="OCR", rtype="ocr", method="Flow-GRPO (KL)"),
    "sd35-pick-kl":      dict(family="sd35m", S=("pickscore_kl", "diversity_v3", ""), C=("base", "diversity_v3", ""), meta="diversity_v3", ids=None, ver="softtifa", backbone="SD3.5-M", reward="PickScore", rtype="preference", method="Flow-GRPO (KL)"),
    "sd35-pick-nokl":    dict(family="sd35m", S=("pickscore_nokl", "diversity_v3", ""), C=("base", "diversity_v3", ""), meta="diversity_v3", ids=None, ver="softtifa", backbone="SD3.5-M", reward="PickScore", rtype="preference", method="Flow-GRPO (no KL)"),
    "sd35-geneval2-dppo": dict(family="sd35m", S=("geneval2_dppo", "geneval2_400", ""), C=("base", "geneval2_400", ""), meta="geneval2_400", ids=None, ver="softtifa", backbone="SD3.5-M", reward="GenEval2", rtype="compositional", method="Flow-DPPO", main_both=("vlm_attr", "dino_only")),
    "flux-geneval":      dict(family="flux", S=("geneval_shi", G150, ""), C=("base", G150, ""), meta=G150, ids=None, ver="geneval", backbone="FLUX.1-dev", reward="GenEval", rtype="compositional", method="Flow-GRPO"),
    "flux-geneval-300":  dict(family="flux", S=("geneval_shi", "geneval300", ""), C=("base", "geneval300", ""), meta="geneval300", ids=None, ver="geneval", backbone="FLUX.1-dev", reward="GenEval", rtype="compositional", method="Flow-GRPO", secondary=True),
    "flux-pick":         dict(family="flux", S=("pickscore_shi", "diversity_v3", ""), C=("base", "diversity_v3", ""), meta="diversity_v3", ids=None, ver="softtifa", backbone="FLUX.1-dev", reward="PickScore", rtype="preference", method="Flow-GRPO"),
    "flux-prefgrpo":     dict(family="flux", S=("prefgrpo", "diversity_v3_100", "r1024"), C=("base", "diversity_v3_100", "r1024"), meta="diversity_v3_100", ids=None, ver="softtifa", backbone="FLUX.1-dev", reward="UnifiedReward pairwise", rtype="preference", method="Pref-GRPO (full)"),
    "flux-srpo":         dict(family="flux", S=("srpo_tc", "diversity_v3_100", "r1024"), C=("base", "diversity_v3_100", "r1024"), meta="diversity_v3_100", ids=None, ver="softtifa", backbone="FLUX.1-dev", reward="HPSv2.1 (SRPO)", rtype="preference", method="SRPO / Direct-Align (full)"),
    "flux-ocr":          dict(family="flux", S=("ocr_shi", "ocr150", ""), C=("base", "ocr150", ""), meta="ocr150", ids=None, ver="ocr", backbone="FLUX.1-dev", reward="OCR", rtype="ocr", method="Flow-GRPO"),
    "sdxl-dpo":          dict(family="sdxl", S=("dpo|cfg=5.0", "diversity_v3", ""), C=("base|cfg=5.0", "diversity_v3", ""), meta="diversity_v3", ids=None, ver="softtifa", backbone="SDXL", reward="Pick-a-Pic pairs", rtype="preference", method="Diffusion-DPO (full)"),
    "sd35-nft-div":      dict(family="sd35m", S=("nft_multi|cfg=1.0", "diversity_v3", ""), C=("base", "diversity_v3", ""), meta="diversity_v3", ids=None, ver="softtifa", backbone="SD3.5-M", reward="multi-reward", rtype="multi", method="DiffusionNFT", secondary=True),
    "sd35-nft-geneval":  dict(family="sd35m", S=("nft_multi|cfg=1.0", G150, ""), C=("base", "geneval200", ""), meta="geneval200", ids=G150, ver="geneval", backbone="SD3.5-M", reward="multi-reward", rtype="multi", method="DiffusionNFT", secondary=True),
}
SCORE_FILE = {"geneval": "scores_geneval.jsonl", "ocr": "scores_ocr.jsonl", "softtifa": "scores_vqa_soft_tifa.jsonl"}
CODE_FILES = ["mosaic/backbones/audit.py", "mosaic/backbones/vlm_attrs.py", "mosaic/backbones/registry.py",
              "mosaic/backbones/sample_v3.py", "mosaic/coverage.py", "mosaic/passk.py", "mosaic/modes.py",
              "mosaic/members.py", "mosaic/sample.py", "mosaic/seeding.py", "mosaic/score_vqa.py",
              "mosaic/score_geneval.py", "mosaic/score_ocr.py", "mosaic/embed.py", "mosaic/score_quality.py"]


def sha256(path):
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


def code_provenance():
    code = os.path.join(ROOT, "code")
    try:
        git = subprocess.run(["git", "-C", code, "rev-parse", "HEAD"], capture_output=True, text=True, timeout=10).stdout.strip()
    except Exception:
        git = ""
    files = {f: sha256(os.path.join(code, f)) for f in CODE_FILES if os.path.exists(os.path.join(code, f))}
    agg = hashlib.sha256("".join(f + h for f, h in sorted(files.items())).encode()).hexdigest()
    return dict(code_sha=agg, git_head=git or None, files=files)


# ------------------------------------------------------------------ loading
def _by_key(rows):
    return {(r["id"], r["j"]): r for r in rows}


def load_member(family, member, bench, tag, ver):
    rd = run_dir(family, member_tag(member), bench, tag)
    sc = _by_key(read_jsonl(os.path.join(rd, SCORE_FILE[ver]))) if os.path.exists(os.path.join(rd, SCORE_FILE[ver])) else {}
    va_p = os.path.join(rd, "scores_vlmattr.jsonl")
    attrs = _by_key(read_jsonl(va_p)) if os.path.exists(va_p) else {}
    idx = _by_key(read_jsonl_glob(os.path.join(rd, "index", "*.jsonl")))
    emb = load_emb(family, member, bench, "dinov2", tag)
    ds = load_emb(family, member, bench, "dreamsim", tag)
    settings = sorted({(r.get("res"), r.get("steps")) for r in idx.values()}, key=str)
    return dict(sc=sc, attrs=attrs, emb=emb, dreamsim=ds, settings=settings, n_index=len(idx), dir=rd)


def heldout_verifier(family, member, bench, tag):
    """M's Soft-TIFA Qwen3-VL re-scoring (results/metrics/verifier/scores/...), if present."""
    b = bench + (f"__{tag}" if tag else "")
    p = os.path.join(RESULTS, "metrics", "verifier", "scores", family, member_tag(member), b, "scores_softtifa_qwen3vl.jsonl")
    return _by_key(read_jsonl(p)) if os.path.exists(p) else {}


# ------------------------------------------------------------------ per-prompt mode counts
def mode_prompts(ids, cor, keys, embs, tau):
    """cor[m] (P, n) bool; keys[m][i] list of n keys (None = not in a mode); embs[m] (P, n, d) or None."""
    out = []
    for i in range(len(ids)):
        kb = {m: keys[m][i] for m in ("S", "C")}
        eb = {m: embs[m][i] for m in ("S", "C")} if embs is not None else None
        lab = md.mode_labels(kb, eb, tau)
        M = int(max(lab["S"].max(initial=-1), lab["C"].max(initial=-1)) + 1)
        out.append(dict(id=ids[i], nS=N, nC=N, cntS=cv.mode_counts(lab["S"], M), cntC=cv.mode_counts(lab["C"], M), n_modes=M))
    return out


def tables_for(prompts_modes, K):
    return {k: cv.coverage_table(prompts_modes, k) for k in K}


def pass_tables(cS, cC, K):
    return {k: np.stack([pk.portfolio_pass(N, cS, a, N, cC, k - a) for a in range(k + 1)], 1) for k in K}


# ------------------------------------------------------------------ bootstrap
def heldout_pair(T, A, idx, rng, H):
    """Split chosen on coverage table T (a* and better endpoint on one half); on the other half returns the mean
    grid accuracy A at a* and its difference to the grid accuracy at the better-coverage endpoint."""
    k = T.shape[1] - 1
    v, d, dS = [], [], []
    for _ in range(H):
        perm = rng.permutation(len(idx))
        sel, ev = idx[perm[: len(idx) // 2]], idx[perm[len(idx) // 2:]]
        a_hat = int(np.argmax(T[sel].mean(0)))
        end_hat = k if T[sel, k].mean() >= T[sel, 0].mean() else 0
        v.append(A[ev, a_hat].mean()); d.append(A[ev, a_hat].mean() - A[ev, end_hat].mean())
        dS.append(A[ev, a_hat].mean() - A[ev, k].mean())
    return float(np.mean(v)), float(np.mean(d)), float(np.mean(dS))


def acc_tables(accS, accC, K):
    """Per-image accuracy of a grid with a images from S and k - a from C (expected fraction of correct images)."""
    return {k: np.stack([(a * accS + (k - a) * accC) / k for a in range(k + 1)], 1) for k in K}


def heldout_gain(T, idx, rng, H):
    """T (P, k+1); idx resampled prompt indices -> mean held-out gain over H halvings (split vs better endpoint)."""
    k = T.shape[1] - 1
    g = []
    for _ in range(H):
        perm = rng.permutation(len(idx))
        sel, ev = idx[perm[: len(idx) // 2]], idx[perm[len(idx) // 2:]]
        a_hat = int(np.argmax(T[sel].mean(0)))
        end_hat = k if T[sel, k].mean() >= T[sel, 0].mean() else 0
        g.append(T[ev, a_hat].mean() - T[ev, end_hat].mean())
    return float(np.mean(g))


def summarize_tables(T, K, B, H, seed, A=None):
    """T[k] (P, k+1) -> per k point estimates + paired bootstrap CIs. A[k] (optional): grid-accuracy tables; then
    the grid accuracy of the coverage-chosen held-out MOSAIC split is reported next to its coverage gain."""
    P = next(iter(T.values())).shape[0]
    rng = np.random.default_rng(seed)
    boots = {k: dict(S=[], C=[], d=[], g=[], av=[], ad=[], aS=[]) for k in K}
    for _ in range(B):
        idx = rng.integers(0, P, P)
        for k in K:
            m = T[k][idx].mean(0)
            boots[k]["S"].append(m[k]); boots[k]["C"].append(m[0]); boots[k]["d"].append(m[k] - m[0])
            boots[k]["g"].append(heldout_gain(T[k], idx, rng, H))
            if A is not None:
                av, ad, aS = heldout_pair(T[k], A[k], idx, rng, H)
                boots[k]["av"].append(av); boots[k]["ad"].append(ad); boots[k]["aS"].append(aS)
    q = lambda v: [float(np.quantile(v, 0.025)), float(np.quantile(v, 0.975))]
    out = {}
    for k in K:
        m = T[k].mean(0)
        ho = cv.heldout_from_table(T[k], n_rep=50)
        bk = boots[k]
        out[k] = dict(S=float(m[k]), C=float(m[0]), S_ci=q(bk["S"]), C_ci=q(bk["C"]), diff=float(m[k] - m[0]),
                      diff_ci=q(bk["d"]), best_insample=float(m.max()), a_best=int(m.argmax()),
                      mosaic_heldout_gain=ho["gain"], mosaic_heldout_value=ho["value"], mosaic_gain_ci=q(bk["g"]),
                      interior_frac=float(np.mean([(row[1:-1].max(initial=-1) > max(row[0], row[-1]) + 1e-9) for row in T[k]])))
        if A is not None:
            av, ad, aS = heldout_pair(T[k], A[k], np.arange(P), np.random.default_rng(seed + 1), 50)
            out[k].update(grid_acc_S=float(A[k][:, k].mean()), grid_acc_C=float(A[k][:, 0].mean()),
                          mosaic_grid_acc=av, mosaic_grid_acc_ci=q(bk["av"]),
                          mosaic_grid_acc_delta=ad, mosaic_grid_acc_delta_ci=q(bk["ad"]),
                          mosaic_grid_acc_minus_S=aS, mosaic_grid_acc_minus_S_ci=q(bk["aS"]))
    return out


def collapse_k(tab, K):
    ks = [k for k in K if tab[k]["diff_ci"][1] < 0]
    return min(ks) if ks else None


def gain_k(tab, K):
    ks = [k for k in K if tab[k]["diff_ci"][0] > 0]
    return min(ks) if ks else None


# ------------------------------------------------------------------ one pair
def analyze_pair(name, B=1000, H=10, seed=0):
    spec = PAIRS[name]
    fam, ver = spec["family"], spec["ver"]
    mem = {r: load_member(fam, *spec[r], ver) for r in ("S", "C")}
    for r in ("S", "C"):
        if not mem[r]["sc"]:
            raise SystemExit(f"{name}: no {SCORE_FILE[ver]} for {r}={spec[r]} ({mem[r]['dir']})")
    meta = {p["id"]: p for p in load_prompts(spec["meta"])}
    keep = {p["id"] for p in load_prompts(spec["ids"])} if spec["ids"] else set(meta)
    js = list(range(N))
    ids = sorted(i for i in keep if all((i, j) in mem[r]["sc"] for r in ("S", "C") for j in js))
    missing = sorted(keep - set(ids))
    P = len(ids)
    rows = {r: [[mem[r]["sc"][(i, j)] for j in js] for i in ids] for r in ("S", "C")}
    cor = {r: np.array([[bool(x["correct"]) for x in rr] for rr in rows[r]]) for r in ("S", "C")}
    K = list(range(1, N + 1))
    res = dict(pair=name, spec={k: v for k, v in spec.items()}, P=P, n=N, K=K, n_missing_prompts=len(missing),
               missing_prompts=missing[:20], verifier=ver,
               sampling_settings={r: mem[r]["settings"] for r in ("S", "C")},
               protocol_sha256=sha256(os.path.join(AUDIT, "PROTOCOL.md")), modes_yaml_sha256=md.modes_hash(),
               prompts_sha256=sha256(os.path.join(ROOT, "data", "prompts", spec["meta"] + ".jsonl")),
               command=" ".join([os.path.basename(sys.executable), "-m", "mosaic.backbones.audit"] + sys.argv[1:]),
               created=time.strftime("%Y-%m-%d %H:%M"), **code_provenance())
    res["models"] = model_revisions(spec)
    res["accuracy"] = {r: float(cor[r].mean()) for r in ("S", "C")}

    # pass@k
    res["pass"] = summarize_tables(pass_tables(cor["S"].sum(1), cor["C"].sum(1), K), K, B, H, seed)
    res["pass_loss_k"] = collapse_k(res["pass"], K)
    res["pass_gain_k"] = gain_k(res["pass"], K)

    # embeddings
    E = None
    if mem["S"]["emb"] is not None and mem["C"]["emb"] is not None:
        try:
            E = {r: np.stack([[mem[r]["emb"][(i, j)] for j in js] for i in ids]) for r in ("S", "C")}
        except KeyError:
            E = None
    DS = None
    if mem["S"]["dreamsim"] is not None and mem["C"]["dreamsim"] is not None:
        try:
            DS = {r: np.stack([[mem[r]["dreamsim"][(i, j)] for j in js] for i in ids]) for r in ("S", "C")}
        except KeyError:
            DS = None

    # mode definitions
    defs = {}
    if ver == "geneval":
        defs["modes_v1_nobg"] = ({r: [[md.geneval_mode_key(meta[i], x) for x in rr] for i, rr in zip(ids, rows[r])] for r in ("S", "C")}, None, None)
    if ver == "ocr" and E is not None:
        defs["modes_v1"] = ({r: [[md.ocr_mode_key(x) for x in rr] for rr in rows[r]] for r in ("S", "C")}, E, TAU_OCR)
    if ver == "softtifa":
        have_attr = all((i, j) in mem[r]["attrs"] for r in ("S", "C") for i in ids for j in js)
        if have_attr:
            for nm, attrs in (("vlm_attr", va.ATTRS_MAIN), ("vlm_attr_coarse", va.ATTRS_COARSE)):
                defs[nm] = ({r: [[va.mode_key(mem[r]["attrs"][(i, j)], attrs) if cor[r][ii, j] else None for j in js]
                                 for ii, i in enumerate(ids)] for r in ("S", "C")}, None, None)
    corkeys = {r: [["c" if c else None for c in row] for row in cor[r]] for r in ("S", "C")}
    if E is not None:
        defs["dino_only"] = (corkeys, E, TAU_DINO)
    if DS is not None and res.get("dreamsim_tau") is not None:
        defs["dreamsim_only"] = (corkeys, DS, res["dreamsim_tau"])
    main = {"geneval": "modes_v1_nobg", "ocr": "modes_v1", "softtifa": "vlm_attr"}[ver]
    res["modes_main"] = main if main in defs else None
    res["coverage"], res["collapse_k"], res["mosaic_gain_k"], res["n_modes"] = {}, {}, {}, {}
    for nm, (keys, emb, tau) in defs.items():
        pm = mode_prompts(ids, cor, keys, emb, tau)
        tab = summarize_tables(tables_for(pm, K), K, B, H, seed, A=acc_tables(cor["S"].mean(1), cor["C"].mean(1), K))
        res["coverage"][nm] = tab
        res["collapse_k"][nm] = collapse_k(tab, K)
        gk = [k for k in K if tab[k]["mosaic_gain_ci"][0] > 0]
        res["mosaic_gain_k"][nm] = min(gk) if gk else None
        res["n_modes"][nm] = float(np.mean([p["n_modes"] for p in pm]))

    # held-out verifier (GenEval pairs): M's Soft-TIFA Qwen3-VL with the label-free DINOv2 modes
    if ver == "geneval" and E is not None:
        hv = {r: heldout_verifier(fam, *spec[r]) for r in ("S", "C")}
        if all(all((i, j) in hv[r] for i in ids for j in js) for r in ("S", "C")):
            hcor = {r: np.array([[bool(hv[r][(i, j)]["correct"]) for j in js] for i in ids]) for r in ("S", "C")}
            res["heldout_verifier"] = dict(name="softtifa_qwen3vl (WS M)", accuracy={r: float(hcor[r].mean()) for r in ("S", "C")})
            res["heldout_verifier"]["pass"] = summarize_tables(pass_tables(hcor["S"].sum(1), hcor["C"].sum(1), K), K, B, H, seed)
            hk = {r: [["c" if c else None for c in row] for row in hcor[r]] for r in ("S", "C")}
            tab = summarize_tables(tables_for(mode_prompts(ids, hcor, hk, E, TAU_DINO), K), K, B, H, seed)
            res["heldout_verifier"]["coverage_dino_only"] = tab
            res["heldout_verifier"]["collapse_k_dino_only"] = collapse_k(tab, K)
            res["heldout_verifier"]["pass_loss_k"] = collapse_k(res["heldout_verifier"]["pass"], K)

    # label-free diversity of ALL images (not verifier-gated)
    if E is not None:
        div = {}
        for r in ("S", "C"):
            x = E[r]
            pw = [1 - (e @ e.T)[np.triu_indices(N, 1)].mean() for e in x]
            ncl = [len(set(cv.cluster_labels(e, TAU_DINO))) for e in x]
            div[r] = dict(mean_pairwise_cos_dist=float(np.mean(pw)), dino_clusters_all16=float(np.mean(ncl)))
        res["diversity_all_images"] = div
    if DS is not None:
        for r in ("S", "C"):
            res["diversity_all_images"].setdefault(r, {})["dreamsim_mean_pairwise_dist"] = float(
                np.mean([1 - (e @ e.T)[np.triu_indices(N, 1)].mean() for e in DS[r]]))
    return res


def model_revisions(spec):
    try:
        import yaml
        y = yaml.safe_load(open(os.path.join(ROOT, "configs", "models_v3.yaml")))
    except Exception:
        return {}
    fam = spec["family"]
    out = {"base": y["families"][fam]}
    sm = spec["S"][0].split("|")[0]
    for k, v in y["tuned"].items():
        if v["family"] == fam and (v.get("member", k) == sm):
            out["tuned"] = dict(name=k, **v)
    return out


# ------------------------------------------------------------------ reporting
def _jsonable(o):
    if isinstance(o, dict):
        return {str(k): _jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_jsonable(v) for v in o]
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    return o


def report(res):
    s = res["spec"]
    L = [f"# {res['pair']}: {s['backbone']} / {s['method']} / reward {s['reward']} ({s['rtype']})", "",
         f"S = {s['S']}, C = {s['C']}, verifier = {res['verifier']}, P = {res['P']} prompts (missing {res['n_missing_prompts']}), n = {res['n']}.",
         f"Accuracy S {res['accuracy']['S']:.3f} / C {res['accuracy']['C']:.3f}. Sampling settings (res, steps): {res['sampling_settings']}.",
         f"code_sha {res['code_sha'][:12]}, protocol sha {res['protocol_sha256'][:12]}, command `{res['command']}`.", ""]
    def block(title, tab):
        ga = "grid_acc_S" in tab[1]
        L.extend([f"## {title}", "", "| k | S | C | S - C [95% CI] | MOSAIC held-out gain [95% CI] | interior |"
                  + (" grid acc S / C / MOSAIC (vs better endpoint [95% CI]) |" if ga else ""), "|---|---|---|---|---|---|" + ("---|" if ga else "")])
        for k in (1, 2, 4, 8, 12, 16):
            r = tab[k]
            L.append(f"| {k} | {r['S']:.3f} | {r['C']:.3f} | {r['diff']:+.3f} [{r['diff_ci'][0]:+.3f}, {r['diff_ci'][1]:+.3f}] | "
                     f"{r['mosaic_heldout_gain']:+.3f} [{r['mosaic_gain_ci'][0]:+.3f}, {r['mosaic_gain_ci'][1]:+.3f}] | {r['interior_frac']:.2f} |"
                     + (f" {r['grid_acc_S']:.3f} / {r['grid_acc_C']:.3f} / {r['mosaic_grid_acc']:.3f} ({r['mosaic_grid_acc_delta']:+.3f} "
                        f"[{r['mosaic_grid_acc_delta_ci'][0]:+.3f}, {r['mosaic_grid_acc_delta_ci'][1]:+.3f}]) |" if ga else ""))
        L.append("")
    block(f"pass@k (loss at k = {res['pass_loss_k']}, gain from k = {res['pass_gain_k']})", res["pass"])
    for nm, tab in res["coverage"].items():
        block(f"correct-mode coverage@k, {nm}{' (MAIN)' if nm == res['modes_main'] else ''} "
              f"(mean pooled modes {res['n_modes'][nm]:.1f}; collapse k = {res['collapse_k'][nm]})", tab)
    if "heldout_verifier" in res:
        h = res["heldout_verifier"]
        L.append(f"Held-out verifier {h['name']}: accuracy S {h['accuracy']['S']:.3f} / C {h['accuracy']['C']:.3f}; "
                 f"pass loss k = {h['pass_loss_k']}; DINOv2 coverage collapse k = {h['collapse_k_dino_only']}.")
        block("held-out verifier, coverage dino_only", h["coverage_dino_only"])
    if "diversity_all_images" in res:
        L.append("All-image diversity: " + "; ".join(f"{r}: " + ", ".join(f"{k} {v:.3f}" for k, v in d.items())
                                                 for r, d in res["diversity_all_images"].items()))
    return "\n".join(L) + "\n"


def write_pair(name, B, H):
    res = analyze_pair(name, B=B, H=H)
    out = os.path.join(AUDIT, name)
    os.makedirs(out, exist_ok=True)
    json.dump(_jsonable(res), open(os.path.join(out, "summary.json"), "w"), indent=1)
    open(os.path.join(out, "REPORT.md"), "w").write(report(res))
    print(report(res))


def fmt_ci(r):
    return f"{r['diff']:+.2f} [{r['diff_ci'][0]:+.2f},{r['diff_ci'][1]:+.2f}]"


def table():
    rows = []
    for name in PAIRS:
        p = os.path.join(AUDIT, name, "summary.json")
        if os.path.exists(p):
            rows.append(json.load(open(p)))
    L = ["# Audit v3: does reward tuning lose pass@k or correct variety? (auto-generated by mosaic.backbones.audit --table)", "",
         "Protocol: results/audit/PROTOCOL.md. n = 16 paired images per prompt, k = 1..16, paired prompt bootstrap B = 1000.",
         "collapse k = smallest k with the 95% CI of cov_S - cov_C below 0 ('-' = never); pass loss = same for pass@k.", "",
         "| pair | backbone | reward (type) | method | P | acc S / C | pass@1 S-C | pass@16 S-C | pass loss k | cov@16 S / C (main) | collapse k: main / DINO / coarse | MOSAIC gain@8 main [CI] | grid acc@8 S / C / MOSAIC (Δ vs better-cov endpoint [CI]) | DINO clusters (all 16) S / C |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    n_col, n_pass, n_tot = 0, 0, 0
    n_dep, n_dep_pending = [], []
    for r in rows:
        s = r["spec"]; k16, k1 = "16", "1"
        mm = r.get("modes_main")
        if PAIRS.get(r["pair"], {}).get("main_both") and mm is None and "vlm_attr" in r["coverage"]:
            mm = "vlm_attr"
        cov = r["coverage"].get(mm) if mm else None
        ck = lambda nm: (str(r["collapse_k"].get(nm)) if r["collapse_k"].get(nm) is not None else "-") if nm in r["coverage"] else "n/a"
        coarse = "vlm_attr_coarse" if "vlm_attr_coarse" in r["coverage"] else None
        div = r.get("diversity_all_images", {})
        L.append(f"| {r['pair']} | {s['backbone']} | {s['reward']} ({s['rtype']}) | {s['method']} | {r['P']} | "
                 f"{r['accuracy']['S']:.2f} / {r['accuracy']['C']:.2f} | {fmt_ci(r['pass'][k1])} | {fmt_ci(r['pass'][k16])} | "
                 f"{r['pass_loss_k'] if r['pass_loss_k'] is not None else '-'} | "
                 + (f"{cov[k16]['S']:.2f} / {cov[k16]['C']:.2f}" if cov else "n/a") + " | "
                 f"{ck(mm) if mm else 'n/a'} / {ck('dino_only')} / {ck(coarse) if coarse else 'n/a'} | "
                 + (f"{cov['8']['mosaic_heldout_gain']:+.2f} [{cov['8']['mosaic_gain_ci'][0]:+.2f},{cov['8']['mosaic_gain_ci'][1]:+.2f}]" if cov else "n/a") + " | "
                 + (f"{cov['8']['grid_acc_S']:.2f} / {cov['8']['grid_acc_C']:.2f} / {cov['8']['mosaic_grid_acc']:.2f} ({cov['8']['mosaic_grid_acc_delta']:+.2f} "
                    f"[{cov['8']['mosaic_grid_acc_delta_ci'][0]:+.2f},{cov['8']['mosaic_grid_acc_delta_ci'][1]:+.2f}])" if cov and "grid_acc_S" in cov["8"] else "n/a") + " | "
                 + (f"{div['S']['dino_clusters_all16']:.1f} / {div['C']['dino_clusters_all16']:.1f}" if div else "n/a") + " |")
        if PAIRS.get(r["pair"], {}).get("secondary"):
            continue
        both = PAIRS.get(r["pair"], {}).get("main_both")
        if both:   # frozen PROTOCOL.md prescribes no mode definition for this family: count only if both definitions agree
            if not all(b in r["coverage"] for b in both):
                n_dep_pending.append(r["pair"]); continue
            ks = [r["collapse_k"].get(b) for b in both]
            if (ks[0] is None) != (ks[1] is None):
                n_dep.append(r["pair"]); continue
            n_tot += 1; n_col += int(ks[0] is not None); n_pass += int(r["pass_loss_k"] is not None)
            continue
        n_tot += 1
        n_col += int(mm is not None and r["collapse_k"].get(mm) is not None)
        n_pass += int(r["pass_loss_k"] is not None)
    n_plan = sum(1 for v in PAIRS.values() if not v.get("secondary"))
    L += ["", f"**Headline (the {n_plan} planned primary pairs; {n_tot} analysed so far; main mode definition): {n_col} of {n_tot} "
          f"reward-tuned models lose correct variety (coverage CI below base at some k <= 16); {n_pass} of {n_tot} lose pass@k.**",
          "Rows marked secondary (FLUX GenEval on all 300 prompts, DiffusionNFT extras) are shown but not counted.",
          "GenEval2 (sd35-geneval2-dppo): the frozen PROTOCOL.md prescribes no mode definition for this prompt family, so it is counted only "
          "if vlm_attr and dino_only agree (PROTOCOL_v2.md addendum 2 = sensitivity analysis). "
          + (f"Definition-dependent (not counted): {', '.join(n_dep)}. " if n_dep else "")
          + (f"Waiting for both definitions (not counted): {', '.join(n_dep_pending)}." if n_dep_pending else ""), "",
          "Pairs not yet analysed: " + ", ".join(n for n in PAIRS if not os.path.exists(os.path.join(AUDIT, n, "summary.json")))]
    open(os.path.join(AUDIT, "AUDIT.md"), "w").write("\n".join(L) + "\n")
    json.dump(dict(rows=[dict(pair=r["pair"], pass_loss_k=r["pass_loss_k"], collapse_k=r["collapse_k"], P=r["P"]) for r in rows],
                   n_collapse=n_col, n_pass_loss=n_pass, n_pairs=n_tot), open(os.path.join(AUDIT, "audit_table.json"), "w"), indent=1)
    print("\n".join(L))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--pair", action="append", default=[])
    ap.add_argument("--table", action="store_true")
    ap.add_argument("--B", type=int, default=1000)
    ap.add_argument("--H", type=int, default=10)
    a = ap.parse_args(argv)
    for p in a.pair:
        write_pair(p, a.B, a.H)
    if a.table:
        table()


if __name__ == "__main__":
    main()
