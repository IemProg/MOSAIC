"""Leaderboard of audited reward-tuned models (markdown + LaTeX + JSON) from audit summary.json files.

Numbers are read from <summaries>/<pair>/summary.json only (no recomputation, no hand-typed numbers); the optional variety-debt
column is read from a debt.json written by the authors' analysis (--debt; restricted prompts, k = 8).
PRIMARY setting = the paper's main definition: the benchmark verifier with the protocol's main modes
  GenEval prompts -> GenEval detector, layout x open colour (modes_v1_nobg)
  OCR prompts     -> OCR criterion, place + case + DINOv2 (modes_v1)
  open prompts    -> Soft-TIFA (Qwen3-VL-8B, prompt vqa_list), VLM attributes (vlm_attr)
ALTERNATIVE (listed, not counted): the held-out Soft-TIFA verifier with DINOv2 modes for GenEval pairs.
Secondary pairs (extra prompt sets of an already counted model) are listed and marked, not counted.
New pairs appear automatically when their summary.json lands (python -m modecov.cli leaderboard ...).
"""
from __future__ import annotations

import glob
import hashlib
import json
import os
import time

# public third-party checkpoints (repo @ revision) audited in the paper; from the frozen model table.
REPOS = {
    "sd35-geneval-kl": "jieliu/SD3.5M-FlowGRPO-GenEval@f821fec9af2e",
    "sd35-geneval-nokl": "jieliu/SD3.5M-FlowGRPO-GenEval-without-KL@1739c5408274",
    "sd35-ocr-kl": "jieliu/SD3.5M-FlowGRPO-Text@1a0e6426ac8b",
    "sd35-pick-kl": "jieliu/SD3.5M-FlowGRPO-PickScore@10c56697459b",
    "sd35-pick-nokl": "jieliu/SD3.5M-FlowGRPO-PickScore-without-KL@e8866884a438",
    "sd35-geneval2-dppo": "Tencent-Hunyuan-Multimodal-RL/SD3.5-GenEval2-Single-Reward@36edacc16cd9",
    "flux-geneval": "shi-labs/FLUX.1-dev-ind-expert-GenEval@4a2c2002ccd9",
    "flux-geneval-300": "shi-labs/FLUX.1-dev-ind-expert-GenEval@4a2c2002ccd9",
    "flux-pick": "shi-labs/FLUX.1-dev-ind-expert-PickScore@f311d3a612e6",
    "flux-ocr": "shi-labs/FLUX.1-dev-ind-expert-OCR@396cfeef7099",
    "flux-prefgrpo": "CodeGoat24/FLUX.1-dev-PrefGRPO@256aa567a04b",
    "flux-srpo": "tencent/SRPO@1fb5c8025b3b",
    "sdxl-dpo": "mhdang/dpo-sdxl-text2image-v1@7dfa0df6c53e",
    "sd35-nft-div": "worstcoder/SD3.5M-DiffusionNFT-MultiReward@9cd74949913a",
    "sd35-nft-geneval": "worstcoder/SD3.5M-DiffusionNFT-MultiReward@9cd74949913a",
}
MODE_NAME = {"modes_v1_nobg": "layout x colour", "modes_v1": "OCR place+case+DINO", "vlm_attr": "VLM attributes",
             "vlm_attr_coarse": "VLM attr. (coarse)", "dino_only": "DINOv2"}
VER_NAME = {"geneval": "GenEval detector", "ocr": "OCR criterion", "softtifa": "Soft-TIFA (Qwen3-VL)"}


def _ci(d):
    return f"{d['diff']:+.2f} [{d['diff_ci'][0]:+.2f},{d['diff_ci'][1]:+.2f}]"


def _debt_of(D, pair):
    """variety debt at k = 8 on the restricted prompts (base has >= 8 correct images), main definition; None when not estimable."""
    e = (D or {}).get("debt", {}).get(f"{pair}|main")
    r = (e or {}).get("per_k", {}).get("8", {}).get("restricted")
    if not r or "debt" not in r or r.get("P", 0) < 20:
        return None
    return dict(debt=r["debt"], debt_ci=r["debt_ci"], debt_pct=r["debt_pct"], P=r["P"], base_seeds=e["nC"], ideal=r["ideal"], tuned=r["tuned"])


def row_of(s, D=None):
    """summary.json -> leaderboard row (primary = the paper's main definition)."""
    sp, ver = s["spec"], s["verifier"]
    main = s.get("modes_main")
    if not main:
        return None
    k16 = str(max(s["K"])); k8 = "8"
    h = s.get("heldout_verifier") if ver == "geneval" else None
    r = dict(pair=s["pair"], backbone=sp["backbone"], method=sp["method"], reward=sp["reward"], rtype=sp["rtype"],
             P=s["P"], n=s["n"], repo=REPOS.get(s["pair"], ""), secondary=bool(sp.get("secondary")),
             verifier=VER_NAME.get(ver, ver), modes=MODE_NAME.get(main, main), trained_on_verifier=ver in ("geneval", "ocr"),
             acc_S=s["accuracy"]["S"], acc_C=s["accuracy"]["C"], pass_loss_k=s["pass_loss_k"], collapse_k=s["collapse_k"][main],
             alt_heldout_collapse_k=(h or {}).get("collapse_k_dino_only"), alt_heldout_pass_loss_k=(h or {}).get("pass_loss_k"),
             alt_available=h is not None, debt8=_debt_of(D, s["pair"]))
    p, c = s["pass"], s["coverage"][main]
    r.update(pass4_S=p["4"]["S"], pass4_C=p["4"]["C"], pass16_diff=p[k16]["diff"], pass16_ci=p[k16]["diff_ci"],
             cov8_S=c[k8]["S"], cov8_C=c[k8]["C"], cov16_S=c[k16]["S"], cov16_C=c[k16]["C"], cov16_diff=c[k16]["diff"],
             cov16_ci=c[k16]["diff_ci"], k16=int(k16), _p16=p[k16], _c16=c[k16])
    return r


def _k(v):
    return "--" if v is None else str(v)


def _debt_txt(d, tex=False):
    if not d:
        return "--"
    return (f"{d['debt']:.2f} ({d['debt_pct']:.0f}\\%)" if tex else f"{d['debt']:.2f} [{d['debt_ci'][0]:.2f},{d['debt_ci'][1]:.2f}] ({d['debt_pct']:.0f}%)")


def _se_of(se_dir, pair, main, k):
    """bootstrap SE of distinct-correct S - C at k (sidecar <se_dir>/<pair>.json written by replaying the audit bootstrap; None if absent)"""
    p = os.path.join(se_dir, f"{pair}.json") if se_dir else None
    if not p or not os.path.exists(p):
        return None
    return json.load(open(p)).get("blocks", {}).get(f"coverage/{main}", {}).get(str(k), {}).get("diff_se")


def _cell_tex(d, ci, se):
    """'+0.94 $\pm$0.29', green/red by sign, bold if the 95% CI excludes 0 (fonts >= 7 pt)"""
    s = f"{d:+.2f}".replace("-", "$-$") + (rf"\,$\pm${se:.2f}" if se is not None else
                                         rf"\,[{ci[0]:+.2f},{ci[1]:+.2f}]".replace("-", "$-$"))
    if ci[0] >= 0.005 or ci[1] <= -0.005:
        s = rf"\textbf{{{s}}}"
    return rf"\textcolor{{{'green!50!black' if d > 0 else 'red!70!black'}}}{{{s}}}" if round(d, 2) != 0 else s


def build(summaries_dir, out_dir, debt_path=None, se_dir=None):
    paths = sorted(glob.glob(os.path.join(summaries_dir, "*", "summary.json")))
    D = json.load(open(debt_path)) if debt_path and os.path.exists(debt_path) else None
    rows, src = [], {}
    for p in paths:
        s = json.load(open(p))
        if "pair" not in s or "spec" not in s:
            continue
        r = row_of(s, D)
        if r is None:
            continue
        r["cov16_se"] = _se_of(se_dir, s["pair"], s["modes_main"], r["k16"])
        rows.append(r)
        src[s["pair"]] = dict(summary_sha256=hashlib.sha256(open(p, "rb").read()).hexdigest(), code_sha=s.get("code_sha"),
                              created=s.get("created"), command=s.get("command"))
    order = {"compositional": 0, "ocr": 1, "preference": 2, "multi": 3}
    rows.sort(key=lambda r: (r["secondary"], order.get(r["rtype"], 9), r["backbone"], r["pair"]))
    prim = [r for r in rows if not r["secondary"]]
    n_col = sum(r["collapse_k"] is not None for r in prim)
    n_pl = sum(r["pass_loss_k"] is not None for r in prim)
    alt = [r for r in prim if r["alt_available"]]
    n_col_alt = sum(r["alt_heldout_collapse_k"] is not None for r in alt)
    n_pl_alt = sum(r["alt_heldout_pass_loss_k"] is not None for r in alt)
    n_debt = sum(r["debt8"] is not None for r in prim)
    from .provenance import package_provenance
    prov = package_provenance()
    stamp = time.strftime("%Y-%m-%d %H:%M")
    shas = sorted({str((v["code_sha"] or {}).get("combined", v["code_sha"]) if isinstance(v["code_sha"], dict) else v["code_sha"])[:12] for v in src.values()})
    os.makedirs(out_dir, exist_ok=True)
    head = (f"**Primary pairs ({len(prim)}): {n_col} of {len(prim)} reward-tuned models lose correct variety (collapse k exists); "
            f"{n_pl} of {len(prim)} lose pass@k.** Alternative (held-out Soft-TIFA verifier, DINOv2 modes, {len(alt)} GenEval pairs): "
            f"{n_col_alt} of {len(alt)} collapse, {n_pl_alt} of {len(alt)} lose pass@k.")

    # ---- markdown
    L = ["# ModeCov leaderboard: correct-mode coverage of reward-tuned text-to-image models", "",
         f"Generated {stamp} from {len(rows)} audit summaries (audit code_sha {', '.join(shas)}) by `modecov leaderboard` "
         f"(package code_sha {prov['package_code_sha'][:12]}). S = reward-tuned model, C = its base model, same prompts and paired seeds, "
         "n = 16 images per prompt. **Primary setting = the paper's main definition**: benchmark verifier; modes layout x open colour for "
         "GenEval prompts, OCR place + case + DINOv2 for OCR prompts, VLM attributes for open prompts (Soft-TIFA verifier). "
         "95% paired prompt-bootstrap CIs. collapse k = smallest k with CI(cov_S - cov_C) < 0; pass-loss k = same for pass@k "
         "('--' = never up to k = 16). Variety debt (k = 8): ideal - tuned, ideal = the base's distinct correct images at the tuned model's "
         "per-prompt accuracy, on the prompts where the base has >= 8 correct images ('--' = not estimable: fewer than 20 such prompts or no "
         "debt run). * = verifier is the tuned model's training reward. Secondary pairs are listed, not counted.", "",
         head, "",
         "| model (S) | backbone | reward (type) | P | verifier | modes | grid acc S / C | pass@4 S / C | pass@16 S-C [CI] | pass-loss k | "
         "distinct correct@8 S / C | distinct correct@16 S-C [CI] | collapse k | variety debt@8 [CI] (%) | alt.: held-out collapse k / pass-loss k |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        star = " *" if r["trained_on_verifier"] else ""
        alt_ = f"{_k(r['alt_heldout_collapse_k'])} / {_k(r['alt_heldout_pass_loss_k'])}" if r["alt_available"] else "n/a"
        L.append(f"| {r['method']}{' (secondary)' if r['secondary'] else ''} `{r['pair']}` | {r['backbone']} | {r['reward']} ({r['rtype']}) | {r['P']} | "
                 f"{r['verifier']}{star} | {r['modes']} | {r['acc_S']:.2f} / {r['acc_C']:.2f} | {r['pass4_S']:.2f} / {r['pass4_C']:.2f} | "
                 f"{_ci(r['_p16'])} | {_k(r['pass_loss_k'])} | {r['cov8_S']:.2f} / {r['cov8_C']:.2f} | {_ci(r['_c16'])} | "
                 f"**{_k(r['collapse_k'])}** | {_debt_txt(r['debt8'])} | {alt_} |")
    L += ["", "Checkpoints: " + "; ".join(f"`{r['pair']}` = {r['repo']}" for r in rows if r["repo"]), "",
          "Source summaries (sha256): " + "; ".join(f"`{k}` {v['summary_sha256'][:12]}" for k, v in src.items()), ""]
    if D is not None:
        L += [f"Variety debt source: {os.path.basename(debt_path)} (code_sha {str((D.get('code_sha') or {}).get('combined', ''))[:12]}).", ""]
    open(os.path.join(out_dir, "LEADERBOARD.md"), "w").write("\n".join(L) + "\n")

    # ---- LaTeX (booktabs), for the supplementary material
    esc = lambda t: t.replace("_", r"\_").replace("&", r"\&").replace("%", r"\%")  # noqa: E731
    T = [r"% auto-generated by modecov leaderboard (" + stamp + ", code_sha " + prov["package_code_sha"][:12] + r"); do not edit",
         r"\begin{table*}[t]\centering\scriptsize\setlength{\tabcolsep}{2.5pt}",
         (r"\caption{\textbf{ModeCov leaderboard" + rf" ({len(prim)} primary pairs): {n_col} of {len(prim)} reward-tuned models lose correct variety, "
          rf"{n_pl} of {len(prim)} {'loses' if n_pl == 1 else 'lose'} pass@$k$.}} "
          r"Each reward-tuned model against its base (paired seeds, $n{=}16$), paper's main definition; $^\ast$verifier is the training reward; collapse / pass-loss $k$: "
          r"smallest $k$ whose 95\% CI of tuned $-$ base is below 0 (--: never); debt@8: ideal $-$ tuned on prompts where the base has $\ge$8 correct images. "
          + (r"$\pm$: bootstrap standard error over prompts; \textbf{bold}: 95\% CI excludes 0. " if se_dir else "")
          + r"Secondary pairs (sec.): listed, not counted.}"),
         r"\label{tab:leaderboard}",
         r"\begin{tabular}{@{}lllrcccccc@{}}\toprule",
         r"Tuned model & Backbone & Reward & $P$ & Acc.\ base/tuned & distinct@8 base/tuned & $\Delta$distinct@16 & collapse $k$ & pass-loss $k$ & debt@8 \\ \midrule"]
    sec_started = False
    for r in rows:
        if r["secondary"] and not sec_started:
            T.append(r"\midrule")
            sec_started = True
        star = r"$^\ast$" if r["trained_on_verifier"] else ""
        T.append(f"{esc(r['method'])}{' (sec.)' if r['secondary'] else ''} & {esc(r['backbone'])} & {esc(r['reward'])}{star} & {r['P']} & "
                 f"{r['acc_C']:.2f}/{r['acc_S']:.2f} & {r['cov8_C']:.2f}/{r['cov8_S']:.2f} & "
                 f"{_cell_tex(r['cov16_diff'], r['cov16_ci'], r.get('cov16_se'))} & "
                 f"{_k(r['collapse_k'])} & {_k(r['pass_loss_k'])} & {_debt_txt(r['debt8'], tex=True)} \\\\")
    T += [r"\bottomrule\end{tabular}\end{table*}", ""]
    open(os.path.join(out_dir, "leaderboard.tex"), "w").write("\n".join(T))

    json.dump(dict(created=stamp, provenance=prov, primary_definition="paper main definition (benchmark verifier, protocol main modes)",
                   n_primary=len(prim), n_collapse=n_col, n_pass_loss=n_pl, n_debt_estimable=n_debt,
                   alternative=dict(definition="held-out Soft-TIFA verifier, DINOv2 modes (GenEval pairs)", n=len(alt), n_collapse=n_col_alt,
                                    n_pass_loss=n_pl_alt),
                   audit_code_sha=shas, sources=src, debt_source=(os.path.basename(debt_path) if D is not None else None),
                   rows=[{k: v for k, v in r.items() if not k.startswith("_")} for r in rows]),
              open(os.path.join(out_dir, "leaderboard.json"), "w"), indent=1)
    print("\n".join(L))
    return rows
