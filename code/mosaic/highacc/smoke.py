"""Workstream H GPU smoke test (1 GPU, < 1 h): identities of every new sampler path + timings + contact sheets.

python -m mosaic.highacc.smoke --out ../results/highacc/smoke [--ids geneval_0110,geneval_0188]

Checks (written to SMOKE_REPORT.md / smoke.json; SMOKE_OK is written by hand after reading them):
  A  generate_sd3 (+ preview capture) == members.Family.generate, pixel-identical (capture does not change sampling)
  B  regenerated plain images == the stored pool JPEGs (same seeds, same batch composition)       [pool reproducibility]
  C  preview-only run (stop after p_max) gives bit-identical previews to the full run              [preview mode exact]
  D  online sampler with m = 1 == plain sampling of the same blocks, pixel-identical; NFE = 80 per image
  E  online sampler m = 2 (dino@6 and owl@8): chosen images vs the plain images of the same seeds (batch-composition
     noise only), NFE == formula 2 S k + 2 p (m - 1) k
  F  EarlyController with window 1 == mosaic member with the same options (eta / pg), pixel-identical; window
     0.2 members produce valid images; CADS early member runs
  G  prompt variants for the 2 smoke prompts + a pv member image batch; OWLv2/SigLIP verifier throughput
"""
from __future__ import annotations

import argparse
import io
import json
import os
import sys
import time

import numpy as np

from ..members import Family, MemberSpec
from ..paths import IMAGES
from ..seeding import image_seed
from ..compose.splits import prompts_for
from . import select as S
from .early import install_early_controller
from .preview import Capture, PreviewEmbedder, generate_sd3, online_select


def arr(im):
    return np.asarray(im.convert("RGB"), dtype=np.int16)


def jpeg_roundtrip(im, q=92):
    b = io.BytesIO()
    im.save(b, format="JPEG", quality=q)
    b.seek(0)
    from PIL import Image
    return Image.open(b).convert("RGB")


def sheet(images, path, ncol=8, size=192):
    from PIL import Image
    n = len(images)
    rows = (n + ncol - 1) // ncol
    S_ = Image.new("RGB", (ncol * size, rows * size), "white")
    for i, im in enumerate(images):
        S_.paste(im.resize((size, size)), ((i % ncol) * size, (i // ncol) * size))
    S_.save(path, quality=88)


def main(argv=None):
    import torch
    from PIL import Image
    ap = argparse.ArgumentParser()
    ap.add_argument("--L", default="geneval_nokl")
    ap.add_argument("--ids", default="geneval_0110,geneval_0188")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    os.makedirs(a.out, exist_ok=True)
    rep, R = [], {}

    def log(msg):
        print(msg, flush=True)
        rep.append(msg)

    L = a.L
    prompts = [p for p in prompts_for("all") if p["id"] in a.ids.split(",")]
    fam = Family("sd35m", loras=[L])
    res, steps = 512, 40
    # references for F with mosaic's own Controller, before the EarlyController is installed
    prF = prompts[1]
    seedsF = [image_seed(prF["id"], j) for j in range(8)]
    refF = {opt: fam.generate(prF["prompt"], seedsF, f"{L}|{opt}", res=res, steps=steps) for opt in ("eta=0.8", "pg=0.05")}
    install_early_controller(fam)            # EarlyController with window 1 == Controller (checked in F)
    fam.ctrl.window = 1.0
    pe = PreviewEmbedder(fam)
    P = (2, 4, 6, 8)
    p0 = prompts[0]
    seeds8 = [image_seed(p0["id"], j) for j in range(8)]
    # ---------------- A
    t0 = time.time()
    ref = fam.generate(p0["prompt"], seeds8, L, res=res, steps=steps)
    t_plain = time.time() - t0
    cap = Capture(fam.pipe.scheduler, P)
    got = generate_sd3(fam, p0["prompt"], seeds8, L, res, steps, capture=cap)
    eqA = all(np.array_equal(arr(x), arr(y)) for x, y in zip(ref, got))
    R["A_capture_identical"] = eqA
    R["sec_per_img_plain_b8"] = t_plain / 8
    log(f"A capture == Family.generate: {eqA}  ({t_plain / 8:.2f} s/img plain, batch 8); NFE rows {cap.rows} (expect {8 * 80})")
    R["A_nfe_ok"] = cap.rows == 8 * 80
    # ---------------- B
    pool_dir = os.path.join(IMAGES, "sd35m", MemberSpec.parse(L).tag, "geneval200", p0["id"])
    diffs = []
    for j, im in enumerate(ref):
        pj = os.path.join(pool_dir, f"{j:03d}.jpg")
        if os.path.exists(pj):
            diffs.append(float(np.abs(arr(jpeg_roundtrip(im)) - arr(Image.open(pj))).mean()))
    R["B_pool_mean_abs_diff"] = diffs
    log(f"B regenerated vs pool JPEG mean |diff| per image: {[round(d, 3) for d in diffs]} (0 = identical)")
    # ---------------- C
    cap2 = Capture(fam.pipe.scheduler, P, stop_after=max(P))
    t0 = time.time()
    generate_sd3(fam, p0["prompt"], seeds8, L, res, steps, capture=cap2)
    t_prev = time.time() - t0
    eqC = all(torch.equal(cap.x0[q], cap2.x0[q]) for q in P)
    R["C_preview_only_identical"] = eqC
    R["sec_per_img_preview8"] = t_prev / 8
    log(f"C preview-only (p_max 8) previews == full-run previews: {eqC}; {t_prev / 8:.2f} s/img; rows {cap2.rows} (expect {8 * 2 * 8})")
    t0 = time.time()
    dino, lat8 = pe(torch.stack([cap.x0[q] for q in P], 1).flatten(0, 1))
    R["sec_preview_embed_per_preview"] = (time.time() - t0) / (8 * len(P))
    sheet(pe.last_pils + list(ref), os.path.join(a.out, "previews_p2468_then_final.jpg"), ncol=8)
    # ---------------- D
    r1 = online_select(fam, p0["prompt"], p0["id"], MemberSpec.parse(L), 1, 6, res, steps, pe, feat="dino")
    plain16 = []
    for blk in S.online_candidates(1):
        plain16 += fam.generate(p0["prompt"], [image_seed(p0["id"], j) for j in blk], L, res=res, steps=steps)
    eqD = r1["js"] == list(range(16)) and all(np.array_equal(arr(x), arr(y)) for x, y in zip(r1["images"], plain16))
    R["D_online_m1_identical"] = eqD
    R["D_online_m1_nfe"] = r1["nfe"]
    log(f"D online m=1 == plain blocks: {eqD}; NFE {r1['nfe']} (expect {16 * 80})")
    # ---------------- E
    from .verifier_owl import OwlSiglipJudge
    judge = OwlSiglipJudge(fam.device)
    for feat, p in (("dino", 6), ("owl", 8)):
        for pr in prompts:
            t0 = time.time()
            r2 = online_select(fam, pr["prompt"], pr["id"], MemberSpec.parse(L), 2, p, res, steps, pe, feat=feat, meta=pr, judge=judge)
            dt = time.time() - t0
            expect = S.nfe_grid(16, 2, p, steps)
            # plain images of the chosen seeds (block composition of the plain pool: batches of 8 in j order)
            regen = {}
            js = sorted(r2["js"])
            for b0 in range(0, len(js), 8):
                jb = js[b0:b0 + 8]
                for j, im in zip(jb, fam.generate(pr["prompt"], [image_seed(pr["id"], j) for j in jb], L, res=res, steps=steps)):
                    regen[j] = im
            d = [float(np.abs(arr(im) - arr(regen[j])).mean()) for j, im in zip(r2["js"], r2["images"])]
            key = f"E_online_m2_{feat}{p}_{pr['id']}"
            R[key] = dict(js=r2["js"], nfe=r2["nfe"], nfe_expected=expect, mean_abs_diff=d, sec=dt)
            log(f"E online m=2 {feat}@{p} {pr['id']}: js={r2['js']} NFE {r2['nfe']} (formula {expect}) "
                f"chosen-vs-plain mean|diff| median {np.median(d):.2f} max {max(d):.2f} px; {dt:.0f}s")
            sheet(r2["images"], os.path.join(a.out, f"online_m2_{feat}{p}_{pr['id']}.jpg"), ncol=8)
    # ---------------- F
    pr = prompts[1]
    seeds = [image_seed(pr["id"], j) for j in range(8)]
    for opt in ("eta=0.8", "pg=0.05"):
        refm = refF[opt]
        fam.ctrl.window = 1.0
        gm = generate_sd3(fam, pr["prompt"], seeds, f"{L}|{opt}", res, steps)
        R[f"F_window1_{opt}"] = all(np.array_equal(arr(x), arr(y)) for x, y in zip(refm, gm))
        log(f"F EarlyController window 1 == member {L}|{opt}: {R[f'F_window1_{opt}']}")
    imgsF = []
    for mem, w in ((f"{L}|eta=1.5", 0.2), (f"{L}|eta=3.0", 0.1), (f"{L}|pg=0.2", 0.2), (f"{L}|cads=0.3,cads_t1=0.8,cads_t2=1.0", 1.0)):
        fam.ctrl.window = w
        ims = generate_sd3(fam, pr["prompt"], seeds, mem, res, steps)
        ok = all(np.isfinite(arr(x)).all() and arr(x).std() > 5 for x in ims)
        R[f"F_valid_{mem}_w{w}"] = ok
        log(f"F early {mem} window {w}: valid images {ok}")
        imgsF += ims
    fam.ctrl.window = 1.0
    sheet(list(fam.generate(pr["prompt"], seeds, L, res=res, steps=steps)) + imgsF, os.path.join(a.out, "early_rows_L_eta1.5w.2_eta3w.1_pg.2w.2_cadsEarly.jpg"))
    # ---------------- G
    t0 = time.time()
    pils = [Image.open(os.path.join(IMAGES, "sd35m", MemberSpec.parse(L).tag, "geneval200", p0["id"], f"{j:03d}.jpg")).convert("RGB") for j in range(16)]
    sc = judge.score(pils, p0)
    R["G_owl_sec_per_img"] = (time.time() - t0) / 16
    log(f"G OWLv2+SigLIP: {R['G_owl_sec_per_img']:.3f} s/img; verdicts {[int(s['correct']) for s in sc]}")
    # agreement of the filter with the evaluation detector on stored pools (diagnostic only; no setting is tuned on it)
    from ..analyze import load_scores
    from ..io import load_prompts
    from ..compose.splits import split_ids
    meta = {p["id"]: p for p in load_prompts("geneval200")}
    agree = {}
    for mem in (L, "base"):
        sc = load_scores("sd35m", mem, "geneval200", "geneval")
        rows = []
        for pid in sorted(split_ids()["dev"])[::4]:
            pils = [Image.open(os.path.join(IMAGES, "sd35m", MemberSpec.parse(mem).tag, "geneval200", pid, f"{j:03d}.jpg")).convert("RGB") for j in range(8)]
            for j, s_ in enumerate(judge.score(pils, meta[pid])):
                rows.append((int(s_["correct"]), int(sc[(pid, j)]["correct"])))
        rows = np.array(rows)
        agree[mem] = dict(n=len(rows), owl_acc=float(rows[:, 0].mean()), geneval_acc=float(rows[:, 1].mean()),
                          agreement=float((rows[:, 0] == rows[:, 1]).mean()))
        log(f"G filter vs GenEval detector on {mem} (dev prompts, 8 seeds each): {agree[mem]}")
    R["G_agreement"] = agree
    json.dump(R, open(os.path.join(a.out, "smoke.json"), "w"), indent=1, default=str)
    with open(os.path.join(a.out, "SMOKE_REPORT.md"), "w") as f:
        f.write("# WS-H smoke report (mosaic.highacc.smoke)\n\n" + "\n".join(f"- {x}" for x in rep) + "\n")
    print("[smoke] DONE", flush=True)


if __name__ == "__main__":
    sys.exit(main())
