"""APG (ICLR 2025) & OSCAR (2025) evaluation on SD3.5-M GenEval150 (Priority 3).

Evaluates completed methods on geneval200 splits (dev=52, test=98, all=150):
  - base
  - geneval_nokl
  - geneval_kl
  - apg-geneval_nokl__w4.5
  - apg-geneval_kl__w4.5
  - oscar-geneval_nokl

Metrics per split:
  - acc (mean binary correct), strict_acc
  - pass@8 (exact C(16,8) average), pass@16
  - cov@8 (mean distinct scene `sig` among correct images, exact C(16,8) hypergeometric formula)
  - mean pairwise cosine distance (1 - cos) among correct images in DINOv2 / CLIP embedding space
  - mean quality scores (PickScore, ImageReward, HPSv2.1)
  - mean sec/img and mean NFE/img (from index jsonl)

Writes <out_dir>/apg_oscar_150.json and <out_dir>/apg_oscar_150.md.
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import os
import numpy as np

from mosaic.compose.splits import split_ids

ROOT = os.environ.get("MOSAIC_ROOT", os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
RESULTS = os.path.join(ROOT, "results")

MEMBERS = [
    "base",
    "geneval_nokl",
    "geneval_kl",
    "apg-geneval_nokl__w4.5",
    "apg-geneval_kl__w4.5",
    "oscar-geneval_nokl",
]


def load_jsonl(path):
    rows = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def load_emb(path):
    if not os.path.exists(path):
        return None
    z = np.load(path, allow_pickle=False)
    return {(str(i), int(j)): e for i, j, e in zip(z["ids"], z["js"], z["emb"].astype(np.float32))}


def expected_pass_k(n, c, k):
    if n < k:
        return None
    if n - c < k:
        return 1.0
    return 1.0 - math.comb(n - c, k) / math.comb(n, k)


def expected_cov_k(counts, n, k):
    if n < k:
        return None
    denom = math.comb(n, k)
    s = 0.0
    for m in counts:
        s += 1.0 - (math.comb(n - m, k) / denom if n - m >= k else 0.0)
    return s


def mean_pairwise_dist(embs):
    if len(embs) < 2:
        return None
    M = np.stack(embs, axis=0)
    G = M @ M.T
    iu = np.triu_indices(len(embs), k=1)
    return float(1.0 - G[iu].mean())


def eval_member(member, splits, n_seeds=16):
    rd = os.path.join(RESULTS, "sd35m", member, "geneval200")
    ge_p = os.path.join(rd, "scores_geneval.jsonl")
    if not os.path.exists(ge_p):
        return {"status": "missing"}

    ge = {(r["id"], r["j"]): r for r in load_jsonl(ge_p) if r["j"] < n_seeds}
    q_p = os.path.join(rd, "scores_quality.jsonl")
    qual = {(r["id"], r["j"]): r for r in load_jsonl(q_p) if r["j"] < n_seeds} if os.path.exists(q_p) else {}
    dino = load_emb(os.path.join(rd, "emb_dinov2.npz"))
    clip = load_emb(os.path.join(rd, "emb_clip.npz"))

    idx_rows = []
    for p in sorted(glob.glob(os.path.join(rd, "index", "*.jsonl"))):
        idx_rows.extend(load_jsonl(p))
    idx_map = {(r["id"], r["j"]): r for r in idx_rows if r["j"] < n_seeds}

    out = {"status": "ok", "splits": {}}
    for sname, pids in splits.items():
        accs, saccs, p8s, p16s, c8s = [], [], [], [], []
        dd, dc = [], []
        ps, ir, hps = [], [], []
        secs, nfes = [], []
        n_imgs, n_prompts_ok = 0, 0
        for pid in pids:
            rows = [ge[(pid, j)] for j in range(n_seeds) if (pid, j) in ge]
            if not rows:
                continue
            n_prompts_ok += 1
            n_imgs += len(rows)
            n = len(rows)
            corr_rows = [r for r in rows if r.get("correct")]
            c = len(corr_rows)
            accs.append(c / n)
            saccs.append(sum(1 for r in rows if r.get("strict_correct")) / n)
            p8 = expected_pass_k(n, c, 8)
            p16 = expected_pass_k(n, c, 16)
            if p8 is not None:
                p8s.append(p8)
            if p16 is not None:
                p16s.append(p16)
            sig_cnt = {}
            for r in corr_rows:
                sg = r.get("sig", "")
                sig_cnt[sg] = sig_cnt.get(sg, 0) + 1
            c8 = expected_cov_k(list(sig_cnt.values()), n, 8)
            if c8 is not None:
                c8s.append(c8)
            if dino is not None:
                es = [dino[(pid, r["j"])] for r in corr_rows if (pid, r["j"]) in dino]
                d = mean_pairwise_dist(es)
                if d is not None:
                    dd.append(d)
            if clip is not None:
                es = [clip[(pid, r["j"])] for r in corr_rows if (pid, r["j"]) in clip]
                d = mean_pairwise_dist(es)
                if d is not None:
                    dc.append(d)
            for j in range(n_seeds):
                q = qual.get((pid, j))
                if q:
                    if "pickscore" in q: ps.append(float(q["pickscore"]))
                    if "imagereward" in q: ir.append(float(q["imagereward"]))
                    if "hpsv21" in q: hps.append(float(q["hpsv21"]))
                irw = idx_map.get((pid, j))
                if irw:
                    if "sec" in irw: secs.append(float(irw["sec"]))
                    if "nfe" in irw: nfes.append(float(irw["nfe"]))

        def m(xs):
            return float(np.mean(xs)) if xs else None

        out["splits"][sname] = {
            "n_prompts_expected": len(pids),
            "n_prompts_scored": n_prompts_ok,
            "n_images_scored": n_imgs,
            "acc": m(accs),
            "strict_acc": m(saccs),
            "pass8": m(p8s),
            "pass16": m(p16s),
            "cov8_sig": m(c8s),
            "dino_dist_corr": m(dd),
            "clip_dist_corr": m(dc),
            "pickscore": m(ps),
            "imagereward": m(ir),
            "hpsv21": m(hps),
            "sec_per_img": m(secs),
            "nfe_per_img": m(nfes),
        }
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out_dir", default=os.path.join(RESULTS, "rev_dec2026", "baselines_new"))
    ap.add_argument("--n_seeds", type=int, default=16)
    args = ap.parse_args()

    splits = split_ids("geneval200")
    report = {"n_seeds": args.n_seeds, "members": {}}
    md = [
        "# APG (ICLR 2025) & OSCAR (2025) on SD3.5-M GenEval150",
        "",
        f"Seeds `j=0..{args.n_seeds - 1}`; exact hypergeometric `pass@8`, `pass@16`, and `Cov_8` (distinct GenEval `sig` among correct images).",
        "",
        "| Member | Split | Prompts | Acc | Strict | pass@8 | pass@16 | Cov8 (sig) | DINO dist | CLIP dist | PickScore | ImageReward | HPSv2.1 | s/img | NFE/img |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]

    def fmt(v, nd=3):
        return f"{v:.{nd}f}" if v is not None else "-"

    for mem in MEMBERS:
        res = eval_member(mem, splits, n_seeds=args.n_seeds)
        report["members"][mem] = res
        if res["status"] != "ok":
            md.append(f"| `{mem}` | - | missing | - | - | - | - | - | - | - | - | - | - | - | - |")
            continue
        for sname in ("all", "test", "dev"):
            s = res["splits"][sname]
            md.append(
                f"| `{mem}` | {sname} | {s['n_prompts_scored']}/{s['n_prompts_expected']} "
                f"| {fmt(s['acc'])} | {fmt(s['strict_acc'])} | {fmt(s['pass8'])} | {fmt(s['pass16'])} "
                f"| {fmt(s['cov8_sig'])} | {fmt(s['dino_dist_corr'])} | {fmt(s['clip_dist_corr'])} "
                f"| {fmt(s['pickscore'], 2)} | {fmt(s['imagereward'])} | {fmt(s['hpsv21'], 2)} "
                f"| {fmt(s['sec_per_img'], 2)} | {fmt(s['nfe_per_img'], 1)} |"
            )

    os.makedirs(args.out_dir, exist_ok=True)
    jp = os.path.join(args.out_dir, "apg_oscar_150.json")
    mp = os.path.join(args.out_dir, "apg_oscar_150.md")
    with open(jp, "w") as f:
        json.dump(report, f, indent=2)
    with open(mp, "w") as f:
        f.write("\n".join(md) + "\n")
    print(f"Wrote {jp} and {mp}")


if __name__ == "__main__":
    main()
