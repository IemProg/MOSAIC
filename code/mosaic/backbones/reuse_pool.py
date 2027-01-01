"""Import an existing image pool (same family/member/sampler settings) into another bench dir, CPU only, so that every
member of an analysis lives under one bench name (WS-B E2b). Copies, for the prompt ids of --to and j < n:
index rows (marked reused_from), scores_*.jsonl rows and emb_*.npz entries. Images are not copied (paths kept).
Refuses if the source rows' (res, steps) differ from --res/--steps.

python -m mosaic.backbones.reuse_pool --family flux --member geneval_shi --from geneval300 --to geneval150_e2 --res 512 --steps 28
"""
from __future__ import annotations

import argparse
import glob
import json
import os

import numpy as np

from ..io import load_prompts, read_jsonl, read_jsonl_glob
from ..paths import run_dir
from ..tags import member_tag


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--family", required=True); ap.add_argument("--member", required=True)
    ap.add_argument("--from", dest="src", required=True); ap.add_argument("--to", dest="dst", required=True)
    ap.add_argument("--tag", default=""); ap.add_argument("--n", type=int, default=16)
    ap.add_argument("--res", type=int, required=True); ap.add_argument("--steps", type=int, required=True)
    a = ap.parse_args(argv)
    ids = {p["id"] for p in load_prompts(a.dst)}
    sd, dd = run_dir(a.family, member_tag(a.member), a.src, a.tag), run_dir(a.family, member_tag(a.member), a.dst, a.tag)
    idx = [r for r in read_jsonl_glob(os.path.join(sd, "index", "*.jsonl")) if r["id"] in ids and r["j"] < a.n and os.path.exists(r["path"])]
    bad = [r for r in idx if (r.get("res"), r.get("steps")) != (a.res, a.steps)]
    if bad:
        raise SystemExit(f"{len(bad)} source rows with other sampler settings, e.g. {bad[0]}")
    keys = {(r["id"], r["j"]) for r in idx}
    missing = len(ids) * a.n - len(keys)
    os.makedirs(os.path.join(dd, "index"), exist_ok=True)
    with open(os.path.join(dd, "index", f"reused_from_{a.src}.jsonl"), "w") as f:
        for r in idx:
            f.write(json.dumps(dict(r, bench=a.dst, reused_from=a.src)) + "\n")
    for sp in glob.glob(os.path.join(sd, "scores_*.jsonl")):
        rows = [r for r in read_jsonl(sp) if (r["id"], r["j"]) in keys]
        with open(os.path.join(dd, os.path.basename(sp)), "w") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")
    for ep in glob.glob(os.path.join(sd, "emb_*.npz")):
        z = np.load(ep, allow_pickle=False)
        m = np.array([(str(i), int(j)) in keys for i, j in zip(z["ids"], z["js"])])
        np.savez(os.path.join(dd, os.path.basename(ep)), ids=z["ids"][m], js=z["js"][m], emb=z["emb"][m])
    print(f"[reuse_pool] {a.family}/{a.member}: {len(idx)} images {a.src} -> {a.dst} (missing {missing}); "
          f"scores {len(glob.glob(os.path.join(sd, 'scores_*.jsonl')))} files, emb {len(glob.glob(os.path.join(sd, 'emb_*.npz')))} files")
    return 0 if missing == 0 else 2


if __name__ == "__main__":
    raise SystemExit(main())
