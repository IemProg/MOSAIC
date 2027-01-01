"""Completeness check of an E2b pair (WS-B): every menu member has index, score, (vlmattr) and DINOv2 rows for every
prompt x j < n of the bench. Sets MANIFEST status READY only if complete.
python -m mosaic.backbones.e2b_check --pair sd35-pick-kl [--write]
"""
import argparse
import json
import os

from ..embed import load_emb
from ..io import load_prompts, read_jsonl, read_jsonl_glob
from ..paths import RESULTS, run_dir
from ..tags import member_tag


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--pair", required=True)
    ap.add_argument("--write", action="store_true")
    a = ap.parse_args(argv)
    mp = os.path.join(RESULTS, "e2b", a.pair, "MANIFEST.json")
    m = json.load(open(mp))
    fam, bench, n = m["family"], m["bench"], m["n"]
    need = {(p["id"], j) for p in load_prompts(bench) for j in range(n)}
    files = ["scores_geneval.jsonl"] if bench.startswith("geneval") else ["scores_vqa_soft_tifa.jsonl", "scores_vlmattr.jsonl"]
    report, ok = {}, True
    from .menus import MENUS
    mm = MENUS.get(a.pair, {})
    members = [mm.get("base", "base"), mm.get("L", m["L"])] + mm.get("corridor", m["corridor_members"]) + mm.get("knobs", [])
    for mem in members:
        rd = run_dir(fam, member_tag(mem), bench)
        r = {"index": len(need - {(x["id"], x["j"]) for x in read_jsonl_glob(os.path.join(rd, "index", "*.jsonl"))
                                  if os.path.exists(x["path"])})}
        for f in files:
            p = os.path.join(rd, f)
            r[f] = len(need - ({(x["id"], x["j"]) for x in read_jsonl(p)} if os.path.exists(p) else set()))
        e = load_emb(fam, mem, bench, "dinov2")
        r["emb_dinov2"] = len(need - set(e or {}))
        report[mem] = r
        ok &= all(v == 0 for v in r.values())
    print(json.dumps(dict(pair=a.pair, expected=len(need), missing=report, complete=ok), indent=1))
    if a.write:
        m["completeness"] = dict(expected_per_member=len(need), missing=report)
        m["status"] = "READY" if ok else "INCOMPLETE"
        json.dump(m, open(mp, "w"), indent=1)


if __name__ == "__main__":
    main()
