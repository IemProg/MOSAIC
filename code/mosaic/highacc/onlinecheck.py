"""Online-sampler sanity check of the pool simulation (CPU part). Pre-registered criterion: results/highacc/onlinecheck/CRITERION.md.

Online grids (mosaic.highacc.preview online --write_tag TAG) for the H selection member
    sel:geneval_nokl|a=0.5, feat=owl@16, m=4, qw=1.0   (alpha=0.5 tiles, 4 candidates/slot, 16-step previews, OWLv2/SigLIP)
are scored with the production scorers (GenEval detector, Soft-TIFA) and compared per prompt with the simulated expectation of the
same config (results/highacc/sim_nokl/perprompt.npz) on the same prompts.

python -m mosaic.highacc.onlinecheck --tag honl-a05owl16m4qw1-geneval_nokl [--B 10000]
-> results/highacc/onlinecheck/{summary.json, REPORT.md}
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

from .. import modes as md
from ..analyze import load_scores
from ..io import load_prompts, read_jsonl_glob
from ..metrics.verifier_analysis import load_v
from ..paths import RESULTS, run_dir
from .sim import code_sha

CFG = "sel:geneval_nokl|a=0.5,feat=owl@16,m=4,qw=1.0"
KS = (4, 8)
COV_MARGIN, ACC_MARGIN = 0.15, 0.02


def boot(x, B, seed=0):
    rng = np.random.default_rng(seed)
    bs = x[rng.integers(0, len(x), size=(B, len(x)))].mean(1)
    return dict(mean=float(x.mean()), lo=float(np.quantile(bs, 0.025)), hi=float(np.quantile(bs, 0.975)))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--sim_exp", default="sim_nokl")
    ap.add_argument("--B", type=int, default=10000)
    ap.add_argument("--mosaic_exp", default="mosaic_nokl")
    a = ap.parse_args(argv)
    meta = {p["id"]: p for p in load_prompts("geneval200")}
    idx = read_jsonl_glob(os.path.join(run_dir("sd35m", a.tag, "geneval200"), "index", "*.jsonl"))
    by = {}
    for r in idx:
        by.setdefault(r["id"], {})[r["j"]] = r
    ge = load_scores("sd35m", a.tag, "geneval200", "geneval")
    st = load_v("sd35m", a.tag, "geneval200", "softtifa_qwen3vl")
    Z = np.load(os.path.join(RESULTS, "highacc", a.sim_exp, "perprompt.npz"))
    zid = {pid: i for i, pid in enumerate(Z["ids"])}
    ids = sorted(pid for pid, rows in by.items() if all(j in rows for j in range(8)) and all((pid, j) in ge for j in range(8)))
    nfe_ok = all(r["nfe_grid"] == r["nfe_expected"] for pid in ids for r in by[pid].values())
    has16 = all(all(j in by[pid] and (pid, j) in ge for j in range(16)) for pid in ids)
    out = dict(tag=a.tag, config=CFG, n_prompts=len(ids), ids=ids, nfe_grid=sorted({by[pid][0]["nfe_grid"] for pid in ids}),
               nfe_expected=sorted({by[pid][0]["nfe_expected"] for pid in ids}), nfe_ok=bool(nfe_ok), code_sha=code_sha()[0],
               command="python -m mosaic.highacc.onlinecheck " + " ".join(argv or sys.argv[1:]), checks={})
    passed = nfe_ok
    md_ = [f"# Online-sampler check of the pool simulation ({CFG})\n",
           f"{len(ids)} test prompts; one online grid per prompt (8 slots; k=4 = first 4 picks, k=8 = all); simulated expectation from "
           f"{a.sim_exp}/perprompt.npz on the same prompts. NFE per grid: online {out['nfe_grid']} vs formula {out['nfe_expected']} "
           f"-> {'OK' if nfe_ok else 'MISMATCH'}.\n",
           "| verifier | k | metric | online | simulated | online - sim [95% CI] | CI contains 0 | within margin | verdict |",
           "|---|---|---|---|---|---|---|---|---|"]
    for v, src in (("geneval", ge), ("softtifa", st)):
        if v == "softtifa" and not all((pid, j) in st for pid in ids for j in range(8)):
            out["checks"][v] = "missing Soft-TIFA scores"
            continue
        for k in KS:
            if f"{v}|{k}|{CFG}" not in Z.files:
                continue
            on = np.zeros((len(ids), 2))
            for i, pid in enumerate(ids):
                keys, cors = [], []
                for j in range(k):
                    row = ge[(pid, j)]
                    c = bool(src[(pid, j)]["correct"])
                    cors.append(c)
                    if c:
                        keys.append(md.geneval_mode_key(meta[pid], dict(row, correct=True)))
                on[i] = (len(set(keys)), np.mean(cors))
            S = Z[f"{v}|{k}|{CFG}"][[zid[pid] for pid in ids]]
            for mi, (name, margin) in enumerate((("coverage", COV_MARGIN), ("accuracy", ACC_MARGIN))):
                d = on[:, mi] - S[:, mi]
                ci = boot(d, a.B, seed=k * 10 + mi)
                c0 = ci["lo"] <= 0 <= ci["hi"]
                inm = abs(ci["mean"]) <= margin
                ok = c0 and inm
                if v == "geneval":
                    passed &= ok
                out["checks"].setdefault(v, {}).setdefault(str(k), {})[name] = dict(online=float(on[:, mi].mean()), sim=float(S[:, mi].mean()),
                                                                                    diff=ci, ci_contains_0=c0, within_margin=inm, ok=ok)
                f = "{:.3f}" if name == "accuracy" else "{:.2f}"
                md_.append(f"| {v} | {k} | {name} | {f.format(on[:, mi].mean())} | {f.format(S[:, mi].mean())} | "
                           f"{ci['mean']:+.3f} [{ci['lo']:+.3f}, {ci['hi']:+.3f}] | {c0} | {inm} | {'ok' if ok else 'FAIL'} |")
    # online member vs MOSAIC / best single setting (dev-chosen in the mosaic exp), paired on the online prompts
    if a.mosaic_exp:
        from ..compose.grid_eval import boot_ci
        MS = json.load(open(os.path.join(RESULTS, "highacc", a.mosaic_exp, "summary.json")))
        MZ = np.load(os.path.join(RESULTS, "highacc", a.mosaic_exp, "perprompt.npz"))
        mz = {pid: i for i, pid in enumerate(MZ["ids"])}
        md_ += ["\n## Online SEL member vs MOSAIC and best single setting (paired, references dev-chosen in " + a.mosaic_exp + ")\n",
                "| verifier | k | acc >= | online cov / acc | reference | ref cov / acc | Δcov [95% CI] | Δacc pts |", "|---|---|---|---|---|---|---|---|"]
        for v, src in (("geneval", ge), ("softtifa", st)):
            for k in ((4, 8, 16) if has16 else (4, 8)):
                if not all((pid, j) in src for pid in ids for j in range(k)):
                    continue
                on = np.array([[len({md.geneval_mode_key(meta[pid], dict(ge[(pid, j)], correct=True)) for j in range(k)
                                     if src[(pid, j)]["correct"]}), np.mean([bool(src[(pid, j)]["correct"]) for j in range(k)])] for pid in ids])
                out.setdefault("online", {}).setdefault(v, {})[str(k)] = dict(cov=float(on[:, 0].mean()), acc=float(on[:, 1].mean()),
                                                                             nfe_grid=2 * (16 * 4 * k + 24 * k))
                for t in ("0.90", "0.92", "0.94"):
                    row = MS["results"][v].get(str(k), {}).get("by_threshold", {}).get(t, {})
                    for ref in ("MOSAIC (corridor portfolio)", "best knob"):
                        if ref not in row:
                            continue
                        R = MZ[f"{v}|{k}|{row[ref]['choice']}"][[mz[pid] for pid in ids]]
                        d = boot_ci(on[:, 0] - R[:, 0], 1000)
                        out.setdefault("vs_refs", {}).setdefault(v, {}).setdefault(str(k), {}).setdefault(t, {})[ref] = dict(
                            ref_choice=row[ref]["choice"], ref_cov=float(R[:, 0].mean()), ref_acc=float(R[:, 1].mean()), d_cov=d,
                            d_acc=float((on[:, 1] - R[:, 1]).mean()))
                        md_.append(f"| {v} | {k} | {t} | {on[:, 0].mean():.2f} / {on[:, 1].mean():.3f} | {ref.split(' (')[0]} | "
                                   f"{R[:, 0].mean():.2f} / {R[:, 1].mean():.3f} | {d['mean']:+.2f} [{d['lo']:+.2f}, {d['hi']:+.2f}] | "
                                   f"{100 * (on[:, 1] - R[:, 1]).mean():+.1f} |")
    out["verdict"] = "PASS" if passed else "FAIL"
    md_.append(f"\n**Verdict (primary = GenEval detector, all four cells ok + NFE exact): {out['verdict']}.** Soft-TIFA rows are secondary.")
    od = os.path.join(RESULTS, "highacc", "onlinecheck")
    os.makedirs(od, exist_ok=True)
    json.dump(out, open(os.path.join(od, "summary.json"), "w"), indent=1)
    open(os.path.join(od, "REPORT.md"), "w").write("\n".join(md_) + "\n")
    print("\n".join(md_))


if __name__ == "__main__":
    main()
