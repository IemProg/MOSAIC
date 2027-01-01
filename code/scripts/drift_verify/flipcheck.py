"""Flip-invariance of the GenEval verifier (VERIFY.md (d)).  GPU, `geneval` env, scorer mosaic.score_geneval UNCHANGED.

  smoke: 32 base GenEval150 images (2 per prompt of the first 16 prompts by sha256(id), seeds 0-1).  (1) re-score the
         ORIGINAL files and require exact equality (correct, strict_correct, score, sig, dets) with the stored
         scores_geneval.jsonl; (2) mirror + score the same 32.  Writes results/ideas/drift/flipcheck/SMOKE_OK only if (1)
         is exact for all 32.
  run:   all base GenEval150 images (150 x 32): mirror (PIL FLIP_LEFT_RIGHT on the decoded pixels, saved lossless PNG
         under $MOSAIC_DATA/flipcheck/sd35m_base_geneval150/<id>/<jjj>.png), score the PNG, append to
         results/ideas/drift/flipcheck/scores_mirror.jsonl (resumable).
Analysis on CPU afterwards: code/scripts/drift_verify/flipcheck_report.py.
"""
import hashlib, json, os, sys, time
ROOT = os.environ.get("MOSAIC_ROOT", os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..")))
sys.path.insert(0, os.path.join(ROOT, "code"))
from PIL import Image
from mosaic.io import load_prompts, read_jsonl, read_jsonl_glob, append_jsonl
from mosaic.compose.splits import geneval150
from mosaic.paths import DATA
from mosaic.score_geneval import GenEvalScorer

MODE = sys.argv[1]
OUTD = os.path.join(ROOT, "results/ideas/drift/flipcheck")
IMGD = os.path.join(DATA, "flipcheck", "sd35m_base_geneval150")
RD = os.path.join(ROOT, "results/sd35m/base/geneval150_e2")
os.makedirs(OUTD, exist_ok=True); os.makedirs(IMGD, exist_ok=True)
FILES = [os.path.abspath(__file__), os.path.join(ROOT, "code/mosaic/score_geneval.py")]
CODE_SHA = hashlib.sha256(b"".join(open(f, "rb").read() for f in FILES)).hexdigest()[:16]
print(f"code_sha={CODE_SHA} mode={MODE}", flush=True)
META = {p["id"]: p for p in load_prompts("geneval200")}
G150 = [p["id"] for p in geneval150()]
IDX = {(r["id"], r["j"]): r["path"] for r in read_jsonl_glob(os.path.join(RD, "index", "*.jsonl")) if "path" in r}
OLD = {(r["id"], r["j"]): r for r in read_jsonl(os.path.join(RD, "scores_geneval.jsonl"))}
KEYS = ("correct", "strict_correct", "score", "sig", "dets")
if MODE == "smoke":
    ids = sorted(G150, key=lambda i: hashlib.sha256(i.encode()).hexdigest())[:16]
    todo = [(i, j) for i in ids for j in (0, 1)]
else:
    todo = [(i, j) for i in G150 for j in range(32)]
assert all(k in IDX and k in OLD for k in todo), "missing index/score rows"
sc = GenEvalScorer()
BATCH = 16


def mirror(key):
    p = os.path.join(IMGD, key[0], f"{key[1]:03d}.png")
    if not os.path.exists(p):
        os.makedirs(os.path.dirname(p), exist_ok=True)
        Image.open(IDX[key]).convert("RGB").transpose(Image.FLIP_LEFT_RIGHT).save(p)
    return p


if MODE == "smoke":
    bad, orig = [], []
    for b in range(0, len(todo), BATCH):
        ks = todo[b:b + BATCH]
        res = sc.score([Image.open(IDX[k]).convert("RGB") for k in ks], [META[k[0]] for k in ks])
        orig += [dict(id=k[0], j=k[1], stored=OLD[k], rescored=r) for k, r in zip(ks, res)]
        for k, r in zip(ks, res):
            diff = [f for f in KEYS if json.dumps(r[f], sort_keys=True) != json.dumps(OLD[k][f], sort_keys=True)]
            if diff:
                bad.append((k, diff))
    print(f"[smoke] original re-score: {len(todo) - len(bad)}/{len(todo)} exact; mismatches: {bad[:5]}", flush=True)
    mres = []
    for b in range(0, len(todo), BATCH):
        ks = todo[b:b + BATCH]
        res = sc.score([Image.open(mirror(k)).convert("RGB") for k in ks], [META[k[0]] for k in ks])
        mres += [dict(id=k[0], j=k[1], tag=META[k[0]]["tag"], **r) for k, r in zip(ks, res)]
    agree = sum(m["correct"] == OLD[(m["id"], m["j"])]["correct"] for m in mres)
    print(f"[smoke] mirrored: correct agreement {agree}/{len(mres)}", flush=True)
    json.dump(dict(code_sha=CODE_SHA, n=len(todo), exact=len(todo) - len(bad), mismatches=[[list(k), d] for k, d in bad],
                   mismatch_rows=[o for o in orig if (o["id"], o["j"]) in {k for k, _ in bad}], mirrored=mres), open(os.path.join(OUTD, os.environ.get("FLIPCHECK_SMOKE_JSON", "smoke.json")), "w"), indent=1)
    if not bad:
        open(os.path.join(OUTD, "SMOKE_OK"), "w").write(
            f"{time.strftime('%F %T')} job={os.environ.get('SLURM_JOB_ID', 'local')} code_sha={CODE_SHA} "
            f"original re-score exact {len(todo)}/{len(todo)}; mirrored correct agreement {agree}/{len(mres)}\n")
        print("[smoke] SMOKE_OK written", flush=True)
    else:
        print("[smoke] NOT exact -> no SMOKE_OK", flush=True); sys.exit(4)
else:
    outp = os.path.join(OUTD, "scores_mirror.jsonl")
    done = {(r["id"], r["j"]) for r in read_jsonl(outp)} if os.path.exists(outp) else set()
    todo = [k for k in todo if k not in done]
    print(f"[run] {len(todo)} to score ({len(done)} done)", flush=True)
    t0 = time.time()
    for b in range(0, len(todo), BATCH):
        ks = todo[b:b + BATCH]
        res = sc.score([Image.open(mirror(k)).convert("RGB") for k in ks], [META[k[0]] for k in ks])
        append_jsonl(outp, [dict(id=k[0], j=k[1], tag=META[k[0]]["tag"], code_sha=CODE_SHA, **r) for k, r in zip(ks, res)])
        if b % (BATCH * 20) == 0:
            print(f"  {b + len(ks)}/{len(todo)} {(time.time() - t0) / (b + len(ks)):.3f}s/img", flush=True)
    open(os.path.join(OUTD, "RUN_DONE"), "w").write(f"{time.strftime('%F %T')} code_sha={CODE_SHA}\n")
    print("[run] DONE", flush=True)
