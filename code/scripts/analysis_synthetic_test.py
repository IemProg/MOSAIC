"""Known-answer test for scripts/e2_frontier.py and scripts/analysis_q1.py (PLAN_v3 §6). CPU, ~1 min.

python scripts/analysis_synthetic_test.py     (mosaic env) -> prints PASS/FAIL per check; exit 1 on any FAIL.

Builds a synthetic results tree under a temp MOSAIC_ROOT (configs symlinked) with single-object GenEval prompts whose
modes are colours of one fixed box, n = 16 seeds per member, identical across 40 prompts, so every expected value is a
closed-form hypergeometric number (derived by hand below, not with mosaic code):
  L  (geneval_nokl):           16/16 correct, all one mode A                     -> cov_L(k) = 1
  B  (base):                    8/16 correct, one image in each of 8 modes M1..M8 -> P(hit Mi | b images) = b/16
  X  (geneval_nokl|pg=0.05):   16/16 correct; scenario-dependent modes (below)
  Y  (geneval_nokl|pg=0.02):   12/16 correct (pass@1 75%: fails the +-2 pt accuracy match), 12 modes M1..M12 -> never X
Scenarios (expected Q1 branch at k = 4):
  s1  X: 8 in A, 8 in A'       cov_X(4) = 2(1 - C(8,4)/C(16,4)) = 1.9231; MOSAIC (1 L + 3 B) = 1 + 3/2 = 2.5    -> A1
  s2  X: 4 each in A,A',A'',A''' cov_X(4) = 4(1 - C(12,4)/C(16,4)) = 2.9121; {X,B} best (3 X + 1 B)
                                 = 4(1 - C(12,3)/C(16,3)) + 1/2 = 2.9286 > X; MOSAIC 2.5 < X                       -> A2
  s3  X: 2 each in M1..M8 (the base's modes) cov_X(4) = 8(1 - C(14,4)/C(16,4)) = 3.6; adding B cannot add a mode   -> A3
      ({X,B,L} = {X,L} = 3.8 > X: the gain comes from L, so it must not count for A2)
e2_frontier checks (s1): two-member split best at k=4 = 2.5 with budget (1,3); cov_X(4) = 1.9231; pass_L = 1;
  3-grid {L,B,X} best at k=4 = 2.5333 (0,2,2): X2 covers A,A' w.p. 1 - C(8,2)/C(16,2) each, B2 adds 2/16 x 8 = 1.
"""
import json
import os
import shutil
import subprocess
import sys
import tempfile
from math import comb

HERE = os.path.dirname(os.path.abspath(__file__))
CODE = os.path.dirname(HERE)
REAL_ROOT = os.path.dirname(CODE)
PY = sys.executable
N, P = 16, 40
COLS = ["red", "blue", "green", "yellow", "purple", "orange", "pink", "brown", "white", "black", "gray", "cyan"]
# colours used: A = red, A' = blue, A'' = green, A''' = yellow; base modes M1..M8 = purple..cyan (indices 4..11)
BOX = [100.0, 100.0, 300.0, 300.0, 0.99]


def row(pid, j, colour):
    if colour is None:
        return dict(id=pid, j=j, tag="single_object", correct=False, score=0.0, reason="synthetic", sig="", dets={})
    return dict(id=pid, j=j, tag="single_object", correct=True, score=1.0, reason="", sig=f"cup:1:{colour}", dets={"cup": [BOX]})


def write_member(root, tag, colours):
    d = os.path.join(root, "results", "sd35m", tag, "syn40")
    os.makedirs(d, exist_ok=True)
    with open(os.path.join(d, "scores_geneval.jsonl"), "w") as f:
        for p in range(P):
            for j in range(N):
                f.write(json.dumps(row(f"syn_{p:03d}", j, colours[j])) + "\n")


def build(root, scenario):
    os.makedirs(os.path.join(root, "data", "prompts"), exist_ok=True)
    os.symlink(os.path.join(REAL_ROOT, "configs"), os.path.join(root, "configs"))
    with open(os.path.join(root, "data", "prompts", "syn40.jsonl"), "w") as f:
        for p in range(P):
            f.write(json.dumps(dict(id=f"syn_{p:03d}", tag="single_object", include=[{"class": "cup", "count": 1}],
                                    prompt="a photo of a cup")) + "\n")
    base_modes = COLS[4:12]
    write_member(root, "geneval_nokl", ["red"] * N)
    write_member(root, "base", base_modes + [None] * 8)
    X = {"s1": ["red"] * 8 + ["blue"] * 8,
         "s2": ["red"] * 4 + ["blue"] * 4 + ["green"] * 4 + ["yellow"] * 4,
         "s3": [c for c in base_modes for _ in range(2)]}[scenario]
    write_member(root, "geneval_nokl__pg0.05", X)
    write_member(root, "geneval_nokl__pg0.02", (COLS[4:12] + ["red", "blue", "green", "yellow"]) + [None] * 4)


def run(root, script, extra):
    env = dict(os.environ, MOSAIC_ROOT=root, PYTHONPATH=CODE, PYTHONNOUSERSITE="1")
    cmd = [PY, os.path.join(HERE, script), "--bench", "syn40", "--L", "geneval_nokl",
           "--members", "geneval_nokl|pg=0.05;geneval_nokl|pg=0.02", "--n", str(N), "--ks", "1,2,4,8", "--out", os.path.join(root, "out")] + extra
    r = subprocess.run(cmd, env=env, capture_output=True, text=True)
    if r.returncode:
        print(r.stdout[-2000:], r.stderr[-3000:])
        raise SystemExit(f"{script} failed")
    return os.path.join(root, "out")


fails = 0


def check(name, got, exp, tol=1e-3):
    global fails
    ok = abs(got - exp) <= tol
    fails += not ok
    print(f"{'PASS' if ok else 'FAIL'} {name}: got {got:.4f}, expected {exp:.4f}")


def check_eq(name, got, exp):
    global fails
    ok = got == exp
    fails += not ok
    print(f"{'PASS' if ok else 'FAIL'} {name}: got {got}, expected {exp}")


h = lambda m, b: 1 - comb(N - m, b) / comb(N, b)  # noqa: E731  P(hit a mode with m of N images | b draws)
tmp = tempfile.mkdtemp(prefix="syn_e2_")
try:
    # ---------------- e2_frontier.py (scenario s1)
    r1 = os.path.join(tmp, "s1"); build(r1, "s1")
    fr = json.load(open(os.path.join(run(r1, "e2_frontier.py", ["--score", "geneval"]), "frontier.json")))
    check("e2 two-member best cov@4", fr["two_member"]["cov@4"]["best"], 2.5)
    check_eq("e2 two-member best budget @4", tuple(fr["two_member"]["cov@4"]["bud"]), (1, 3))
    check("e2 two-member held-out cov@4", fr["two_member"]["cov@4"]["heldout"], 2.5)
    check("e2 cov_X@4", fr["members"]["geneval_nokl|pg=0.05"]["4"]["cov"], 2 * h(8, 4))
    check("e2 cov_B@8", fr["members"]["base"]["8"]["cov"], 8 * 8 / 16)
    check("e2 cov_L@8", fr["members"]["geneval_nokl"]["8"]["cov"], 1.0)
    check("e2 pass_L@1", fr["members"]["geneval_nokl"]["1"]["pass"], 1.0)
    check("e2 pass_B@2", fr["members"]["base"]["2"]["pass"], h(8, 2))
    check("e2 3-grid best cov@4 {L,B,X}", fr["members"]["geneval_nokl|pg=0.05"]["4"]["cov_3grid_best"], 2 * h(8, 2) + 2 * 8 / 16)
    check_eq("e2 3-grid budget @4 (L,B,X)", tuple(fr["members"]["geneval_nokl|pg=0.05"]["4"]["cov_3grid_bud"]), (0, 2, 2))
    check("e2 beats-both X@4 (cov)", fr["members"]["geneval_nokl|pg=0.05"]["4"]["cov_beats_both"], 0.0)
    check("e2 beats-both Y@8 (cov)", fr["members"]["geneval_nokl|pg=0.02"]["8"]["cov_beats_both"],
          1.0 if 12 * h(1, 8) > max(1, 4) else 0.0)
    # ---------------- analysis_q1.py, three scenarios
    exp = {"s1": ("A1", 2.5, 2 * h(8, 4)), "s2": ("A2", 2.5, 4 * h(4, 4)), "s3": ("A3", 2.5, 8 * h(2, 4))}
    for sc, (verdict, mosaic, covx) in exp.items():
        r = os.path.join(tmp, sc + "q")
        build(r, sc)
        q = json.load(open(os.path.join(run(r, "analysis_q1.py", ["--B", "20", "--H", "2", "--n_rep", "10"]), "analysis_q1.json")))
        k4 = q["per_k"]["4"]
        check(f"q1 {sc} MOSAIC cov@4", k4["point"]["MOSAIC"]["cov"], mosaic)
        check(f"q1 {sc} X cov@4", k4["point"]["X"]["cov"], covx)
        check_eq(f"q1 {sc} X is pg=0.05 (Y excluded by accuracy match)", k4["point"]["X"]["choice"], "geneval_nokl|pg=0.05")
        check(f"q1 {sc} base pass@4", k4["point"]["B"]["passk"], h(8, 4))
        check(f"q1 {sc} MOSAIC pass@4 (has >=1 L image)", k4["point"]["MOSAIC"]["passk"], 1.0)
        if sc == "s3":   # L adds mode A on top of X (3 X + 1 L = 8(1 - C(14,3)/C(16,3)) + 1 = 3.8); B adds nothing
            check("q1 s3 {X,L} cov@4", k4["point"]["XL"]["cov"], 8 * h(2, 3) + 1)
            check("q1 s3 {X,B,L} - {X,L} @4", k4["diff"]["XBL-XL"], 0.0)
        if sc == "s2":
            check("q1 s2 {X,B} cov@4", k4["point"]["XB"]["cov"], 4 * h(4, 3) + 0.5)
        check_eq(f"q1 {sc} verdict k=4", k4["verdict"], verdict)
finally:
    shutil.rmtree(tmp, ignore_errors=True)
print("ALL PASS" if not fails else f"{fails} FAIL(S)")
sys.exit(1 if fails else 0)
