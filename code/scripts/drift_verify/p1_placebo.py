"""P1 base-vs-base placebo for T2 with ONE fixed block assignment (the all-permutation average is identically 0).
'A' = base Q0, 'B' = base Q1, refs base Q2 / Q3; normalised by the real kl|nft norms (v1 labels).
python3 code/scripts/drift_verify/p1_placebo.py"""
import os, sys, runpy
import numpy as np
sys.argv = [sys.argv[0], "/dev/null/x"]
# reuse loaders/labels from real_checks without running its analyses: exec up to the T2 section
src = open(os.path.join(os.path.dirname(__file__), "real_checks.py")).read()
src = src[:src.index("L += [\"## T2.")]
src = src.replace("# ------------------------------------------------------------------------------------------- C descriptive", "if False:\n  pass\n# C skipped")
g = {"__file__": os.path.join(os.path.dirname(__file__), "real_checks.py")}
exec(compile(src.split("# C skipped")[0] + src[src.index("# ------------------------------------------------------------------------------------------- label sets"):], "rc", "exec"), g)
sh, Q, LABS, mean_ci, t2_terms = g["sh"], g["Q"], g["LABS"], g["mean_ci"], g["t2_terms"]
for nm in ("v1", "layout"):
    xy, xx, yy = t2_terms(LABS[nm], "kl", "nft")
    nrm = np.sqrt(xx.mean() * yy.mean())
    for (a, b, r1, r2) in ((0, 1, 2, 3), (2, 3, 0, 1), (0, 2, 1, 3)):
        v = []
        for p, (lab, M) in LABS[nm].items():
            s = [sh(lab["base"], M, Q[i]) for i in (a, b, r1, r2)]
            if any(x is None for x in s):
                continue
            v.append((s[0] - s[2]) @ (s[1] - s[3]))
        ci = mean_ci(np.array(v) / nrm)
        print(f"{nm} assignment A=Q{a} B=Q{b} refs Q{r1},Q{r2}: placebo r = {ci[0]:+.3f} [{ci[1]:+.3f}, {ci[2]:+.3f}] (P={ci[3]})")
