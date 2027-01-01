"""Load the paper's analysis_final.py protocol (head exec'd unchanged, as baselines_offline.py does) for one pair.
mosaic env, CPU only. Used by the review_checks scripts (reviewer round 2026-11-13)."""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
SCRIPTS = os.path.dirname(HERE)
CODE = os.path.dirname(SCRIPTS)
ROOT = os.path.dirname(CODE)
RES = os.path.join(ROOT, "results")
sys.path.insert(0, CODE)
sys.path.insert(0, SCRIPTS)

# the exact final.json commands of the Tab. 2 rows (from each final.json 'command')
PAIRS = {
    "sd35-geneval-nokl": ["--L", "geneval_nokl", "--extra", "pv1-geneval_nokl|a=0.75;pv1-geneval_nokl|a=0.5;pv3-geneval_nokl"],
    "sd35-geneval-kl": ["--L", "geneval_kl"],
    "flux-geneval": ["--pair", "flux-geneval", "--pv", "pv1-geneval_shi"],
    "flux-pick": ["--pair", "flux-pick", "--pv", "pv2-pickscore_shi"],
    "sd35-pick-kl": ["--pair", "sd35-pick-kl", "--pv", "pv2-pickscore_kl"],
    "sdxl-dpo": ["--pair", "sdxl-dpo", "--pv", "pv2-dpo|cfg=5.0"],
}
FINAL = {"sd35-geneval-nokl": os.path.join(RES, "e2", "geneval200__geneval_nokl"), "sd35-geneval-kl": os.path.join(RES, "e2", "geneval200__geneval_kl")}


def final_dir(pair):
    return FINAL.get(pair, os.path.join(RES, "e2b", pair))


def load(pair, ks="8", extra_args=()):
    fin = os.path.join(SCRIPTS, "analysis_final.py")
    argv0 = list(sys.argv)
    sys.argv = [fin] + PAIRS[pair] + ["--ks", ks, "--B", "500", "--H", "2"] + list(extra_args)
    G = {"__file__": fin, "__name__": "final_lib"}
    src = open(fin).read()
    exec(compile(src.split("\nFAMS = [")[0], "analysis_final.py(head)", "exec"), G)
    # also the FAMS/run definitions (unchanged), stopping before the output loop
    rest = src.split("\nFAMS = [")[1].split("\nCONTRASTS = [")[0]
    exec(compile("FAMS = [" + rest, "analysis_final.py(run)", "exec"), G)
    sys.argv = argv0
    return G
