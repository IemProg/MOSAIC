"""Print the member list of the E2 corridor sweep (PLAN.md §3.3) for one sharpener, ';'-separated.

python scripts/corridor_members.py --sharp geneval_kl --w_rlg 1.4 [--group all|weights|scores|time|knobs]
Endpoints (base, <sharp>) come from the E1 pools and are not repeated here.
"""
import argparse

ap = argparse.ArgumentParser()
ap.add_argument("--sharp", required=True)
ap.add_argument("--w_rlg", type=float, default=1.4, help="RLG extrapolation weight (1.4 GenEval, 2.8 OCR)")
ap.add_argument("--group", default="all")
a = ap.parse_args()
L = a.sharp
G = {
    "weights": [f"{L}|a={x}" for x in (0.25, 0.5, 0.75, 1.25, 1.5)],
    "scores": [f"vmix:{L}|a={x}" for x in (0.25, 0.5, 0.75, a.w_rlg)] + ([f"vmix:{L}|a=2.0"] if a.w_rlg != 2.0 else []),
    "time": [f"tsw:{L}|tau={t}" for t in (0.2, 0.4, 0.6)] + [f"tsw:{L}|tau={t},rev=1" for t in (0.2, 0.4, 0.6)],
    "knobs": [f"{L}|cfg=3", f"{L}|cfg=7", f"{L}|eta=0.5", f"{L}|eta=0.8", f"{L}|cads=0.05", f"{L}|cads=0.1", f"{L}|ig=0.2-0.8",
              "base|cfg=3", "base|cfg=7",
              # calibrated 2026-10-24 on knobcal12 (results/knob_calibration.json): latent particle guidance
              # (couples the 16 images of a prompt batch) and initial-noise temperature
              f"{L}|pg=0.02", f"{L}|pg=0.05", f"{L}|temp=1.1", f"{L}|temp=1.2"],
}
# P0 subset (PLAN.md §3.3 priorities): ~20 cost units per prompt-image instead of ~38
G["p0"] = ([f"{L}|a={x}" for x in (0.25, 0.5, 0.75, 1.25)] + [f"vmix:{L}|a=0.5", f"vmix:{L}|a={a.w_rlg}"]
           + G["time"] + [f"{L}|cfg=3", f"{L}|cfg=7", f"{L}|eta=0.8", f"{L}|cads=0.1", f"{L}|ig=0.2-0.8",
                          f"{L}|pg=0.02", f"{L}|pg=0.05"])
G["p1"] = [m for g in ("weights", "scores", "knobs") for m in G[g] if m not in G["p0"]]
groups = [g for g in G if g not in ("p0", "p1")] if a.group == "all" else a.group.split(",")
print(";".join(m for g in groups for m in G[g]))
