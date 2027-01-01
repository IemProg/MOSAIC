"""B1 figures from results/ideas/drift/*.json -> results/ideas/drift/fig_drift.{pdf,png}.

(a) real data: change of the base-majority mode's share (T1) and cross-run increment correlation (T2).
(b) tabular sim: conditional debt vs steps, vanilla GRPO in the two geometries (bias vs pure drift), G = 8 vs 32.
(c) 2-D flow toy: cross-seed correlation and D8 per config (if present).
"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

_ROOT = os.environ.get("MOSAIC_ROOT", os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..")))
D = os.path.join(_ROOT, "results", "ideas", "drift")
C1, C2, C3, C4 = "#2a78d6", "#eb6834", "#1baf7a", "#eda100"
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"
plt.rcParams.update({"font.size": 8, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6})
fig, ax = plt.subplots(1, 3, figsize=(10, 2.9))

rm = json.load(open(os.path.join(D, "real_modes.json")))["official"]
names = ["kl", "nokl", "nft"]
lab = {"kl": "Flow-GRPO KL", "nokl": "Flow-GRPO no-KL", "nft": "DiffusionNFT"}
for i, n in enumerate(names):
    v = rm["T1"][n]["d_top"]
    ax[0].bar(i, v[0], width=0.6, color=C1, zorder=3)
    ax[0].errorbar(i, v[0], yerr=[[v[0] - v[1]], [v[2] - v[0]]], color=INK, capsize=3, lw=1, zorder=4)
pairs = [("kl|nokl", "KL|no-KL"), ("kl|nft", "KL|NFT"), ("nokl|nft", "no-KL|NFT")]
for i, (k, l) in enumerate(pairs):
    v = rm["T2"][k]["r"]
    ax[0].bar(4 + i, v[0], width=0.6, color=C2, zorder=3)
    ax[0].errorbar(4 + i, v[0], yerr=[[v[0] - v[1]], [v[2] - v[0]]], color=INK, capsize=3, lw=1, zorder=4)
ax[0].axhline(0, color=INK2, lw=0.8)
ax[0].set_xticks(list(range(3)) + [4, 5, 6])
ax[0].set_xticklabels(["KL", "no-KL", "NFT"] + [l for _, l in pairs], rotation=30, ha="right")
ax[0].set_title("(a) real SD3.5-M GenEval models", loc="left", color=INK)
ax[0].text(1, 0.62, "share change of the\nbase's top mode", color=INK2, ha="center", fontsize=7)
ax[0].text(5, 0.75, "cross-run correlation of\nshare increments (drift: 0)", color=INK2, ha="center", fontsize=7)
ax[0].set_ylim(-0.35, 0.9)

st = json.load(open(os.path.join(D, "sim_tabular.json")))
for key, col, ls, l in (("peaked|pg|G8", C1, "-", "density ~ mass, G=8"), ("peaked|pg|G32", C1, "--", "density ~ mass, G=32"),
                        ("wide|pg|G8", C2, "-", "equal density (neutral), G=8"), ("wide|pg|G32", C2, "--", "equal density, G=32")):
    tr = st["traj"][key]
    t = np.array(sorted(map(int, tr)))
    ax[1].plot(np.maximum(t, 1), [tr[str(x)]["debt"] for x in t], color=col, ls=ls, lw=1.6, label=l)
ax[1].set_xscale("log")
ax[1].set_xlabel("GRPO steps (eta 0.5, beta 0)")
ax[1].set_ylabel("conditional debt D8(base) - D8")
ax[1].set_title("(b) tabular softmax, exact GRPO", loc="left", color=INK)
ax[1].legend(frameon=False, fontsize=6.5)

p = os.path.join(D, "sim_flow2d.json")
if os.path.exists(p):
    sf = json.load(open(p))["runs"]
    ks = sorted(sf)
    for i, k in enumerate(ks):
        o = sf[k]["ode"]
        ax[2].scatter(o["D8_base"] - o["D8"], o["r_cross_seed"], s=22, color=C1 if k.startswith("cyclic") else C2, zorder=3)
    ax[2].scatter([], [], color=C1, label="per-prompt majorities (cyclic)")
    ax[2].scatter([], [], color=C2, label="global majority (global)")
    ax[2].axhline(0, color=INK2, lw=0.8)
    ax[2].set_xlabel("conditional debt D8(base) - D8 (ODE)")
    ax[2].set_ylabel("cross-seed correlation of increments")
    ax[2].legend(frameon=False, fontsize=6.5, loc="upper right", bbox_to_anchor=(1.0, 0.68))
ax[2].set_title("(c) 2-D flow matching + Flow-GRPO", loc="left", color=INK)
fig.tight_layout()
for e in ("pdf", "png"):
    fig.savefig(os.path.join(D, f"fig_drift.{e}"), dpi=200)
