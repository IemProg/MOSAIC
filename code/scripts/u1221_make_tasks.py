"""Writes results/gpu_plan_1221/tasks.txt (task list for mosaic/backbones/jobs/u1221_lane.sh).

2026-12-21 CVPR reviewer improvement experiments (Priority 1 -> 4):
  P1: Causal prompt-order swap experiment on geneval_twoobj_swap27 (n=16, 4 SD3.5-M + 2 FLUX members + GenEval detector + eval)
  P2: Fresh independent-seed mixed-grid validation on diversity_v3_100 (--j0 16 --n 8 --tag indep; isolated from locked files)
  P3: Complete APG (ICLR 2025) dev split + OSCAR (2025) full 150x16 on SD3.5-M GenEval150 + eval
  P4: OOD prompt transfer check (geneval_nokl, pv2-geneval_nokl, pv2-geneval_nokl|a=0.75 on diversity_v3_100, n=16)

NOTE: Never calls post_v3.sh because post_v3.sh writes markers into results/audit/markers/. Instead, invokes the exact
individual scorer commands directly so only the new run directories are written.

Usage:
  python3 code/scripts/u1221_make_tasks.py
"""
import os

ROOT = os.environ.get("MOSAIC_ROOT", os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
R = os.path.join(ROOT, "results", "gpu_plan_1221")
GP = os.environ.get("MOSAIC_PYTHON", "python")
GE = os.environ.get("GENEVAL_PYTHON", "python")

T = []   # (id, reqs_str, cmd)


def add(tid, reqs, cmd):
    assert "\t" not in cmd, f"tab in command for {tid}"
    T.append((tid, ",".join(reqs) if reqs else "-", cmd))


def div_post_cmd(fam, bench, members, tag=""):
    ta = f" --tag {tag}" if tag else ""
    return (
        f"{GP} -W ignore -m mosaic.score_vqa --family {fam} --members '{members}' --bench {bench} --task soft_tifa{ta}"
        f" && {GP} -W ignore -m mosaic.backbones.vlm_attrs --family {fam} --members '{members}' --bench {bench}{ta}"
        f" && {GP} -W ignore -m mosaic.embed --family {fam} --members '{members}' --bench {bench} --models dinov2,clip{ta}"
        f" && {GE} -W ignore -m mosaic.score_quality --family {fam} --members '{members}' --bench {bench}{ta}"
    )


def geneval_post_cmd(fam, bench, members, tag=""):
    ta = f" --tag {tag}" if tag else ""
    return (
        f"{GE} -W ignore -m mosaic.score_geneval --family {fam} --members '{members}' --bench {bench}{ta}"
        f" && {GP} -W ignore -m mosaic.embed --family {fam} --members '{members}' --bench {bench} --models dinov2,clip{ta}"
        f" && {GE} -W ignore -m mosaic.score_quality --family {fam} --members '{members}' --bench {bench}{ta}"
    )


# ---------------------------------------------------------------------------
# Priority 1: Causal Prompt-Order Swap Experiment (~2.5 GPU-h total)
# ---------------------------------------------------------------------------
SWAP_JSONL = os.path.join(ROOT, "data", "prompts", "geneval_twoobj_swap27.jsonl")
p1_specs = [
    ("s35_base", "sd35m", "base", 16),
    ("s35_kl", "sd35m", "geneval_kl", 16),
    ("s35_nokl", "sd35m", "geneval_nokl", 16),
    ("s35_nft", "sd35m", "nft_multi|cfg=1.0", 16),
    ("fx_base", "flux", "base", 8),
    ("fx_shi", "flux", "geneval_shi", 8),
]
p1_det_reqs = []
for key, fam, mem, bs in p1_specs:
    sid = f"p1_{key}"
    did = f"p1_det_{key}"
    add(sid, [SWAP_JSONL],
        f"{GP} -u -m mosaic.sample --family {fam} --members '{mem}' --bench geneval_twoobj_swap27 --n 16 --batch {bs}")
    add(did, [f"task:{sid}"],
        f"{GE} -W ignore -m mosaic.score_geneval --family {fam} --members '{mem}' --bench geneval_twoobj_swap27")
    p1_det_reqs.append(f"task:{did}")

add("eval_swap", p1_det_reqs,
    f"{GP} -W ignore scripts/u1221_eval_swap.py --out_dir {ROOT}/results/rev_dec2026/layout")

# ---------------------------------------------------------------------------
# Priority 2: Fresh Independent-Seed Mixed-Grid Validation (~4.2 GPU-h total)
# Disjoint seeds j=16..23 saved to diversity_v3_100__indep (locked files untouched)
# ---------------------------------------------------------------------------
p2_specs = [
    ("s35_base", "sd35m", "base", "", 16),
    ("s35_pkl", "sd35m", "pickscore_kl", "", 16),
    ("sx_base", "sdxl", "base|cfg=5.0", "", 4),
    ("sx_dpo", "sdxl", "dpo|cfg=5.0", " --full dpo", 4),
]
p2_post_reqs = []
for key, fam, mem, extra, bs in p2_specs:
    sid = f"p2_{key}"
    pid = f"p2_post_{key}"
    add(sid, [],
        f"{GP} -u -m mosaic.sample --family {fam} --members '{mem}'{extra} --bench diversity_v3_100 --j0 16 --n 8 --tag indep --batch {bs}")
    add(pid, [f"task:{sid}"], div_post_cmd(fam, "diversity_v3_100", mem, tag="indep"))
    p2_post_reqs.append(f"task:{pid}")

add("eval_indep", p2_post_reqs,
    f"{GP} -W ignore scripts/u1221_eval_indep.py --out_dir {ROOT}/results/rev_dec2026/indep")

# ---------------------------------------------------------------------------
# Priority 3: Complete APG (ICLR 2025) dev split & OSCAR (2025) 150x16 (~3.7 GPU-h total)
# APG test split (98x16=1568) already complete & A40/L40S scored; dev split = 52x16x2 = 1664 imgs (~0.73 GPU-h).
# OSCAR smoke3 = 2.90 s/img (vjp_steps=6, guided_steps=6, nfe=80.0); 150x16 = 2400 imgs (~1.93 GPU-h << 15 GPU-h cap).
# ---------------------------------------------------------------------------
apg_methods = "apg-geneval_nokl__w4.5;apg-geneval_kl__w4.5"
apg_shards = []
for s in range(2):
    tid = f"p3_apg_dev_s{s}"
    add(tid, [],
        f"{GP} -u -m mosaic.compose.sample_compose --methods '{apg_methods}' --split dev --n 16 --shard {s}/2")
    apg_shards.append(f"task:{tid}")
add("p3_apg_post", apg_shards, geneval_post_cmd("sd35m", "geneval200", apg_methods))

oscar_shards = []
for s in range(6):
    tid = f"p3_oscar_s{s}"
    add(tid, [],
        f"{GP} -u -m mosaic.compose.sample_compose --methods 'oscar-geneval_nokl' --split all --n 16 --shard {s}/6")
    oscar_shards.append(f"task:{tid}")
add("p3_oscar_post", oscar_shards, geneval_post_cmd("sd35m", "geneval200", "oscar-geneval_nokl"))

add("eval_baselines", ["task:p3_apg_post", "task:p3_oscar_post"],
    f"{GP} -W ignore scripts/u1221_eval_baselines.py --out_dir {ROOT}/results/rev_dec2026/baselines_new")

# ---------------------------------------------------------------------------
# Priority 4: OOD Prompt Transfer Check on diversity_v3_100 (~5.2 GPU-h total)
# Verified: results/highacc/variants/v2.jsonl covers 100/100 diversity_v3_100 prompts (>=16 variants each).
# ---------------------------------------------------------------------------
add("p4_gnokl", [],
    f"{GP} -u -m mosaic.sample --family sd35m --members 'geneval_nokl' --bench diversity_v3_100 --n 16 --batch 16")
add("p4_post_gnokl", ["task:p4_gnokl"], div_post_cmd("sd35m", "diversity_v3_100", "geneval_nokl"))

for name, mem in [("pv2_gnokl", "pv2-geneval_nokl"), ("pv2_gnokl_a075", "pv2-geneval_nokl|a=0.75")]:
    sids = []
    for s in range(2):
        tid = f"p4_{name}_s{s}"
        add(tid, [os.path.join(ROOT, "results", "highacc", "variants", "v2.jsonl")],
            f"{GP} -u -m mosaic.backbones.pv_sample --family sd35m --member '{mem}' --bench diversity_v3_100 --n 16 --batch 8 --shard {s}/2")
        sids.append(f"task:{tid}")
    add(f"p4_post_{name}", sids, div_post_cmd("sd35m", "diversity_v3_100", mem))

os.makedirs(R, exist_ok=True)
out_path = os.path.join(R, "tasks.txt")
with open(out_path, "w") as f:
    f.write("# ID\tREQ\tCMD\n")
    for tid, req, cmd in T:
        f.write(f"{tid}\t{req}\t{cmd}\n")

print(f"Wrote {len(T)} tasks to {out_path}")
for tid, req, _ in T:
    print(f"  {tid:20s} req={req}")
