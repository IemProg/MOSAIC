"""Writes results/gpu_plan_1116/tasks.txt (task list for mosaic/backbones/jobs/u1116_lane.sh). 2026-11-16 reviewer experiments.
D1 uniform menu: rewrite members at reduced strength (+ colour-free rewrites where the GenEval v3 generator applies) for every model.
D2 transfer: SD3.5-M no-KL members on geneval_xfer150 (disjoint from GenEval150).
Re-running this script rewrites the file; only do it while no lane is between reading lines (lanes re-read it before each claim; IDs
are stable, so done tasks stay done). python3 scripts/u1116_make_tasks.py
"""
import os

ROOT = os.environ.get("MOSAIC_ROOT", os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
R = os.path.join(ROOT, "results", "gpu_plan_1116")
GP = os.environ.get("MOSAIC_PYTHON", "python")
POST = "bash mosaic/backbones/jobs/post_v3.sh"
T = []   # (id, reqs, cmd)


def add(i, req, cmd):
    T.append((i, ",".join(req) if req else "-", cmd))


def pv(i, fam, member, bench, nsh, smoke, extra="", batch=8):
    ids = []
    for s in range(nsh):
        add(f"{i}_s{s}", [f"{R}/SMOKE_OK_{smoke}"],
            f"{GP} -u -m mosaic.backbones.pv_sample --family {fam} --member '{member}' --bench {bench} {extra} --n 16 --batch {batch} --shard {s}/{nsh}")
        ids.append(f"task:{i}_s{s}")
    return ids


# ---------------- smokes
for s in ("sd35", "xfer", "flux", "sdxl"):
    add(f"smk_{s}", [], f"bash mosaic/backbones/jobs/u1116_smoke_{s}.sh")

posts, samples = [], []


def member(i, fam, m, bench, nsh, smoke, kind, extra="", tifa=False, batch=8):
    global T
    keep = T
    T = []
    ids = pv(i, fam, m, bench, nsh, smoke, extra, batch)
    samples.extend(T)
    T = []
    add(f"{i}_post", ids, f"{POST} u1116_{i} {fam} {bench} '{m}' {kind}")
    if tifa:
        add(f"{i}_tifa", ids, f"{GP} -m mosaic.metrics.verifier_score --family {fam} --bench {bench} --members '{m}' --verifiers softtifa_qwen3vl --bs 24")
    posts.extend(T)
    T = keep


G150 = "--ids_from geneval150_e2"
# D1 -- SD3.5-M GenEval KL (pv1 = v1 rewrites; pv3 = colour-free v3 rewrites), GenEval detector + Soft-TIFA judge as pv1-geneval_kl
member("kl_pv1a075", "sd35m", "pv1-geneval_kl|a=0.75", "geneval200", 2, "sd35", "geneval", G150, tifa=True)
member("kl_pv1a05", "sd35m", "pv1-geneval_kl|a=0.5", "geneval200", 2, "sd35", "geneval", G150, tifa=True)
member("kl_pv3", "sd35m", "pv3-geneval_kl", "geneval200", 2, "sd35", "geneval", G150, tifa=True)
# D1 -- FLUX.1-dev GenEval (shi-labs expert LoRA), detector as pv1-geneval_shi
member("fg_pv1a075", "flux", "pv1-geneval_shi|a=0.75", "geneval150_e2", 3, "flux", "geneval")
member("fg_pv1a05", "flux", "pv1-geneval_shi|a=0.5", "geneval150_e2", 3, "flux", "geneval")
member("fg_pv3", "flux", "pv3-geneval_shi", "geneval150_e2", 3, "flux", "geneval")
# D1 -- FLUX.1-dev PickScore, Soft-TIFA + VLM attributes (div) as pv2-pickscore_shi
member("fp_pv2a075", "flux", "pv2-pickscore_shi|a=0.75", "diversity_v3_100", 2, "flux", "div")
member("fp_pv2a05", "flux", "pv2-pickscore_shi|a=0.5", "diversity_v3_100", 2, "flux", "div")
# D1 -- SD3.5-M PickScore KL
member("sp_pv2a075", "sd35m", "pv2-pickscore_kl|a=0.75", "diversity_v3_100", 1, "sd35", "div")
member("sp_pv2a05", "sd35m", "pv2-pickscore_kl|a=0.5", "diversity_v3_100", 1, "sd35", "div")
# D1 -- SDXL Diffusion-DPO: strength = weight interpolation of the full UNets (as the menu's dpo_wi members)
member("sx_pv2wi075", "sdxl", "pv2-dpo_wi0.75|cfg=5.0", "diversity_v3_100", 2, "sdxl", "div", batch=4)
member("sx_pv2wi05", "sdxl", "pv2-dpo_wi0.5|cfg=5.0", "diversity_v3_100", 2, "sdxl", "div", batch=4)

# D2 -- transfer set, SD3.5-M no-KL
XB = "geneval_xfer150"
XM = ["geneval_nokl", "base", "geneval_nokl|a=0.25", "geneval_nokl|a=0.5", "geneval_nokl|a=0.75", "geneval_nokl|cads=0.1",
      "geneval_nokl|eta=0.8", "tsw:geneval_nokl|tau=0.2,rev=1", "geneval_nokl|ig=0.2-0.8"]
xs, xp = [], []
NX = 10
for s in range(NX):
    xs.append((f"x_menu_s{s}", f"{R}/SMOKE_OK_xfer",
               f"{GP} -u -m mosaic.sample --family sd35m --members '{';'.join(XM)}' --bench {XB} --n 16 --batch 16 --reuse_bench geneval200 --shard {s}/{NX}"))
XPV = ["pv1x-geneval_nokl", "pv1x-geneval_nokl|a=0.75", "pv1x-geneval_nokl|a=0.5"]
pvids = {}
for k, m in enumerate(XPV):
    pvids[m] = []
    for s in range(2):
        xs.append((f"x_pv{k}_s{s}", f"{R}/SMOKE_OK_xfer",
                   f"{GP} -u -m mosaic.backbones.pv_sample --member '{m}' --bench {XB} --n 16 --batch 8 --shard {s}/2"))
        pvids[m].append(f"task:x_pv{k}_s{s}")
menu_ids = ",".join(f"task:x_menu_s{s}" for s in range(NX))
xp.append(("x_post_a", menu_ids, f"{POST} u1116_x_post_a sd35m {XB} '{';'.join(XM[:5])}' geneval"))
xp.append(("x_post_b", menu_ids, f"{POST} u1116_x_post_b sd35m {XB} '{';'.join(XM[5:])}' geneval"))
xp.append(("x_post_pv", ",".join(sum(pvids.values(), [])), f"{POST} u1116_x_post_pv sd35m {XB} '{';'.join(XPV)}' geneval"))

with open(os.path.join(R, "tasks.txt"), "w") as f:
    for i, r, c in T + posts + samples + xp + xs:
        assert "\t" not in c
        f.write(f"{i}\t{r}\t{c}\n")
print(len(T + posts + samples + xp + xs), "tasks")
