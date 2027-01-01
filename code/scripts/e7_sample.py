"""Sample an E7 complement checkpoint on the GenEval150 prompts (geneval200 shards 0..5 of 8), n = 16 paired seeds,
deployment sampler (512 px, 40 steps, CFG 4.5), so it joins the E2 / WS-C pools as one more MOSAIC menu member.

python code/scripts/e7_sample.py --anchor base|corridor --seed S --epoch E [--n 16]
member name e7<anchor>s<seed>ep<E> -> adapter results of flowgrpo_runs/e7_<anchor>_s<seed>/checkpoints/checkpoint-epochEEEE/lora.
corridor: theta + 0.5 * Delta_noKL is merged into the transformer before the complement adapter is loaded
(same construction as training, bf16 here).
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from mosaic import members, sample  # noqa: E402
from mosaic.paths import DATA  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--anchor", required=True, choices=["base", "corridor"])
ap.add_argument("--seed", type=int, required=True)
ap.add_argument("--epoch", type=int, required=True)
ap.add_argument("--n", type=int, default=16)
ap.add_argument("--root", default=os.path.join(DATA, "flowgrpo_runs"))
ap.add_argument("--shards", default="0,1,2,3,4,5")
ap.add_argument("--ckpt_dir", default=None, help="override the run dir (e.g. a smoke run)")
ap.add_argument("--n_prompts", type=int, default=0)
ap.add_argument("--tag", default="")
a = ap.parse_args()
name = f"e7{a.anchor}s{a.seed}ep{a.epoch}"
d = os.path.join(a.ckpt_dir or os.path.join(a.root, f"e7_{a.anchor}_s{a.seed}"), "checkpoints", f"checkpoint-epoch{a.epoch:04d}", "lora")
assert os.path.exists(os.path.join(d, "adapter_model.safetensors")), d
members.FAMILIES["sd35m"]["loras"][name] = d
if a.anchor == "corridor":
    import glob
    delta = sorted(glob.glob(os.path.expanduser("~/.cache/huggingface/hub/models--jieliu--SD3.5M-FlowGRPO-GenEval-without-KL/snapshots/*")))[0]
    orig = members.Family._load_pipeline

    def _load(self, full):
        pipe = orig(self, full)
        from peft import PeftModel
        from peft.tuners.lora import LoraLayer
        pm = PeftModel.from_pretrained(pipe.transformer, delta)
        for m in pm.modules():
            if isinstance(m, LoraLayer) and "default" in m.scaling:
                m.scaling["default"] = m.scaling["default"] * 0.5
        pipe.transformer = pm.merge_and_unload()
        print(f"[e7] merged theta + 0.5 * Delta ({delta})", flush=True)
        return pipe

    members.Family._load_pipeline = _load
for s in a.shards.split(","):
    sample.main(["--family", "sd35m", "--members", name, "--bench", "geneval200", "--n", str(a.n), "--batch", "8",
                 "--shard", f"{s}/8"] + (["--n_prompts", str(a.n_prompts)] if a.n_prompts else []) + (["--tag", a.tag] if a.tag else []))
print("E7_SAMPLE_DONE", name)
