"""Sample E6 trained-corridor checkpoints with mosaic.sample (same sampler, 512 px / 40 steps / CFG 4.5, paired seeds
image_seed(id, j) as the pilot and E2 pools).

python code/scripts/e6_sample.py --ckpt_root <save_dir>/checkpoints --epochs 150 --alphas 0.5,1.0 -- \
       --bench results/e6/geneval150_e6eval100.jsonl --n 8 --batch 8
Registers sharpener "e6ep<E>" -> <ckpt_root>/checkpoint-epoch<EEEE>/lora (EMA LoRA, PEFT format) in the sd35m family,
then runs mosaic.sample with members "e6ep<E>|a=<alpha>" (alpha=1 -> "e6ep<E>"). Extra members (e.g. post-hoc
"geneval_kl|a=0.5") can be appended with --extra "spec;spec".
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from mosaic import members  # noqa: E402
from mosaic import sample  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--ckpt_root", required=True)
ap.add_argument("--epochs", required=True, help="comma-separated checkpoint epochs")
ap.add_argument("--alphas", default="0.25,0.5,0.75,1.0")
ap.add_argument("--prefix", default="e6ep", help="sharpener name prefix (e6ep = primary run, e6acc = accuracy variant)")
ap.add_argument("--extra", default="", help="';'-separated extra member specs (registry sharpeners)")
a, rest = ap.parse_known_args()
rest = [x for x in rest if x != "--"]
specs = []
for e in a.epochs.split(","):
    name = f"{a.prefix}{int(e)}"
    d = os.path.join(a.ckpt_root, f"checkpoint-epoch{int(e):04d}", "lora")
    assert os.path.exists(os.path.join(d, "adapter_model.safetensors")), d
    members.FAMILIES["sd35m"]["loras"][name] = d
    for al in a.alphas.split(","):
        specs.append(name if float(al) == 1.0 else f"{name}|a={float(al)}")
specs += [s for s in a.extra.split(";") if s.strip()]
sample.main(["--family", "sd35m", "--members", ";".join(specs)] + rest)
