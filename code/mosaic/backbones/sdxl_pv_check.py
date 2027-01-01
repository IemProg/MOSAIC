"""Check pv_sample.generate_sdxl_list (original prompt repeated) against Family.generate, same seeds (SDXL DPO UNet, CFG 5)."""
import json
import numpy as np
from . import registry
from .pv_sample import generate_sdxl_list
from ..members import MemberSpec
from ..seeding import image_seed

fam = registry.FamilyV3("sdxl", full="dpo")
spec = MemberSpec.parse("dpo|cfg=5.0")
pid, prompt = "div3_parti_0228", "a rabbit"
seeds = [image_seed(pid, j) for j in range(2)]
a = fam.generate(prompt, seeds, spec)
b = generate_sdxl_list(fam, [prompt, prompt], seeds, spec, 1024, 50)
ref = fam.generate(prompt, seeds, MemberSpec.parse("base|cfg=5.0"))
d = [float(np.abs(np.asarray(x, np.int16) - np.asarray(y, np.int16)).mean()) for x, y in zip(a, b)]
r = [float(np.abs(np.asarray(x, np.int16) - np.asarray(y, np.int16)).mean()) for x, y in zip(a, ref)]
print(json.dumps(dict(check="generate_sdxl_list == Family.generate (dpo|cfg=5.0)", mean_abs=d, ref_dpo_vs_base=r, ok=bool(max(d) < 0.05 * min(r)))))
