"""Check that pv_sample.generate_flux_list with the original prompt repeated reproduces Family.generate (same seeds) on FLUX."""
import json, sys
import numpy as np
from . import registry
from .pv_sample import generate_flux_list
from ..members import MemberSpec
from ..seeding import image_seed

fam = registry.FamilyV3("flux", loras=["geneval_shi"])
spec = MemberSpec.parse("geneval_shi")
pid, prompt = "geneval_0005", "a photo of a suitcase"
seeds = [image_seed(pid, j) for j in range(2)]
a = fam.generate(prompt, seeds, spec)
b = generate_flux_list(fam, [prompt, prompt], seeds, spec, 512, 28)
d = [float(np.abs(np.asarray(x, np.int16) - np.asarray(y, np.int16)).mean()) for x, y in zip(a, b)]
print(json.dumps(dict(check="generate_flux_list == Family.generate", mean_abs=d, ok=bool(max(d) < 1.0))))
