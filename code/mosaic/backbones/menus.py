"""E2b portfolio menus per pair (WS-B; single source of truth for smoke, sampling, MANIFEST).
python -m mosaic.backbones.menus <pair> corridor|knobs|base|L|family|bench|full|loras   -> prints the value (members ';'-joined)
Knobs follow the GenEval E2 study (interval guidance 0.2-0.8, CADS 0.1, particle guidance 0.05, SDE eta 0.8, CFG low/high
around the family default); knobs the sampler does not support are omitted and listed in `omitted`.
"""
import sys


def corridor_lora(L):
    return [f"{L}|a=0.25", f"{L}|a=0.5", f"{L}|a=0.75", f"tsw:{L}|tau=0.2", f"tsw:{L}|tau=0.4", f"tsw:{L}|tau=0.2,rev=1"]


FLUX_KNOBS = lambda L: [f"{L}|cads=0.1", f"{L}|cads=0.03", f"{L}|cads=0.05", f"{L}|pg=0.05", f"{L}|eta=0.8", f"{L}|cfg=2.5", f"{L}|cfg=5.5"]
FLUX_OMIT = {"ig=0.2-0.8": "FLUX.1-dev is guidance-distilled (no true CFG pass), so interval guidance is undefined"}
SDXL_C = "cfg=5.0"
MENUS = {
    "sd35-pick-kl": dict(family="sd35m", bench="diversity_v3_100", base="base", L="pickscore_kl", full="", loras="pickscore_kl",
                         corridor=corridor_lora("pickscore_kl"),
                         knobs=[f"pickscore_kl|{k}" for k in ("ig=0.2-0.8", "cads=0.1", "pg=0.05", "eta=0.8", "cfg=3", "cfg=7")], omitted={}),
    "flux-geneval": dict(family="flux", bench="geneval150_e2", base="base", L="geneval_shi", full="", loras="geneval_shi",
                         corridor=corridor_lora("geneval_shi"), knobs=FLUX_KNOBS("geneval_shi"), omitted=FLUX_OMIT),
    "flux-pick": dict(family="flux", bench="diversity_v3_100", base="base", L="pickscore_shi", full="", loras="pickscore_shi",
                      corridor=corridor_lora("pickscore_shi"), knobs=FLUX_KNOBS("pickscore_shi"), omitted=FLUX_OMIT),
    "sdxl-dpo": dict(family="sdxl", bench="diversity_v3_100", base=f"base|{SDXL_C}", L=f"dpo|{SDXL_C}", full="dpo+wi0.25,0.5,0.75", loras="",
                     corridor=[f"dpo_wi0.25|{SDXL_C}", f"dpo_wi0.5|{SDXL_C}", f"dpo_wi0.75|{SDXL_C}", f"tsw:dpo|tau=0.2,{SDXL_C}",
                               f"tsw:dpo|tau=0.4,{SDXL_C}", f"tsw:dpo|tau=0.2,rev=1,{SDXL_C}"],
                     knobs=[f"dpo|{SDXL_C},ig=0.2-0.8", f"dpo|{SDXL_C},cads=0.1", "dpo|cfg=3.5", "dpo|cfg=7.5"],
                     omitted={"pg=0.05": "particle guidance is implemented for flow-matching samplers only",
                              "eta=0.8": "the Flow-GRPO SDE sampler applies to flow-matching models only"},
                     alpha_note="'alpha' = weight interpolation (1-a) theta_base + a theta_DPO of the full UNets (registry.FamilyV3)"),
}

if __name__ == "__main__":
    m = MENUS[sys.argv[1]]
    v = m[sys.argv[2]]
    print(";".join(v) if isinstance(v, list) else v)
