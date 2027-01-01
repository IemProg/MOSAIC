"""WS-B (audit v3) backbone/member registry: extends mosaic.members.FAMILIES with the checkpoints of
configs/models_v3.yaml without editing members.py.

New members (all weights under $MOSAIC_DATA/models, untrusted data, loaded with the standard
diffusers/peft/safetensors loaders only, never trust_remote_code):
  sd35m : pickscore_shi            shi-labs/SD3.5M-ind-expert-PickScore (Flow-GRPO LoRA, MapReduce-LoRA paper)
  flux  : pickscore_shi, ocr_shi   shi-labs/FLUX.1-dev-ind-expert-{PickScore,OCR} (Flow-GRPO LoRAs, r64/a128)
  flux  : srpo_tc                  tencent/SRPO (full transformer, fp32 file -> bf16)
          mixgrpo                  tulvgengenr/MixGRPO (full transformer, fp32 -> bf16)
          dancegrpo                xzyhku/flux_hpsv2.1_dancegrpo checkpoint-ema-300-0 (full transformer, fp32 -> bf16)
Existing members used by the audit: sd35m pickscore_kl / pickscore_nokl / nft_multi / geneval_* / text_kl,
flux geneval_shi / prefgrpo / srpo (rockerBOO bf16 copy of tencent/SRPO), sdxl dpo.

Full FLUX checkpoints replace the base transformer (one 24 GB transformer resident), so base and full members are
sampled in separate processes (mosaic.sample --full <name>); images are still paired by seed.
"""
from __future__ import annotations

import json
import os

from .. import members as M
from ..paths import DATA

MODELS = os.environ.get("MOSAIC_MODELS") or os.path.join(DATA, "models")


def _d(repo):
    return os.path.join(MODELS, repo.replace("/", "--"))


NEW_LORAS = {
    "sd35m": {"pickscore_shi": _d("shi-labs/SD3.5M-ind-expert-PickScore")},
    "flux": {"pickscore_shi": _d("shi-labs/FLUX.1-dev-ind-expert-PickScore"),
             "ocr_shi": _d("shi-labs/FLUX.1-dev-ind-expert-OCR")},
}
# local full transformers: name -> (path to a .safetensors file or a diffusers model dir)
LOCAL_FULL = {
    "flux": {
        "srpo_tc": os.path.join(_d("tencent/SRPO"), "diffusion_pytorch_model.safetensors"),
        "mixgrpo": os.path.join(_d("tulvgengenr/MixGRPO"), "diffusion_pytorch_model.safetensors"),
        "dancegrpo": os.path.join(_d("xzyhku/flux_hpsv2.1_dancegrpo"), "checkpoint-ema-300-0"),
    },
}


def register():
    for fam, d in NEW_LORAS.items():
        M.FAMILIES[fam]["loras"].update(d)
    for fam, d in LOCAL_FULL.items():
        for name, path in d.items():
            M.FAMILIES[fam]["full"][name] = "local::" + path


def load_flux_transformer_local(path, dtype, base):
    """Base FLUX.1-dev transformer architecture + weights from a local file/dir. Handles diffusers-format
    safetensors (keys 'transformer_blocks.*'), BFL-format single files (keys 'double_blocks.*', via
    from_single_file) and diffusers model dirs. Tensors are copied one by one (low host RAM for fp32 files)."""
    import torch
    from diffusers import FluxTransformer2DModel
    if os.path.isdir(path):
        return FluxTransformer2DModel.from_pretrained(path, torch_dtype=dtype)
    from safetensors import safe_open
    with safe_open(path, "pt") as f:
        keys = list(f.keys())
    if any(k.startswith("double_blocks.") for k in keys):
        return FluxTransformer2DModel.from_single_file(path, torch_dtype=dtype, config=base, subfolder="transformer")
    tr = FluxTransformer2DModel.from_pretrained(local_snapshot(base), subfolder="transformer", torch_dtype=dtype)
    sd = tr.state_dict()
    missing = set(sd) - set(keys)
    unexpected = set(keys) - set(sd)
    if missing or unexpected:
        raise RuntimeError(f"{path}: {len(missing)} missing, {len(unexpected)} unexpected keys "
                           f"(e.g. {sorted(missing)[:3]} / {sorted(unexpected)[:3]})")
    with safe_open(path, "pt") as f, torch.no_grad():
        for k in keys:
            t = f.get_tensor(k)
            if sd[k].shape != t.shape:
                raise RuntimeError(f"{path}: shape mismatch for {k}: {tuple(t.shape)} vs {tuple(sd[k].shape)}")
            sd[k].copy_(t.to(dtype))
    return tr


def local_snapshot(repo):
    """Local snapshot dir of a cached HF repo. diffusers 0.42 FluxTransformer2DModel.from_pretrained(<repo id>,
    subfolder=...) calls model_info() for sharded checkpoints, which fails under HF_HUB_OFFLINE=1 (smoke test
    2026-10-26); passing the local snapshot path avoids the network call."""
    if os.path.isdir(repo):
        return repo
    from huggingface_hub import snapshot_download
    return snapshot_download(repo, local_files_only=True)


class FamilyV3(M.Family):
    """Family with full FLUX transformers: local files ('local::<path>') or cached HF repos (resolved offline), and,
    for SDXL, weight-interpolated full UNets: full='dpo+wi0.25,0.5,0.75' loads the DPO UNet plus members
    'dpo_wi<a>' with weights (1 - a) * theta_base + a * theta_dpo (interpolated in fp32, stored fp16)."""

    def __init__(self, family, loras=(), full=None, **kw):
        wi = []
        if full and "+wi" in full:
            full, spec = full.split("+wi", 1)
            wi = [float(x) for x in spec.split(",") if x]
        super().__init__(family, loras=loras, full=full, **kw)
        self.wi_names = []
        if wi:
            if self.kind != "sdxl":
                raise ValueError("weight interpolation members are implemented for SDXL full UNets only")
            self._build_wi(full, wi)

    def _build_wi(self, full, alphas):
        """One extra UNet whose weights are re-interpolated when the member changes (memory: base + tuned + 1 UNet,
        instead of one UNet per alpha; the SDXL smoke with 5 resident UNets ran out of memory on a 44 GB L40S)."""
        import copy
        base, tuned = self.pipe.unet, self.ctrl.fulls[full]
        pb, pt = dict(base.named_parameters()), dict(tuned.named_parameters())
        bb, bt = dict(base.named_buffers()), dict(tuned.named_buffers())
        if set(pb) != set(pt) or any(pb[k].shape != pt[k].shape for k in pb) or set(bb) != set(bt):
            raise RuntimeError("base and tuned UNets differ in architecture")
        self._wi_src = (pb, pt, bb, bt)
        self._wi_module = copy.deepcopy(base).eval()
        self._wi_alpha = {}
        self._wi_cur = None
        for a in alphas:
            name = f"{full}_wi{a:g}"
            self.ctrl.fulls[name] = self._wi_module
            self._wi_alpha[name] = float(a)
            self.wi_names.append(name)

    def _set_wi(self, name):
        import torch
        a = self._wi_alpha[name]
        if self._wi_cur == a:
            return
        pb, pt, bb, bt = self._wi_src
        with torch.no_grad():
            for k, p in self._wi_module.named_parameters():
                p.copy_(((1 - a) * pb[k].float() + a * pt[k].float()).to(p.dtype))
            for k, b in self._wi_module.named_buffers():
                if b.is_floating_point():
                    b.copy_(((1 - a) * bb[k].float() + a * bt[k].float()).to(b.dtype))
        self._wi_cur = a

    def generate(self, prompt, seeds, spec, res=None, steps=None):
        sp = M.MemberSpec.parse(spec) if isinstance(spec, str) else spec
        if sp.sharp is not None and sp.sharp in getattr(self, "wi_names", []):
            self._set_wi(sp.sharp)
        return super().generate(prompt, seeds, sp, res=res, steps=steps)

    def check_spec(self, spec):
        if spec.sharp is not None and spec.sharp in getattr(self, "wi_names", []):
            if spec.kind == "lora" and spec.a != 1.0:
                raise ValueError(f"{spec.raw}: interpolated UNet members take no LoRA scale")
            return
        return super().check_spec(spec)

    def _load_pipeline(self, full):
        ref = self.cfg["full"].get(full, "") if full else ""
        if self.kind == "flux" and ref:
            from diffusers import FluxPipeline, FluxTransformer2DModel
            if ref.startswith("local::"):
                tr = load_flux_transformer_local(ref[len("local::"):], self.dtype, self.cfg["base"])
            else:
                repo, sub = M._split_repo(ref)
                if sub.endswith(".safetensors"):
                    tr = load_flux_transformer_local(os.path.join(local_snapshot(repo), sub), self.dtype, self.cfg["base"])
                else:
                    tr = FluxTransformer2DModel.from_pretrained(local_snapshot(repo), subfolder=sub, torch_dtype=self.dtype)
            self.replaced_base = True
            return FluxPipeline.from_pretrained(local_snapshot(self.cfg["base"]), torch_dtype=self.dtype, transformer=tr)
        return super()._load_pipeline(full)


register()


def describe():
    return json.dumps({f: dict(loras=sorted(M.FAMILIES[f]["loras"]), full=sorted(M.FAMILIES[f]["full"]))
                       for f in M.FAMILIES}, indent=1)
