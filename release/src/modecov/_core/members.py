"""Members: one pipeline per family; every member is a way of producing the velocity at each step.

A *member* is a string spec, parsed by `MemberSpec.parse`:

    base                              the frozen base model (adapters off)
    <sharp>                           the reward-tuned model (LoRA at scale 1, or a full checkpoint)
    <sharp>|a=0.5                     weights corridor: LoRA scale alpha (DMC / rewarded-soups path;
                                      a > 1 extrapolates the LoRA, e.g. a=1.25)
    vmix:<sharp>|a=0.5                scores corridor: v = v_base + a (v_sharp - v_base) at every step;
                                      a > 1 = reward-guidance extrapolation (RLG, arXiv 2508.21016)
    tsw:<sharp>|s=8  or |tau=0.2      time corridor: base for the first s steps (or fraction tau of the
                                      steps), sharpener after (ImageReFL "combined generation")
    tsw:<sharp>|tau=0.2,rev=1         reversed switch: sharpener first, base after (P-GRAFT)
  options (any member, after '|', comma separated):
    cfg=3.0       guidance scale (true CFG for SD3/SDXL, guidance embedding for FLUX.1-dev)
    eta=0.7       Flow-GRPO SDE sampler with this noise level (flow families only; 0 = ODE)
    temp=0.9      initial-noise temperature (latents multiplied by temp)
    cads=0.1      CADS condition annealing, absolute noise scale s (Sadat et al. 2024); also cads_t1, cads_t2,
                  cads_psi. On SD3.5-M s=0.25 (paper default) destroys images; s<=0.1 is clean (smoke test)
                  (default psi=0: the psi=1 mean/std rescaling turns SD3's outlier-heavy T5 embeddings into noise)
    ig=0.2-0.8    interval guidance (Kynkaanniemi et al. 2024): CFG only for progress u in [lo, hi]
    pg=0.5        latent-space particle guidance weight (Corso et al. 2024, RBF kernel on predicted x0;
                  couples the images of one batch, so pairing with other members is broken by design)

Progress u = 1 - step/num_steps (u = 1 at pure noise, u -> 0 at the end) indexes every schedule,
for every family, so schedules mean the same thing across samplers.

The sample-split portfolio (our method) needs no member: it is assembled from the base and sharpener
image pools by the analysis code (passk.py / coverage.py). Paired seeds make every comparison paired.

Switching between base and LoRA is free: the LoRA stays loaded as a PEFT adapter and is toggled per
forward call (no merge_and_unload).
"""
from __future__ import annotations

import json
import math
import os
import re
import time
from dataclasses import dataclass, field

from .seeding import CADS_OFFSET, SDE_OFFSET, NoiseStreams, initial_noise

# --------------------------------------------------------------------------------------------------
# registry
# --------------------------------------------------------------------------------------------------
FAMILIES = {
    "sd35m": dict(
        base="stabilityai/stable-diffusion-3.5-medium", kind="sd3", flow=True,
        defaults=dict(res=512, steps=40, cfg=4.5),          # Flow-GRPO eval setting
        loras={
            "geneval_kl": "jieliu/SD3.5M-FlowGRPO-GenEval",
            "geneval_nokl": "jieliu/SD3.5M-FlowGRPO-GenEval-without-KL",
            "text_kl": "jieliu/SD3.5M-FlowGRPO-Text",
            "text_nokl": "jieliu/SD3.5M-FlowGRPO-Text-without-KL",
            "pickscore_kl": "jieliu/SD3.5M-FlowGRPO-PickScore",
            "pickscore_nokl": "jieliu/SD3.5M-FlowGRPO-PickScore-without-KL",
            "geneval_shi": "shi-labs/SD3.5M-ind-expert-GenEval",
            "geneval2_dppo": "Tencent-Hunyuan-Multimodal-RL/SD3.5-GenEval2-Single-Reward",
            "nft_multi": "worstcoder/SD3.5M-DiffusionNFT-MultiReward",
        },
        full={},
    ),
    "flux": dict(
        base="black-forest-labs/FLUX.1-dev", kind="flux", flow=True,
        defaults=dict(res=512, steps=28, cfg=3.5),
        loras={
            "geneval_shi": "shi-labs/FLUX.1-dev-ind-expert-GenEval",
            "srpo_lora": "rockerBOO/flux.1-dev-SRPO-LoRA::flux_SRPO_r16.safetensors",
        },
        # full transformers: 24 GB bf16 each, so only one is resident -> sample split / endpoints only
        full={
            "prefgrpo": "CodeGoat24/FLUX.1-dev-PrefGRPO::transformer",
            "srpo": "rockerBOO/flux.1-dev-SRPO::flux.1-dev-SRPO-bf16.safetensors",
        },
    ),
    "sdxl": dict(
        base="stabilityai/stable-diffusion-xl-base-1.0", kind="sdxl", flow=False,
        defaults=dict(res=1024, steps=50, cfg=7.5),
        loras={},
        full={"dpo": "mhdang/dpo-sdxl-text2image-v1::unet"},  # 2.6B UNet: both resident, all corridors ok
    ),
}


# --------------------------------------------------------------------------------------------------
# member spec
# --------------------------------------------------------------------------------------------------
@dataclass
class MemberSpec:
    kind: str = "base"            # base | lora | vmix | tsw
    sharp: str | None = None
    a: float = 1.0                # LoRA scale (lora) or mixing weight (vmix)
    s: int = 0                    # switch step (tsw)
    tau: float | None = None      # switch point as a fraction of the steps (overrides s)
    rev: bool = False
    cfg: float | None = None
    eta: float = 0.0
    temp: float = 1.0
    cads: float = 0.0
    cads_t1: float = 0.6
    cads_t2: float = 0.9
    cads_psi: float = 0.0          # 0 = no rescaling (psi=1 rescaling explodes with T5 outlier dims)
    ig: tuple | None = None
    pg: float = 0.0
    raw: str = "base"

    @classmethod
    def parse(cls, spec: str) -> "MemberSpec":
        spec = spec.strip()
        head, _, opts = spec.partition("|")
        m = cls(raw=spec)
        if ":" in head:
            m.kind, m.sharp = head.split(":", 1)
        elif head == "base":
            m.kind = "base"
        else:
            m.kind, m.sharp = "lora", head
        if m.kind not in ("base", "lora", "vmix", "tsw"):
            raise ValueError(f"unknown member kind {m.kind!r} in {spec!r}")
        for kv in filter(None, opts.split(",")):
            k, v = kv.split("=")
            if k == "ig":
                lo, hi = v.split("-")
                m.ig = (float(lo), float(hi))
            elif k in ("s",):
                m.s = int(v)
            elif k == "rev":
                m.rev = bool(int(v))
            elif k in ("a", "cfg", "eta", "temp", "cads", "cads_t1", "cads_t2", "cads_psi", "pg", "tau"):
                setattr(m, k, float(v))
            else:
                raise ValueError(f"unknown option {k!r} in {spec!r}")
        if m.kind in ("vmix", "tsw", "lora") and not m.sharp:
            raise ValueError(f"{spec!r} needs a sharpener name")
        return m

    @property
    def tag(self) -> str:
        """Filesystem-safe name of the member (directory name)."""
        t = self.raw.replace(":", "-").replace("|", "__").replace("=", "").replace(",", "_")
        return re.sub(r"[^A-Za-z0-9_.\-]", "_", t)

    def plan(self, step: int, num_steps: int):
        """List of (weight, sharp_name_or_None, lora_scale) whose weighted sum is the velocity."""
        if self.kind == "base":
            return [(1.0, None, 1.0)]
        if self.kind == "lora":
            return [(1.0, self.sharp, self.a)]
        if self.kind == "vmix":
            # v = v_B + a (v_L - v_B); a > 1 extrapolates (RLG, arXiv 2508.21016)
            if self.a == 1.0:
                return [(1.0, self.sharp, 1.0)]
            if self.a == 0.0:
                return [(1.0, None, 1.0)]
            return [(self.a, self.sharp, 1.0), (1.0 - self.a, None, 1.0)]
        if self.kind == "tsw":
            s = int(round(self.tau * num_steps)) if self.tau is not None else self.s
            early = step < s
            use_sharp = (not early) if not self.rev else early
            return [(1.0, self.sharp if use_sharp else None, 1.0)]
        raise ValueError(self.kind)


def progress(step: int, num_steps: int) -> float:
    return 1.0 - step / num_steps


def cads_gamma(u: float, t1: float, t2: float) -> float:
    """CADS schedule with t = u (1 = noise): gamma = 1 for u <= t1, 0 for u >= t2, linear between."""
    if u <= t1:
        return 1.0
    if u >= t2:
        return 0.0
    return (t2 - u) / (t2 - t1)


# --------------------------------------------------------------------------------------------------
# LoRA switching
# --------------------------------------------------------------------------------------------------
class LoraSwitch:
    """Toggles PEFT LoRA adapters on a module in place (base / adapter `name` at scale alpha)."""

    def __init__(self, module):
        from peft.tuners.tuners_utils import BaseTunerLayer
        self.layers = [m for m in module.modules() if isinstance(m, BaseTunerLayer)]
        self.base_scaling = [dict(getattr(m, "scaling", {})) for m in self.layers]
        self.state = None

    @property
    def adapters(self):
        names = set()
        for sc in self.base_scaling:
            names |= set(sc)
        return sorted(names)

    def use(self, name: str | None, alpha: float = 1.0):
        st = (name, float(alpha))
        if st == self.state:
            return
        for m, sc in zip(self.layers, self.base_scaling):
            if name is None:
                m.enable_adapters(False)
            else:
                m.enable_adapters(True)
                m.set_adapter(name)
                if name in sc:
                    m.scaling[name] = sc[name] * alpha
        self.state = st


def _split_repo(ref: str):
    repo, _, sub = ref.partition("::")
    return repo, sub


def load_peft_lora(module, repo_or_dir: str, adapter_name: str):
    """Load a PEFT-format LoRA (adapter_config.json + adapter_model.safetensors; Flow-GRPO style) as a
    named adapter of a diffusers model. Returns the number of LoRA tensors loaded."""
    from huggingface_hub import snapshot_download
    from peft import LoraConfig, set_peft_model_state_dict
    from safetensors.torch import load_file
    d = repo_or_dir if os.path.isdir(repo_or_dir) else snapshot_download(
        repo_or_dir, allow_patterns=["adapter_config.json", "adapter_model.safetensors"])
    cfg = json.load(open(os.path.join(d, "adapter_config.json")))
    tm = cfg["target_modules"]
    lcfg = LoraConfig(r=cfg["r"], lora_alpha=cfg["lora_alpha"], target_modules=tm, lora_dropout=0.0,
                      use_rslora=cfg.get("use_rslora", False), use_dora=cfg.get("use_dora", False),
                      init_lora_weights=True)
    module.add_adapter(lcfg, adapter_name=adapter_name)
    sd = load_file(os.path.join(d, "adapter_model.safetensors"))
    sd = {re.sub(r"^(base_model\.model\.)+", "", k): v for k, v in sd.items()}
    sd = {k.replace(".default.", "."): v for k, v in sd.items()}
    res = set_peft_model_state_dict(module, sd, adapter_name=adapter_name)
    unexpected = [k for k in getattr(res, "unexpected_keys", []) if "lora" in k]
    if unexpected:
        raise RuntimeError(f"LoRA {repo_or_dir}: {len(unexpected)} unexpected keys, e.g. {unexpected[:3]}")
    missing = [k for k in getattr(res, "missing_keys", []) if f"lora_A.{adapter_name}" in k or f"lora_B.{adapter_name}" in k]
    if missing:
        raise RuntimeError(f"LoRA {repo_or_dir}: {len(missing)} missing LoRA keys, e.g. {missing[:3]}")
    return len(sd)


# --------------------------------------------------------------------------------------------------
# controller: patches the denoiser forward and (optionally) the scheduler step
# --------------------------------------------------------------------------------------------------
class Controller:
    """Wraps denoiser.forward so that each call returns the member's velocity for this step.

    denoiser   : the module the pipeline calls (transformer / unet), possibly carrying LoRA adapters
    fulls      : dict name -> separate module with the same call signature (full-weight sharpeners)
    cfg_batched: True if the pipeline batches [uncond, cond] in one call (SD3, SDXL), False (FLUX)
    """

    def __init__(self, denoiser, scheduler, fulls=None, cfg_batched=True, flow=True):
        self.denoiser = denoiser
        self.orig_forward = denoiser.forward
        self.scheduler = scheduler
        self.fulls = fulls or {}
        self.cfg_batched = cfg_batched
        self.flow = flow
        self.switch = LoraSwitch(denoiser)
        self.spec = MemberSpec()
        self.num_steps = 1
        self.cads_noise = None
        self.sde_noise = None
        self.calls = 0
        self.trace = []           # (step, plan) per call, for tests / logging
        denoiser.forward = self.forward
        self._orig_step = scheduler.step

    # ---- per-generation state ----
    def begin(self, spec: MemberSpec, num_steps: int, seeds):
        self.spec = spec
        self.num_steps = num_steps
        self.calls = 0
        self.trace = []
        self.cads_noise = NoiseStreams(seeds, CADS_OFFSET) if spec.cads > 0 else None
        if spec.eta > 0:
            if not self.flow:
                raise ValueError("eta (SDE sampling) is implemented for flow-matching families only")
            self.sde_noise = NoiseStreams(seeds, SDE_OFFSET)
            self.scheduler.step = self._sde_step
        else:
            self.sde_noise = None
            self.scheduler.step = self._orig_step
        self.switch.state = None

    def end(self):
        self.scheduler.step = self._orig_step
        self.switch.use(None)

    def current_step(self):
        si = getattr(self.scheduler, "step_index", None)
        return int(si) if si is not None else 0

    # ---- the patched forward ----
    def _call(self, sharp, alpha, args, kw):
        if sharp is None:
            self.switch.use(None)
            return self.orig_forward(*args, **kw)
        if sharp in self.fulls:
            self.switch.use(None)
            return self.fulls[sharp](*args, **kw)
        self.switch.use(sharp, alpha)
        return self.orig_forward(*args, **kw)

    def forward(self, *args, **kw):
        import torch
        step = self.current_step()
        u = progress(step, self.num_steps)
        spec = self.spec
        plan = spec.plan(step, self.num_steps)
        self.trace.append((step, plan))
        self.calls += 1
        if spec.cads > 0:
            kw = self._cads(kw, u)
        want_dict = kw.get("return_dict", True)
        kw["return_dict"] = False
        out = None
        for w, sharp, alpha in plan:
            o = self._call(sharp, alpha, args, kw)[0]
            out = o * w if out is None else out + o * w
        if spec.ig is not None and self.cfg_batched:
            lo, hi = spec.ig
            if not (lo <= u <= hi):
                h = out.shape[0] // 2
                out = torch.cat([out[h:], out[h:]], 0)   # uncond := cond -> guided = cond
        if spec.pg > 0 and self.flow:
            out = self._particle(out, args, kw, step)
        if want_dict:
            from diffusers.models.modeling_outputs import Transformer2DModelOutput
            return Transformer2DModelOutput(sample=out)
        return (out,)

    def _cads(self, kw, u):
        """Anneal the conditional text embeddings: y' = sqrt(g) y + s sqrt(1-g) n, then rescale."""
        import torch
        g = cads_gamma(u, self.spec.cads_t1, self.spec.cads_t2)
        if g >= 1.0:
            return kw
        kw = dict(kw)
        s, psi = self.spec.cads, self.spec.cads_psi
        for key in ("encoder_hidden_states", "pooled_projections"):
            y = kw.get(key)
            if y is None or not torch.is_tensor(y):
                continue
            B = y.shape[0]
            n_items = len(self.cads_noise.gens)
            h = B // 2 if self.cfg_batched else 0
            yc = y[h:].float()
            if yc.shape[0] != n_items:
                continue
            n = self.cads_noise.randn(yc.shape[1:], yc.device, torch.float32)
            n = n * (yc != 0)          # SD3 zero-pads CLIP features to the T5 width: keep the padding exact
            yn = math.sqrt(g) * yc + s * math.sqrt(1 - g) * n
            dims = tuple(range(1, yc.dim()))
            yr = (yn - yn.mean(dims, keepdim=True)) / (yn.std(dims, keepdim=True) + 1e-6) * yc.std(dims, keepdim=True) + yc.mean(dims, keepdim=True)
            yf = psi * yr + (1 - psi) * yn
            kw[key] = torch.cat([y[:h], yf.to(y.dtype)], 0) if h else yf.to(y.dtype)
        return kw

    def _particle(self, v, args, kw, step):
        """Latent particle guidance: push predicted x0 of the images in the batch apart (RBF kernel)."""
        import torch
        x = kw.get("hidden_states", args[0] if args else None)
        sig = float(self.scheduler.sigmas[step])
        if sig <= 1e-4 or x is None:
            return v
        B = v.shape[0]
        h = B // 2 if self.cfg_batched else 0
        xc = x[h:].float().flatten(1)
        vc = v[h:].float().flatten(1)
        if xc.shape[0] < 2:
            return v
        x0 = xc - sig * vc
        d2 = torch.cdist(x0, x0) ** 2
        med = d2[d2 > 0].median() if (d2 > 0).any() else torch.tensor(1.0, device=d2.device)
        k = torch.exp(-d2 / (med + 1e-8))
        diff = x0[:, None, :] - x0[None, :, :]
        delta = (k[..., None] * diff).sum(1) / k.shape[0]
        delta = delta / (delta.norm(dim=1, keepdim=True) + 1e-8) * x0.norm(dim=1, keepdim=True) * self.spec.pg  # ||delta|| = pg ||x0||
        shift = (-delta / sig).view_as(v[h:]).to(v.dtype)
        if h:
            return v + torch.cat([shift, shift], 0)
        return v + shift

    # ---- Flow-GRPO SDE step (flow_grpo/diffusers_patch/sd3_sde_with_logprob.py, sde_type='sde') ----
    def _sde_step(self, model_output, timestep, sample, *a, return_dict=True, **k):
        import torch
        sch = self.scheduler
        if sch.step_index is None:
            sch._init_step_index(timestep)
        i = sch.step_index
        dtype = sample.dtype
        mo, x = model_output.float(), sample.float()
        sigma = sch.sigmas[i].to(x.device).float()
        sigma_prev = sch.sigmas[i + 1].to(x.device).float()
        sigma_max = sch.sigmas[1].item()
        dt = sigma_prev - sigma
        denom = 1 - (sigma_max if float(sigma) == 1.0 else sigma)
        std = torch.sqrt(sigma / denom) * self.spec.eta
        mean = x * (1 + std ** 2 / (2 * sigma) * dt) + mo * (1 + std ** 2 * (1 - sigma) / (2 * sigma)) * dt
        noise = self.sde_noise.randn(x.shape[1:], x.device, torch.float32)
        prev = mean + std * torch.sqrt(-dt) * noise
        sch._step_index += 1
        prev = prev.to(dtype)
        if return_dict:
            from diffusers.schedulers.scheduling_flow_match_euler_discrete import FlowMatchEulerDiscreteSchedulerOutput
            return FlowMatchEulerDiscreteSchedulerOutput(prev_sample=prev)
        return (prev,)


# --------------------------------------------------------------------------------------------------
# family wrapper
# --------------------------------------------------------------------------------------------------
class Family:
    """Loads one family's pipeline + sharpeners and generates images for any member spec.

    loras: names of LoRA sharpeners to load as adapters (all resident; switching is free)
    full : name of a full-weight sharpener. FLUX: replaces the base transformer (only that member and
           base-free specs can run). SDXL: loaded next to the base UNet (all corridors work).
    """

    def __init__(self, family: str, loras=(), full: str | None = None, device="cuda", dtype="bf16",
                 offload=False):
        import torch
        self.name = family
        self.cfg = FAMILIES[family]
        self.kind = self.cfg["kind"]
        self.device = device
        self.dtype = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}[dtype]
        self.full_name = full
        self.replaced_base = False
        t0 = time.time()
        self.pipe = self._load_pipeline(full)
        self.denoiser = self.pipe.transformer if self.kind in ("sd3", "flux") else self.pipe.unet
        self.loras = []
        for name in loras:
            ref = self.cfg["loras"][name]
            repo, sub = _split_repo(ref)
            if sub.endswith(".safetensors"):          # non-PEFT (kohya/BFL) LoRA file
                self.pipe.load_lora_weights(repo, weight_name=sub, adapter_name=name)
            else:
                load_peft_lora(self.denoiser, repo, name)
            self.loras.append(name)
        fulls = {}
        if full and self.kind == "sdxl":
            fulls[full] = self._load_full_unet(full)
        if offload:
            self.pipe.enable_model_cpu_offload()
        else:
            self.pipe.to(device)
            for m in fulls.values():
                m.to(device)
        self.pipe.set_progress_bar_config(disable=True)
        self.ctrl = Controller(self.denoiser, self.pipe.scheduler, fulls=fulls,
                               cfg_batched=self.kind in ("sd3", "sdxl"), flow=self.cfg["flow"])
        self.ctrl.switch.use(None)
        self.load_seconds = time.time() - t0

    # ---- loading ----
    def _load_pipeline(self, full):
        import torch
        from huggingface_hub import hf_hub_download
        base = self.cfg["base"]
        if self.kind == "sd3":
            from diffusers import StableDiffusion3Pipeline
            return StableDiffusion3Pipeline.from_pretrained(base, torch_dtype=self.dtype)
        if self.kind == "flux":
            from diffusers import FluxPipeline, FluxTransformer2DModel
            kw = {}
            if full:
                repo, sub = _split_repo(self.cfg["full"][full])
                if sub.endswith(".safetensors"):
                    path = hf_hub_download(repo, sub)
                    tr = FluxTransformer2DModel.from_single_file(path, torch_dtype=self.dtype,
                                                                 config=base, subfolder="transformer")
                else:
                    tr = FluxTransformer2DModel.from_pretrained(repo, subfolder=sub, torch_dtype=self.dtype)
                kw["transformer"] = tr
                self.replaced_base = True
            return FluxPipeline.from_pretrained(base, torch_dtype=self.dtype, **kw)
        if self.kind == "sdxl":
            from diffusers import AutoencoderKL, StableDiffusionXLPipeline
            vae = AutoencoderKL.from_pretrained("madebyollin/sdxl-vae-fp16-fix", torch_dtype=torch.float16)
            return StableDiffusionXLPipeline.from_pretrained(base, torch_dtype=torch.float16, variant="fp16",
                                                             vae=vae)
        raise ValueError(self.kind)

    def _load_full_unet(self, full):
        import torch
        from diffusers import UNet2DConditionModel
        repo, sub = _split_repo(self.cfg["full"][full])
        return UNet2DConditionModel.from_pretrained(repo, subfolder=sub, torch_dtype=torch.float16)

    # ---- generation ----
    def check_spec(self, spec: MemberSpec):
        if spec.sharp is None:
            if self.replaced_base:
                raise ValueError("base transformer was replaced by a full sharpener in this process")
            return
        if spec.sharp in self.loras:
            return
        if spec.sharp == self.full_name:
            if self.replaced_base:
                if spec.kind != "lora" or spec.a != 1.0:
                    raise ValueError(f"{spec.raw}: full FLUX sharpener only supports the plain member")
                return
            if spec.kind == "lora" and spec.a != 1.0:
                raise ValueError("LoRA scale needs a LoRA sharpener (use vmix for full checkpoints)")
            return
        raise ValueError(f"sharpener {spec.sharp!r} not loaded (loras={self.loras}, full={self.full_name})")

    def latent_shape(self, res):
        if self.kind == "sd3":
            return (16, res // 8, res // 8)
        if self.kind == "flux":
            return (16, 2 * (res // 16), 2 * (res // 16))
        return (4, res // 8, res // 8)

    def generate(self, prompt: str, seeds, spec: MemberSpec | str, res=None, steps=None):
        """Images for one prompt, one per seed (paired across members)."""
        import torch
        if isinstance(spec, str):
            spec = MemberSpec.parse(spec)
        self.check_spec(spec)
        d = self.cfg["defaults"]
        res = res or d["res"]
        steps = steps or d["steps"]
        cfg = spec.cfg if spec.cfg is not None else d["cfg"]
        B = len(seeds)
        lat = initial_noise(seeds, self.latent_shape(res)) * spec.temp
        # the plain full-FLUX member runs on the replaced transformer: plan must call the denoiser itself
        if self.replaced_base and spec.sharp == self.full_name:
            spec = MemberSpec.parse("base" + (spec.raw[len(spec.sharp):] if "|" in spec.raw else ""))
        self.ctrl.begin(spec, steps, seeds)
        try:
            with torch.inference_mode():
                if self.kind == "sd3":
                    out = self.pipe(prompt=prompt, negative_prompt="", num_images_per_prompt=B,
                                    height=res, width=res, num_inference_steps=steps, guidance_scale=cfg,
                                    latents=lat.to(self.device, self.dtype), output_type="pil")
                elif self.kind == "flux":
                    c, h, w = lat.shape[1:]
                    packed = self.pipe._pack_latents(lat, B, c, h, w)
                    out = self.pipe(prompt=prompt, num_images_per_prompt=B, height=res, width=res,
                                    num_inference_steps=steps, guidance_scale=cfg, max_sequence_length=512,
                                    latents=packed.to(self.device, self.dtype), output_type="pil")
                else:
                    out = self.pipe(prompt=prompt, negative_prompt="", num_images_per_prompt=B,
                                    height=res, width=res, num_inference_steps=steps, guidance_scale=cfg,
                                    latents=lat.to(self.device, torch.float16), output_type="pil")
        finally:
            self.ctrl.end()
        return out.images
