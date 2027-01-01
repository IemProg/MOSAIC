"""Joint sampler: all n images of one prompt in ONE pipeline call, each item with its own member plan, plus
batch-coupled guidance (cross-member guidance, OSCAR) or per-item guidance (APG).

The hook replaces `denoiser.forward` for the duration of one generation (context manager) and calls the
un-patched forward of mosaic's Controller on sub-batches: items that need the base at this step go in one
call (adapters off), items that need the LoRA in another. Per step, the transformer sees every item exactly
once per CFG branch, so the NFE equals that of sampling the items separately (we count it, `self.nfe`).

Base items are never modified by any guidance term, so a base item with seed j reproduces the base pool
image j (up to bf16 batch-composition noise); a LoRA item at lam = 0 reproduces the LoRA pool image j.
"""
from __future__ import annotations

import math

import torch

from ..members import MemberSpec, progress
from ..seeding import NoiseStreams, initial_noise
from . import guidance as G
from .methods import Method

OSCAR_OFFSET = 15_485_863


class FeatureFn:
    """Decoded-image features of a predicted latent with a VJP (SD3 VAE -> CLIP / DINOv2), chunked."""

    def __init__(self, vae, kind: str, device, chunk: int = 4):
        from transformers import AutoModel, CLIPModel
        self.vae, self.kind, self.device, self.chunk = vae, kind, device, chunk
        if kind == "clip":
            self.model = CLIPModel.from_pretrained("openai/clip-vit-large-patch14", torch_dtype=torch.bfloat16).to(device).eval()
            self.mean = torch.tensor([0.48145466, 0.4578275, 0.40821073], device=device).view(1, 3, 1, 1)
            self.std = torch.tensor([0.26862954, 0.26130258, 0.27577711], device=device).view(1, 3, 1, 1)
        elif kind == "dino":
            self.model = AutoModel.from_pretrained("facebook/dinov2-base", torch_dtype=torch.bfloat16).to(device).eval()
            self.mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
            self.std = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)
        else:
            raise ValueError(kind)
        for p in self.model.parameters():
            p.requires_grad_(False)
        self.calls = 0

    def _f(self, x0):
        c = self.vae.config
        z = x0.to(self.vae.dtype) / c.scaling_factor + getattr(c, "shift_factor", 0.0)
        img = self.vae.decode(z, return_dict=False)[0].float()
        img = ((img + 1) / 2).clamp(0, 1)
        img = torch.nn.functional.interpolate(img, size=224, mode="bilinear", antialias=False, align_corners=False)
        img = ((img - self.mean) / self.std).to(torch.bfloat16)
        if self.kind == "clip":
            f = self.model.get_image_features(pixel_values=img)
            if not torch.is_tensor(f):
                f = f.pooler_output if getattr(f, "pooler_output", None) is not None else f[0]
        else:
            f = self.model(pixel_values=img).last_hidden_state[:, 0]
        f = f.float()
        return f / f.norm(dim=-1, keepdim=True)

    def features(self, x0):
        with torch.no_grad():
            return torch.cat([self._f(x0[i:i + self.chunk]) for i in range(0, len(x0), self.chunk)])

    def vjp(self, x0, gf):
        """J_phi(x0)^T gf, chunked (gf fixed from the full batch)."""
        out = []
        for i in range(0, len(x0), self.chunk):
            xi = x0[i:i + self.chunk].detach().float().clone().requires_grad_(True)
            with torch.enable_grad():
                f = self._f(xi)
                (g,) = torch.autograd.grad(f, xi, grad_outputs=gf[i:i + self.chunk].to(f.dtype))
            out.append(g.detach())
        self.calls += 1
        return torch.cat(out)


class JointHook:
    def __init__(self, denoiser, ctrl, scheduler, method: Method, items, seeds, num_steps: int, cfg: float,
                 cfg_batched: bool = True, feature_fn: FeatureFn | None = None, log=None):
        self.denoiser, self.ctrl, self.scheduler = denoiser, ctrl, scheduler
        self.method = method
        self.items = [MemberSpec.parse(s) if isinstance(s, str) else s for s in items]
        self.N = len(self.items)
        self.roles = method.roles(self.N)
        self.is_anchor = torch.tensor([r == "B" for r in self.roles])
        self.num_steps, self.cfg, self.cfg_batched = num_steps, cfg, cfg_batched
        self.feature_fn = feature_fn
        self.nfe = 0
        self.extra = dict(vjp_steps=0, guided_steps=0)
        self.log = log if log is not None else []
        self.apg = G.APGState(method.opts["eta"], method.opts["r"], method.opts["beta"]) if method.kind == "apg" else None
        self.noise = NoiseStreams(seeds, OSCAR_OFFSET) if method.kind == "oscar" and method.opts["ns"] > 0 else None
        self._saved = None

    def __enter__(self):
        self._saved = self.denoiser.forward
        self.denoiser.forward = self.forward
        self.ctrl.switch.state = None
        return self

    def __exit__(self, *exc):
        self.denoiser.forward = self._saved
        self.ctrl.switch.use(None)

    def current_step(self):
        si = getattr(self.scheduler, "step_index", None)
        return int(si) if si is not None else 0

    # ------------------------------------------------------------------ velocity per item
    def _velocity(self, kw, step):
        N = self.N
        x = kw["hidden_states"]
        Bt = x.shape[0]
        groups = {}
        for i, sp in enumerate(self.items):
            for w, sharp, alpha in sp.plan(step, self.num_steps):
                groups.setdefault((sharp, float(alpha)), []).append((i, w))
        out = None
        for (sharp, alpha), lst in groups.items():
            idx = [i for i, _ in lst]
            rows = idx + [N + i for i in idx] if self.cfg_batched else idx
            wts = torch.tensor([w for _, w in lst] * (2 if self.cfg_batched else 1), device=x.device, dtype=torch.float32)
            rows_t = torch.tensor(rows, device=x.device)
            sub = {k: (v.index_select(0, rows_t) if torch.is_tensor(v) and v.dim() > 0 and v.shape[0] == Bt else v)
                   for k, v in kw.items()}
            o = self.ctrl._call(sharp, alpha, (), sub)[0].float()
            if out is None:
                out = torch.zeros((Bt,) + tuple(o.shape[1:]), device=o.device, dtype=torch.float32)
            out.index_add_(0, rows_t, o * wts.view(-1, *[1] * (o.dim() - 1)))
            self.nfe += len(rows)
        return out

    # ------------------------------------------------------------------ forward
    def forward(self, *args, **kw):
        if args:
            raise RuntimeError("JointHook expects keyword arguments only")
        step = self.current_step()
        want_dict = kw.get("return_dict", True)
        kw = dict(kw, return_dict=False)
        dtype = kw["hidden_states"].dtype
        out = self._velocity(kw, step)
        sig = float(self.scheduler.sigmas[step])
        k = self.method.kind
        if k in ("cmg", "oscar", "apg") and sig > 1e-4:
            out = getattr(self, "_" + k)(out, kw["hidden_states"].float(), step, sig)
        out = out.to(dtype)
        if want_dict:
            from diffusers.models.modeling_outputs import Transformer2DModelOutput
            return Transformer2DModelOutput(sample=out)
        return (out,)

    def _split(self, out, x):
        N = self.N
        if self.cfg_batched:
            vu, vc = out[:N], out[N:]
            return vu, vc, vu + self.cfg * (vc - vu), x[N:]
        return None, out, out, x

    def _add(self, out, shift, mask):
        """Add a velocity shift (N, ...) to the items in mask, in both CFG branches (survives the CFG combine)."""
        N = self.N
        shift = shift * mask.to(shift.device).view(-1, *[1] * (shift.dim() - 1)).float()
        if self.cfg_batched:
            out[:N] += shift
            out[N:] += shift
        else:
            out += shift
        return out

    # ---- cross-member guidance ----
    def _cmg(self, out, x, step, sig):
        o = self.method.opts
        u = progress(step, self.num_steps)
        wt = G.window_weight(u, o["u"][0], o["u"][1], o["sh"])
        if wt == 0 or o["lam"] == 0:
            return out
        _, _, vg, xc = self._split(out, x)
        x0 = xc - sig * vg
        anchor = self.is_anchor.to(x0.device)
        vis = G.block_visibility(self.N, o["blk"], x0.device)
        sp = str(o["sp"])
        if sp in ("clip", "dino"):
            f = self.feature_fn.features(x0)
            F, m, _ = G.cmg_field(f, anchor, vis, o["wa"], o["wm"], bool(o["att"]))
            g = self.feature_fn.vjp(x0, F)
            self.extra["vjp_steps"] += 1
        else:
            r = int(sp)
            f = G.pool_features(x0, r)
            F, m, _ = G.cmg_field(f, anchor, vis, o["wa"], o["wm"], bool(o["att"]))
            if r <= 0 or r >= x0.shape[-1]:
                g = F.view_as(x0)
            else:   # adjoint of average pooling (up to a constant): nearest upsampling
                C = x0.shape[1]
                g = torch.nn.functional.interpolate(F.view(-1, C, r, r), size=x0.shape[-2:], mode="nearest")
        delta = G.scale_shift(g, x0, m, o["lam"] * wt, v=vg, perp=o["perp"])
        self.extra["guided_steps"] += 1
        part = ~anchor
        self.log.append(dict(step=step, u=round(u, 3), sigma=round(sig, 4), mass=[round(float(a), 3) for a in m[part].tolist()],
                             rel_shift=float((delta[part].flatten(1).norm(dim=1) / x0[part].flatten(1).norm(dim=1).clamp_min(1e-8)).mean())))
        return self._add(out, -delta / sig, part)

    # ---- APG ----
    def _apg(self, out, x, step, sig):
        if not self.cfg_batched:
            return out
        N = self.N
        vu, vc, _, xc = self._split(out, x)
        D_c, D_u = xc - sig * vc, xc - sig * vu
        Dg = self.apg.guided_x0(D_c, D_u, self.method.opts["w"])
        if step % 5 == 0:
            self.log.append(dict(step=step, sigma=round(sig, 4), dD_norm=float((D_c - D_u).flatten(1).norm(dim=1).mean()),
                                 D_norm=float(D_c.flatten(1).norm(dim=1).mean())))
        vg = (xc - Dg) / sig
        out = out.clone()
        out[:N] = vg      # both branches = guided velocity -> the pipeline's CFG combine returns vg
        out[N:] = vg
        return out

    # ---- OSCAR ----
    def _oscar(self, out, x, step, sig):
        o = self.method.opts
        lo, hi = o["gate"]
        if not (lo <= sig <= hi):
            return out
        z = (sig - lo) / (hi - lo)
        gamma = o["g"] * math.sin(math.pi * z) ** 2          # cos^2 bump, zero at the gate ends, peak mid-gate
        _, _, vg, xc = self._split(out, x)
        x0 = xc - sig * vg
        Z = self.feature_fn.features(x0)
        gZ, _ = G.oscar_energy_grad_Z(Z, tau=o["tau"], alpha=o["al"])
        gx = self.feature_fn.vjp(x0, gZ)
        self.extra["vjp_steps"] += 1
        # x0 = x - sig v  =>  dE/dx through the endpoint = gx (x0 depends on x with unit Jacobian at fixed v)
        ctl = G.oscar_control(gx, vg, p_perp=o["pp"], cap_ratio=o["cap"], gamma=gamma)
        shift = ctl.to(out.dtype)                           # v_ours = eps - x0 = -v_theirs  =>  v_ours += gamma g_perp
        if self.noise is not None:
            nxt = float(self.scheduler.sigmas[step + 1])
            dsig = nxt - sig
            if abs(dsig) > 0:
                xi = self.noise.randn(x0.shape[1:], x0.device, torch.float32)
                xi = G.project_out(xi, vg, o["pp"])
                n = o["ns"] * math.sqrt(sig * abs(dsig)) * xi   # eta_i = sqrt(t^p |dt|) xi_perp with p = 1, t = sigma
                shift = shift + n / dsig                         # x_next = x + dsig (v + n / dsig) = Euler + n
        self.extra["guided_steps"] += 1
        self.log.append(dict(step=step, sigma=round(sig, 4), gamma=round(gamma, 4),
                             rel_ctl=float((ctl.flatten(1).norm(dim=1) / vg.flatten(1).norm(dim=1).clamp_min(1e-8)).mean())))
        return self._add(out, shift, torch.ones(self.N, dtype=torch.bool))


def generate_joint(fam, prompt: str, seeds, method: Method, res=None, steps=None, feature_fn=None, log=None):
    """All len(seeds) items of one prompt in one SD3.5 pipeline call. Returns (images, hook)."""
    if fam.kind != "sd3":
        raise NotImplementedError("joint sampler: SD3 family only for now (FLUX: cfg_batched=False path untested)")
    d = fam.cfg["defaults"]
    res, steps = res or d["res"], steps or d["steps"]
    cfg = method.opts.get("cfg") or d["cfg"]
    if method.kind == "apg":
        cfg = method.opts["w"]
    items = method.item_specs(len(seeds))
    for s in items:
        fam.check_spec(MemberSpec.parse(s))
    lat = initial_noise(seeds, fam.latent_shape(res))
    if method.kind == "temp":
        lat = lat * float(method.opts["x"])
    fam.ctrl.end()                       # original scheduler.step, adapters off
    hook = JointHook(fam.denoiser, fam.ctrl, fam.pipe.scheduler, method, items, seeds, steps, cfg,
                     cfg_batched=True, feature_fn=feature_fn, log=log)
    with hook, torch.no_grad():
        out = fam.pipe(prompt=prompt, negative_prompt="", num_images_per_prompt=len(seeds), height=res, width=res,
                       num_inference_steps=steps, guidance_scale=cfg, latents=lat.to(fam.device, fam.dtype),
                       output_type="pil")
    return out.images, hook
