"""Pure-torch guidance terms used by the joint sampler (no pipeline state; unit-tested on CPU).

Conventions (flow matching, SD3 / FLUX): x_sigma = (1 - sigma) x0 + sigma eps, velocity v = eps - x0, so the
one-step endpoint (predicted clean latent) is x0 = x - sigma v. Shifting x0 by delta at fixed x means
v <- v - delta / sigma. Progress u = 1 - step / num_steps (u = 1 at pure noise), as in mosaic.members.

Cross-member guidance (CMG, ours)
---------------------------------
Particles i (LoRA images of the grid) are pushed away from *anchors* a (base images of the same grid,
generated jointly, so their predicted x0 at the same step is available at no extra NFE) and from each
other, in a feature space phi of the predicted endpoint:

    F_i = sum_j c_ij K_ij (f_i - f_j),     K_ij = exp(-||f_i - f_j||^2 / h^2),  h^2 = median pairwise d^2
    c_ij = w_anchor (j an anchor, repel)   |  -w_anchor * U_j (j an anchor, attract variant)
           w_mutual (j another particle)   |  0 (j not visible to i: later block, see `visibility`)
    U_j  = 1 - max_{i particle} K_ij       ("uncoveredness" of anchor j: base modes no particle is near)

F_i is pulled back to latent space (J_phi^T F_i; identity / adjoint pooling / autograd VJP) and applied as
an x0 shift of fixed relative size, scaled by the kernel mass so isolated particles are left alone:

    delta_i = lam * ||x0_i|| * m_i * J^T F_i / ||J^T F_i||,   m_i = sum_j |c_ij| K_ij / sum_j |c_ij|

optionally projected orthogonal to the particle's own velocity (keeps the LoRA's "quality direction").
"""
from __future__ import annotations

import math

import torch


# ------------------------------------------------------------------ feature maps of the endpoint
def pool_features(x0: torch.Tensor, r: int) -> torch.Tensor:
    """Average-pool a (B, C, H, W) latent to r x r (layout space); r = 0 means the raw latent."""
    if r <= 0 or r >= x0.shape[-1]:
        return x0.flatten(1)
    return torch.nn.functional.adaptive_avg_pool2d(x0, r).flatten(1)


def median_bandwidth(f: torch.Tensor) -> torch.Tensor:
    d2 = torch.cdist(f, f) ** 2
    off = d2[~torch.eye(len(f), dtype=torch.bool, device=f.device)]
    off = off[off > 0]
    return off.median() if off.numel() else torch.tensor(1.0, device=f.device)


def cmg_field(f: torch.Tensor, is_anchor: torch.Tensor, visible: torch.Tensor, w_anchor: float, w_mutual: float,
              attract: bool = False):
    """Feature-space field F (B, D) and kernel mass m (B,) for every item (anchors get F = 0, m = 0).

    f        : (B, D) features of all items of one prompt (anchors and particles)
    is_anchor: (B,) bool
    visible  : (B, B) bool, visible[i, j] = item i may react to item j (block-causal mask)
    """
    B = f.shape[0]
    f = f.float()
    dev = f.device
    is_anchor = is_anchor.to(dev)
    visible = visible.to(dev)
    d2 = torch.cdist(f, f) ** 2
    eye = torch.eye(B, dtype=torch.bool, device=dev)
    part = ~is_anchor
    # Everything item i uses depends only on the items visible to i (prefix exactness of block-causal grids):
    # bandwidth h_i^2 = median pairwise d^2 among i's visible set, uncoveredness from i's visible particles.
    K = torch.zeros(B, B, device=dev)
    c = torch.zeros(B, B, device=dev)
    for i in range(B):
        if is_anchor[i]:
            continue                                                   # anchors are never moved
        vi = visible[i]
        sub = d2[vi][:, vi]
        off = sub[~torch.eye(int(vi.sum()), dtype=torch.bool, device=dev)]
        off = off[off > 0]
        h2 = off.median() if off.numel() else torch.tensor(1.0, device=dev)
        Ki = torch.exp(-d2 / (h2 + 1e-12))                             # (B, B) under i's bandwidth
        K[i] = Ki[i]
        ci = torch.zeros(B, device=dev)
        ci[part] = w_mutual
        if attract:
            pv = part & vi                                             # particles i can see (incl. itself)
            U = 1.0 - Ki[pv].max(0).values                             # per anchor j: 1 - closest visible particle
            ci[is_anchor] = -w_anchor * U[is_anchor]
        else:
            ci[is_anchor] = w_anchor
        c[i] = ci.masked_fill(eye[i] | ~vi, 0.0)
    diff = f[:, None, :] - f[None, :, :]                               # f_i - f_j
    F = ((c * K)[..., None] * diff).sum(1)
    denom = c.abs().sum(1)
    m = torch.where(denom > 0, (c.abs() * K).sum(1) / denom.clamp_min(1e-12), torch.zeros_like(denom))
    return F, m, K


def block_visibility(n: int, block: int, device=None) -> torch.Tensor:
    """visible[i, j] = block(j) <= block(i): prefixes of length (multiple of `block`) are exact grids."""
    b = torch.arange(n, device=device) // max(block, 1)
    return b[None, :] <= b[:, None]


def scale_shift(g: torch.Tensor, x0: torch.Tensor, m: torch.Tensor, lam: float, v: torch.Tensor | None = None,
                perp: float = 0.0) -> torch.Tensor:
    """delta_i = lam ||x0_i|| m_i g_i / ||g_i||, optionally with the component along v_i removed (perp in [0,1])."""
    sh = g.shape
    g = g.flatten(1).float()
    if v is not None and perp > 0:
        vv = v.flatten(1).float()
        g = g - perp * (g * vv).sum(1, keepdim=True) / ((vv * vv).sum(1, keepdim=True) + 1e-8) * vv
    n = g.norm(dim=1, keepdim=True)
    g = torch.where(n > 0, g / n.clamp_min(1e-12), torch.zeros_like(g))
    out = lam * x0.flatten(1).float().norm(dim=1, keepdim=True) * m.float()[:, None] * g
    return out.view(sh)


def window_weight(u: float, lo: float, hi: float, shape: str = "box") -> float:
    """Schedule over progress u (1 = noise): box on [lo, hi], or cos^2 bump peaking at the window centre."""
    if not (lo <= u <= hi) or hi <= lo:
        return 0.0
    if shape == "box":
        return 1.0
    if shape == "cos2":
        z = (u - lo) / (hi - lo)
        return math.sin(math.pi * z) ** 2
    raise ValueError(shape)


# ------------------------------------------------------------------ APG (Sadat et al., ICLR 2025)
class APGState:
    """Adaptive projected guidance on denoised predictions (official-code order: momentum, rescale, project)."""

    def __init__(self, eta: float = 0.0, r: float = 0.0, beta: float = -0.5):
        self.eta, self.r, self.beta = eta, r, beta
        self.running = None

    def guided_x0(self, D_c: torch.Tensor, D_u: torch.Tensor, w: float) -> torch.Tensor:
        diff = (D_c - D_u).float()
        self.running = diff if self.running is None else diff + self.beta * self.running
        diff = self.running
        if self.r > 0:
            nrm = diff.flatten(1).norm(dim=1).view(-1, *[1] * (diff.dim() - 1))
            diff = diff * torch.clamp(self.r / (nrm + 1e-8), max=1.0)
        Dc = D_c.float()
        dims = tuple(range(1, Dc.dim()))
        par = (diff * Dc).sum(dims, keepdim=True) / ((Dc * Dc).sum(dims, keepdim=True) + 1e-8) * Dc
        orth = diff - par
        return Dc + (w - 1.0) * (orth + self.eta * par)


# ------------------------------------------------------------------ OSCAR (Wu et al., arXiv 2510.09060)
def oscar_energy_grad_Z(Z: torch.Tensor, tau: float = 1.0, alpha: float = 0.5, eps: float = 1e-3):
    """Gradient of E(Z) = -1/2 logdet(I + tau W^1/2 Z Z^T W^1/2) w.r.t. Z (leverage weights W held fixed).

    Leverage s_i = [(Z Z^T + eps I)^-1]_ii, w_i = s_i^alpha / sum_j s_j^alpha ("push weak, not strong")."""
    Z = Z.detach().float()
    B = Z.shape[0]
    I = torch.eye(B, device=Z.device)
    with torch.no_grad():
        s = torch.linalg.inv(Z @ Z.T + eps * I).diagonal().clamp_min(1e-12)
        w = s ** alpha
        w = w / w.sum()
    Zr = Z.clone().requires_grad_(True)
    with torch.enable_grad():
        Wh = w.sqrt()[:, None]
        Kt = (Wh * Zr) @ (Wh * Zr).T
        E = -0.5 * torch.logdet(I + tau * Kt)
        (g,) = torch.autograd.grad(E, Zr)
    return g, w


def oscar_control(g: torch.Tensor, v: torch.Tensor, p_perp: float = 0.95, cap_ratio: float = 0.3,
                  gamma: float = 0.12) -> torch.Tensor:
    """Projected, capped control gamma * g_perp (the term subtracted from v): ||gamma g|| <= cap_ratio ||v||."""
    sh = g.shape
    gg, vv = g.flatten(1).float(), v.flatten(1).float()
    gg = gg - p_perp * (gg * vv).sum(1, keepdim=True) / ((vv * vv).sum(1, keepdim=True) + 1e-8) * vv
    n, nv = gg.norm(dim=1, keepdim=True), vv.norm(dim=1, keepdim=True)
    # gamma is relative to the base displacement: ||ctl|| = gamma ||v|| along the projected energy gradient, capped at
    # cap_ratio ||v||. (The raw VJP through VAE decoder + CLIP is ~1e-6 of ||v||, so an absolute gamma would be a no-op;
    # smoke test 2026-10-25: rel_ctl 9e-7.) Deviation from the paper's unspecified gradient scale; stated in REPORT.md.
    ctl = torch.where(n > 0, gg / n.clamp_min(1e-30), torch.zeros_like(gg)) * torch.clamp(torch.full_like(nv, gamma), max=cap_ratio) * nv
    return ctl.view(sh)


def project_out(xi: torch.Tensor, v: torch.Tensor, p: float = 1.0) -> torch.Tensor:
    sh = xi.shape
    a, b = xi.flatten(1).float(), v.flatten(1).float()
    a = a - p * (a * b).sum(1, keepdim=True) / ((b * b).sum(1, keepdim=True) + 1e-8) * b
    return a.view(sh)
