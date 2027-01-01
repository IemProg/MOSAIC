"""Method specs of workstream C. A spec string is also the pool's directory tag, so it contains no ':', '|',
'=' or ',' (mosaic.tags.member_tag maps it to itself and every scorer / embedder works unchanged).

    <kind>-<sharp>__<opt>_<opt>...      opt = <letters><value>, e.g. lam0.1, u0.5-1, sch2.3.4

kinds
  cmg    cross-member guidance (ours): base anchors + LoRA particles generated jointly, block-causal
         lam   strength (x0 shift relative to ||x0||)        default 0.1
         wa    anchor weight (repel base)                     default 1
         wm    mutual weight (repel other particles)          default 1
         att   1 = attract toward uncovered base anchors (wa is then the attraction weight)
         sp    feature space: 0 = raw latent, r>0 = r x r pooled latent (layout), dino / clip = decoded image
         u     active window in progress u (1 = noise), e.g. u0.5-1 (early half)  default 0.5-1
         sh    box | cos2 window shape                        default box
         perp  remove this fraction of the shift along the particle's own velocity   default 0
         blk   block size of the block-causal mask            default 4
         sch   cumulative number of LoRA items in the prefixes 4.8.16 (rest base), e.g. sch2.3.4;
               sch4.8.16 = no base anchors (pure LoRA particles with mutual repulsion = CMG's own PG control)
         cfg   guidance scale (default: family default)
         anc   LoRA scale of the anchors (0 = base; e.g. anc0.5 = half-scale LoRA anchors: more accurate, still diverse)
  apg    adaptive projected guidance on the LoRA (Sadat et al. 2025): w (guidance scale), eta, r, beta
  oscar  OSCAR (Wu et al. 2025, arXiv 2510.09060) on the LoRA: g (gamma0), cap, pp (p_perp), gate (sigma
         window lo-hi), ns (noise scale), al (leverage alpha), tau, sp (clip)
  temp   initial-noise temperature on the LoRA (x = scale of the initial latents), test split only
  tiles  per-tile members generated in one batch (debug / smoke; the grid time corridor is computed on CPU
         from the E2 time-switch pools): t<tau list for tsw tiles, e.g. tiles-geneval_nokl__t0.2.0.4.0.6
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

DEFAULTS = {
    "cmg": dict(lam=0.1, wa=1.0, wm=1.0, att=0, sp="8", u=(0.5, 1.0), sh="box", perp=0.0, blk=4, sch=(2, 4, 8), cfg=None, anc=0.0),
    "apg": dict(w=4.5, eta=0.0, r=0.0, beta=-0.5),
    "oscar": dict(g=0.12, cap=0.3, pp=0.95, gate=(0.05, 0.4), ns=1.0, al=0.5, tau=1.0, sp="clip", cfg=None),
    "tiles": dict(t=(), cfg=None),
    "temp": dict(x=1.2, cfg=None),
}


def _num(v):
    return float(v) if any(c in v for c in ".e") else int(v)


@dataclass
class Method:
    kind: str
    sharp: str
    opts: dict = field(default_factory=dict)
    raw: str = ""

    @classmethod
    def parse(cls, spec: str) -> "Method":
        spec = spec.strip()
        if re.search(r"[:|=,;]", spec):
            raise ValueError(f"method spec {spec!r} must not contain : | = , ;")
        head, _, rest = spec.partition("__")
        kind, _, sharp = head.partition("-")
        if kind not in DEFAULTS or not sharp:
            raise ValueError(f"unknown method {spec!r}")
        o = dict(DEFAULTS[kind])
        for tok in filter(None, rest.split("_")):
            cand = [key for key in o if tok.startswith(key) and len(tok) > len(key)]
            if not cand:
                raise ValueError(f"unknown option {tok!r} for {kind} in {spec!r}")
            k = max(cand, key=len)
            v = tok[len(k):]
            if k not in ("sp", "sh") and not re.match(r"^-?[0-9.]", v):
                raise ValueError(f"bad value in option {tok!r} of {spec!r}")
            if k in ("u", "gate"):
                lo, hi = v.split("-")
                o[k] = (float(lo), float(hi))
            elif k == "sch":
                o[k] = tuple(int(x) for x in v.split("."))
            elif k == "t":
                xs = v.split(".")
                o[k] = tuple(float(xs[i] + "." + xs[i + 1]) for i in range(0, len(xs), 2))
            elif k in ("sp", "sh"):
                o[k] = v
            else:
                o[k] = _num(v)
        return cls(kind, sharp, o, spec)

    @property
    def tag(self) -> str:
        return self.raw

    # ---- layout of the n items of one prompt ----
    def roles(self, n: int):
        """'B' (base anchor) / 'L' (LoRA particle) per item j (paired seed j)."""
        if self.kind != "cmg":
            return ["L"] * n
        return roles_from_schedule(self.opts["sch"], n, self.opts["blk"])

    def item_specs(self, n: int):
        """mosaic MemberSpec string per item."""
        if self.kind == "tiles":
            ts = self.opts["t"]
            return [f"tsw:{self.sharp}|tau={ts[j % len(ts)]}" for j in range(n)]
        anc = float(self.opts.get("anc", 0.0)) if self.kind == "cmg" else 0.0
        bspec = "base" if anc == 0 else f"{self.sharp}|a={anc}"
        return [bspec if r == "B" else self.sharp for r in self.roles(n)]


def roles_from_schedule(sch, n: int = 16, blk: int = 4):
    """sch = cumulative LoRA counts at prefixes (blk, 2 blk, 4 blk) = (4, 8, 16) for blk 4.
    Inside each block the base anchors come first. Blocks 3-4 share the third increment (ceil to block 3)."""
    a, b, c = sch
    if not (0 <= a <= blk and 0 <= b - a <= blk and 0 <= c - b <= 2 * blk):
        raise ValueError(f"schedule {sch} infeasible for block {blk}")
    per = [a, b - a, (c - b + 1) // 2, (c - b) // 2]
    nb = (n + blk - 1) // blk
    per = (per + [per[-1]] * nb)[:nb]
    out = []
    for nl in per:
        out += ["B"] * (blk - nl) + ["L"] * nl
    return out[:n]


def nfe_per_image(method: Method, steps: int, cfg_batched: bool = True) -> int:
    """Transformer evaluations per image (CFG counts 2 per step); guidance terms add no NFE (see extra cost)."""
    return steps * (2 if cfg_batched else 1)
