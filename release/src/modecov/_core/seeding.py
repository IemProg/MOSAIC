"""Paired noise: the seed of image j of prompt p is the same for every member.

seed(p, j) = (sha256(prompt_id) mod 2^31) * 1000 + j. The initial latent (and every auxiliary noise
stream: SDE noise, CADS condition noise) is drawn on the CPU from torch.Generator(seed + offset), so
it does not depend on the GPU, the batch size, or the member.
"""
from __future__ import annotations

import hashlib

SDE_OFFSET = 7_919        # streams are separated by large odd offsets times 2^32 (see stream_seed)
CADS_OFFSET = 104_729


def prompt_hash(prompt_id: str) -> int:
    return int(hashlib.sha256(prompt_id.encode()).hexdigest()[:8], 16) % (2 ** 31)


def image_seed(prompt_id: str, j: int) -> int:
    assert 0 <= j < 1000
    return prompt_hash(prompt_id) * 1000 + j


def stream_seed(seed: int, offset: int) -> int:
    return (seed + offset * (2 ** 32)) % (2 ** 63)


def initial_noise(seeds, shape, dtype=None):
    """Stack of CPU-generated standard normal tensors, one per seed, shape (len(seeds), *shape)."""
    import torch
    out = []
    for s in seeds:
        g = torch.Generator("cpu").manual_seed(int(s))
        out.append(torch.randn(shape, generator=g, dtype=torch.float32))
    x = torch.stack(out)
    return x if dtype is None else x.to(dtype)


class NoiseStreams:
    """Per-image CPU generators for noise consumed during sampling (SDE steps, CADS)."""

    def __init__(self, seeds, offset):
        import torch
        self.gens = [torch.Generator("cpu").manual_seed(stream_seed(int(s), offset)) for s in seeds]

    def randn(self, shape_per_item, device, dtype):
        import torch
        x = torch.stack([torch.randn(shape_per_item, generator=g, dtype=torch.float32) for g in self.gens])
        return x.to(device=device, dtype=dtype)
