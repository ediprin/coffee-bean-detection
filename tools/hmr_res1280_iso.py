"""Cache deterministic, image-independent frequency masks for the pinned ISO transform."""

from contextlib import contextmanager

import torch


@contextmanager
def cached_fields(pipe):
    original = pipe.raw_field
    masks = {}

    def field(spec, s, m):
        f, r, d, iy, ix, pad, h, w = spec
        key = (f.device, f.dtype, h, w, pad, s, m)
        if key not in masks:
            mask = (1 - torch.exp(-0.5 * (r / s).square())) * ((1 - m) + m * d)
            masks[key] = 0.5 * (mask + mask[iy][:, ix])
            probe = torch.fft.ifft2(f * masks[key]).real[pad : pad + h, pad : pad + w]
            if not torch.equal(probe, original(spec, s, m)):
                raise ValueError("New mask disagrees with original filter")
            return probe
        return torch.fft.ifft2(f * masks[key]).real[pad : pad + h, pad : pad + w]

    try:
        pipe.raw_field = field
        yield
    finally:
        pipe.raw_field = original
        masks.clear()
