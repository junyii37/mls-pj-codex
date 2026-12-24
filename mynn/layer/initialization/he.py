from math import prod, sqrt

from mynn.backend import cp


def He(size):
    """He normal for linear (in, out) and convolution (out, in, kh, kw)."""
    if len(size) == 1:
        return cp.zeros(size, dtype=cp.float32)
    if len(size) not in (2, 4):
        raise ValueError(f"Unsupported parameter shape {size}")
    fan_in = size[0] if len(size) == 2 else prod(size[1:])
    return cp.random.normal(0, sqrt(2 / fan_in), size).astype(cp.float32)
