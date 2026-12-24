"""Select once before importing mynn. Keep CPU-only installs lightweight."""

import os

import numpy as np


def _select():
    backend = os.getenv("MYNN_BACKEND", "auto").lower()
    if backend == "numpy":
        return np
    if backend not in {"auto", "cupy"}:
        raise ValueError("MYNN_BACKEND must be auto, numpy or cupy")
    try:
        import cupy
    except ImportError:
        if backend == "cupy":
            raise
        return np
    try:
        if cupy.cuda.runtime.getDeviceCount() > 0:
            return cupy
    except cupy.cuda.runtime.CUDARuntimeError:
        if backend == "cupy":
            raise
    if backend == "cupy":
        raise RuntimeError("MYNN_BACKEND=cupy requires a CUDA device")
    return np


cp = _select()
if cp is np:
    from numpy.lib.stride_tricks import sliding_window_view
else:
    from cupy.lib.stride_tricks import sliding_window_view

__all__ = ["cp", "sliding_window_view", "asnumpy"]


def asnumpy(x):
    return np.asarray(x) if cp is np else cp.asnumpy(x)
