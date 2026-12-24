"""Optional, process-local choice between equivalent matrix formulations."""

from copy import copy
from statistics import median
from time import perf_counter_ns

import numpy as np

from mynn.backend import cp


def _sync():
    if cp is not np:
        cp.cuda.get_current_stream().synchronize()


def select_rows(layer, x, default):
    """Time complete calls, alternating order. Never write to live gradients or weights."""
    probe = copy(layer)
    probe.cache = None
    probe.grads = {}
    probe.autotune = False
    probe.init = layer.init.copy()
    timings = {False: [], True: []}
    grad = None
    for round_id in range(6):
        for rows in (False, True) if round_id % 2 == 0 else (True, False):
            probe.init["algorithm"] = "rows" if rows else "columns"
            _sync()
            start = perf_counter_ns()
            y = probe.forward(x)
            if layer.training:
                if grad is None:
                    grad = cp.ones_like(y)
                probe.backward(grad)
            _sync()
            elapsed = perf_counter_ns() - start
            if round_id:  # discard both warmups
                timings[rows].append(elapsed)
            del y
    # Prefer a deterministic tie-break over reacting to small timing differences.
    if median(timings[not default]) < 0.95 * median(timings[default]):
        return not default
    return default
