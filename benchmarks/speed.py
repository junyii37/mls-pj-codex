"""Portable layer and model benchmarks. Run from the project root with python -m benchmarks.speed."""

import argparse
import json
from statistics import median
from time import perf_counter_ns

import numpy as np

from mynn.backend import cp
from mynn.cli import build_model
from mynn.layer import Conv
from mynn.loss import CrossEntropy
from mynn.optimizer import Adam

# (input channels, output channels, side, kernel, stride, padding)
CASES = {
    "stem": (3, 16, 32, 5, 1, 2),
    "dense": (16, 16, 32, 3, 1, 1),
    "down1": (16, 32, 32, 4, 2, 1),
    "down2": (32, 64, 16, 4, 2, 1),
    "projection": (32, 64, 16, 1, 1, 0),
    "nonoverlap": (32, 64, 16, 2, 2, 0),
}


def sync():
    if cp is not np:
        cp.cuda.get_current_stream().synchronize()


def measure(fn, warmup, repeat):
    times = []
    for index in range(warmup + repeat):
        sync()
        start = perf_counter_ns()
        fn()
        sync()
        elapsed = (perf_counter_ns() - start) * 1e-6
        if index == 0:
            first = elapsed
        if index >= warmup:
            times.append(elapsed)
    return dict(
        first_ms=first,
        median_ms=median(times),
        p25_ms=float(np.percentile(times, 25)),
        p75_ms=float(np.percentile(times, 75)),
    )


def layer_step(case, batch, dtype, algorithm):
    c, o, h, k, s, p = case
    rng = np.random.default_rng(128)

    def sample(shape):
        return cp.asarray(rng.standard_normal(shape).astype(dtype))

    layer = Conv(c, o, k, s, p, **({"algorithm": algorithm} if algorithm != "auto" else {}))
    layer.params = {name: sample(v.shape) for name, v in layer.params.items()}
    x = sample((batch, c, h, h))
    side = (h + 2 * p - k) // s + 1
    grad = sample((batch, o, side, side))

    def step():
        layer.forward(x)
        layer.backward(grad)

    return step


def model_batch(dataset, batch, tune):
    cp.random.seed(42)
    shape = (1, 28, 28) if dataset == "mnist" else (3, 32, 32)
    x = cp.asarray(np.random.default_rng(42).random((batch, *shape), dtype=np.float32))
    model = build_model(dataset, 0.3, 0.2)
    if tune:
        model.tune_convolutions()
    return model, x


def model_steps(dataset, batch, tune):
    model, x = model_batch(dataset, batch, tune)
    labels = cp.arange(batch) % 10
    loss = CrossEntropy(model)
    opt = Adam(model)

    def step():
        loss(model(x, train=True), labels)
        loss.backward()
        opt.step()

    def evaluate():
        loss(model(x, train=False), labels)

    return step, evaluate


def input_steps(dataset, batch, tune):
    """Compare the same forward and input gradient with or without parameter gradients."""
    model, x = model_batch(dataset, batch, tune)
    g = cp.asarray(np.random.default_rng(13).standard_normal((batch, 10)).astype(np.float32))

    def full():
        model(x, train=False)
        model.backward(g)

    def inputs():
        model(x, train=False)
        model.backward_input(g)

    return full, inputs


def main():
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("--batch", type=int, default=8)
    args.add_argument("--warmup", type=int, default=3)
    args.add_argument("--repeat", type=int, default=15)
    args.add_argument(
        "--dtype", choices=["float32", "float64"], default="float32", help="Isolated layers only"
    )
    args.add_argument(
        "--algorithm",
        choices=["auto", "rows", "columns"],
        default="auto",
        help="Isolated layers only",
    )
    args.add_argument("--scope", choices=["models", "layers", "inputs", "all"], default="all")
    args.add_argument("--tune-conv", action="store_true", help="Time model calibration in first_ms")
    opts = args.parse_args()
    if opts.batch < 1 or opts.warmup < 0 or opts.repeat < 1:
        args.error("Expected positive batch and repeat, nonnegative warmup")
    results = {}
    if opts.scope in ("layers", "all"):
        for key, case in CASES.items():
            results[key] = measure(
                layer_step(case, opts.batch, opts.dtype, opts.algorithm), opts.warmup, opts.repeat
            )
    if opts.scope in ("models", "all"):
        for key in ("mnist", "cifar10"):
            train, evaluate = model_steps(key, opts.batch, opts.tune_conv)
            results[key + "_train"] = measure(train, opts.warmup, opts.repeat)
            results[key + "_eval"] = measure(evaluate, opts.warmup, opts.repeat)
            del train, evaluate
    if opts.scope in ("inputs", "all"):
        for key in ("mnist", "cifar10"):
            full, inputs = input_steps(key, opts.batch, opts.tune_conv)
            results[key + "_full_grad"] = measure(full, opts.warmup, opts.repeat)
            if hasattr(Conv, "backward_input"):
                results[key + "_input_grad"] = measure(inputs, opts.warmup, opts.repeat)
            del full, inputs
    print(
        json.dumps(
            dict(library=cp.__name__, version=cp.__version__, options=vars(opts), results=results),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
