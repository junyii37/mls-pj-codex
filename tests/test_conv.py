"""Compare the actual layer (including all three gradients) with an independent oracle."""

from itertools import product

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from mynn.backend import asnumpy, cp
from mynn.layer import Conv


def check_conv(shape, kernel, stride, padding, dilation=1, **options):
    rng = np.random.default_rng(421)
    conv = Conv(2, 3, kernel, stride, padding, dilation=dilation, **options)
    x, w, b = [
        torch.tensor(rng.normal(size=size), requires_grad=True)
        for size in [(2, 2, *shape), (3, 2, *conv.kernel), (3,)]
    ]
    y = F.conv2d(x, w, b, stride, padding, dilation)
    g = rng.normal(size=tuple(y.shape))
    y.backward(torch.from_numpy(g))
    conv.set_params(dict(W=w.detach().numpy(), b=b.detach().numpy()))
    actual = conv(cp.asarray(x.detach().numpy()))
    dx = conv.backward(cp.asarray(g))
    for value, reference in [
        (actual, y),
        (dx, x.grad),
        (conv.grads["W"], w.grad),
        (conv.grads["b"], b.grad),
    ]:
        np.testing.assert_allclose(asnumpy(value), reference.detach().numpy(), atol=1e-9, rtol=1e-9)


@pytest.mark.parametrize("shape", [(5, 5), (6, 6), (7, 7), (8, 8), (5, 7), (8, 6), (6, 7), (8, 5)])
@pytest.mark.parametrize("k,s,p", list(product(range(1, 6), range(1, 5), range(3))))
@pytest.mark.parametrize("algorithm", ["auto", "rows", "columns"])
def test_conv_grid(shape, k, s, p, algorithm):
    check_conv(shape, k, s, p, algorithm=algorithm)


@pytest.mark.parametrize(
    "shape,k,s,p,d",
    [
        ((32, 32), 3, 2, 1, 1),
        ((31, 31), 3, 2, 1, 1),
        ((32, 32), 4, 2, 1, 1),
        ((7, 11), (3, 2), (2, 3), (1, 0), (2, 3)),
        ((6, 7), 2, 3, (0, 1), 2),
        ((4, 9), (1, 3), (3, 2), (0, 2), (1, 2)),
    ],
)
def test_conv_boundaries(shape, k, s, p, d):
    check_conv(shape, k, s, p, d)


def test_unused_pixels_and_overlaps():
    conv = Conv(1, 1, 3, 2, 0)
    conv.params["W"].fill(1)
    y = conv(cp.ones((1, 1, 6, 6), dtype=cp.float32))
    dx = conv.backward(cp.ones_like(y))
    assert dx.dtype == cp.float32
    counts = [1, 1, 2, 1, 1, 0]
    np.testing.assert_array_equal(asnumpy(dx[0, 0]), np.outer(counts, counts))


@pytest.mark.parametrize(
    "options", [dict(kernel=0), dict(stride=-1), dict(padding=(0, -1)), dict(dilation=0)]
)
def test_invalid_conv(options):
    with pytest.raises(ValueError):
        Conv(1, 1, **options)


@pytest.mark.parametrize("algorithm", ["columns", "rows"])
@pytest.mark.parametrize("tile_bytes", [1, 1536, 7000, 1 << 28])
@pytest.mark.parametrize("cache_bytes", [0, 1 << 28])
def test_recompute_and_overlapping_tiles(algorithm, tile_bytes, cache_bytes):
    # Even when tiles have disjoint outputs, their input gradients can overlap.
    options = dict(algorithm=algorithm, cache_bytes=cache_bytes, tile_bytes=tile_bytes)
    check_conv((9, 13), (3, 2), (1, 2), (2, 1), (2, 3), **options)
    check_conv((8, 9), (2, 3), (2, 3), (0, 0), **options)
    check_conv((7, 10), 1, (2, 3), (0, 2), **options)


@pytest.mark.parametrize("algorithm", ["auto", "columns", "rows"])
@pytest.mark.parametrize("train", [True, False])
def test_noncontiguous_float32_and_short_batch(algorithm, train):
    rng = np.random.default_rng(906)
    op = Conv(12, 7, (3, 2), (2, 1), (2, 1), dilation=(2, 1), algorithm=algorithm)
    op.set_training(train)
    for n in (5, 1):
        # Use noncontiguous inputs and upstream gradients on both backends.
        x = cp.asarray(rng.normal(size=(n, 12, 8, 22)).astype("f"))[:, :, :, ::2]
        y = op(x)
        g = cp.asarray(rng.normal(size=(*y.shape, 2)).astype("f"))[..., 0]
        dx = op.backward(g)
        args = [
            torch.tensor(asnumpy(v), requires_grad=True)
            for v in (x, op.params["W"], op.params["b"])
        ]
        expected = F.conv2d(*args, stride=(2, 1), padding=(2, 1), dilation=(2, 1))
        expected.backward(torch.tensor(asnumpy(g)))
        for actual, reference in zip(
            (y, dx, op.grads["W"], op.grads["b"]), [expected] + [a.grad for a in args]
        ):
            assert actual.dtype == cp.float32
            np.testing.assert_allclose(
                asnumpy(actual), reference.detach().numpy(), atol=5e-5, rtol=1e-4
            )


def test_cache_limits_and_reuse(monkeypatch):
    op = Conv(2, 3, 3, cache_bytes=2000, tile_bytes=1200)
    pack = op._pack
    observed = []

    def log_pack(windows, rows):
        observed.append(windows.nbytes)
        return pack(windows, rows)

    monkeypatch.setattr(op, "_pack", log_pack)

    def step(n):
        observed.clear()
        x = cp.ones((n, 2, 4, 4), dtype=cp.float32)
        op.backward(cp.ones_like(op(x)))
        return len(observed)

    assert step(1) == 1
    assert step(5) == 10
    assert max(observed) <= 1200
    op.set_training(False)
    assert step(1) == 2


def test_calibration_does_not_touch_live_gradients_or_checkpoint(tmp_path, monkeypatch):
    from mynn import Model
    from mynn.layer import _conv_tuning

    c = Conv(3, 5, 3)
    model = Model([c])
    x = cp.arange(2 * 3 * 6 * 7, dtype=cp.float64).reshape(2, 3, 6, 7) / 100
    y = model(x)
    dx = model.backward(cp.ones_like(y))
    saved_grad = c.grads["W"]
    saved_param = c.params["W"].copy()
    # Simulate a consistently faster row formulation. Timings exclude the warmup.
    clock = iter(i * 100 + d for i in range(12) for d in (0, 10 if (i // 2 + i % 2) % 2 else 20))
    monkeypatch.setattr(_conv_tuning, "perf_counter_ns", lambda: next(clock))
    model.tune_convolutions()
    np.testing.assert_allclose(asnumpy(model(x)), asnumpy(y), atol=1e-9)
    assert c.grads["W"] is saved_grad and c._plans[True][1]
    np.testing.assert_array_equal(asnumpy(c.params["W"]), asnumpy(saved_param))
    np.testing.assert_allclose(asnumpy(model.backward(cp.ones_like(y))), asnumpy(dx), atol=1e-9)
    # No more timer calls for this mode, even on the irregular last batch.
    model(x)
    model(x[:1])
    model.save_model(tmp_path / "layer.pickle")
    loaded = Model().load_model(tmp_path / "layer.pickle")
    assert not loaded.layers[0].autotune and not loaded.layers[0]._plans
    model.tune_convolutions(False)
    assert not c._plans


@pytest.mark.parametrize(
    "options", [dict(tile_bytes=0), dict(cache_bytes=-1), dict(algorithm="unknown")]
)
def test_invalid_plan(options):
    with pytest.raises(ValueError):
        Conv(2, 3, **options)


@pytest.mark.parametrize("algorithm", ["rows", "columns"])
def test_input_only_skips_packing_during_backward(algorithm, monkeypatch):
    layer = Conv(2, 3, (3, 2), (1, 2), (2, 1), dilation=(2, 3), algorithm=algorithm, tile_bytes=1)
    layer.set_training(False)
    x = cp.random.randn(3, 2, 9, 13)
    g = cp.random.randn(*layer(x).shape)
    expected = layer.backward(g)
    layer(x)
    monkeypatch.setattr(layer, "_pack", lambda *_: pytest.fail("unneeded input expansion"))
    np.testing.assert_allclose(asnumpy(layer.backward_input(g)), asnumpy(expected), atol=1e-9)
