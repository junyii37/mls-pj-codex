"""Compare the actual layer (including all three gradients) with an independent oracle."""

from itertools import product

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from mynn.backend import asnumpy, cp
from mynn.layer import Conv


def check_conv(shape, kernel, stride, padding, dilation=1):
    rng = np.random.default_rng(421)
    conv = Conv(2, 3, kernel, stride, padding, dilation=dilation)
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
def test_conv_grid(shape, k, s, p):
    check_conv(shape, k, s, p)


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
