"""NCHW cross-correlation. Forward and backward use the same window coordinates."""

from numbers import Integral

from mynn.backend import cp, sliding_window_view

from .initialization import He
from .layer import Layer


def _pair(value, name, minimum=1):
    pair = (value, value) if isinstance(value, Integral) else value
    if (
        not isinstance(pair, (tuple, list))
        or len(pair) != 2
        or not all(isinstance(i, Integral) and i >= minimum for i in pair)
    ):
        raise ValueError(f"{name} must be an integer or pair >= {minimum}")
    return tuple(map(int, pair))


def zero_pad(inputs, padding=0):
    ph, pw = _pair(padding, "padding", 0)
    if not ph and not pw:
        return inputs
    return cp.pad(inputs, ((0, 0), (0, 0), (ph, ph), (pw, pw)))


def dilate(inputs, stride=1):
    """Insert zeros between samples (legacy helper, distinct from kernel dilation)."""
    sh, sw = _pair(stride, "stride")
    n, c, h, w = inputs.shape
    out = cp.zeros((n, c, (h - 1) * sh + 1, (w - 1) * sw + 1), dtype=inputs.dtype)
    out[:, :, ::sh, ::sw] = inputs
    return out


def sliding(inputs, kernel, stride=1, dilation=1):
    """View of all input patches, indexed by (n, c, i, j, u, v)."""
    kh, kw = _pair(kernel, "kernel")
    sh, sw = _pair(stride, "stride")
    dh, dw = _pair(dilation, "dilation")
    span = ((kh - 1) * dh + 1, (kw - 1) * dw + 1)
    if any(k > size for k, size in zip(span, inputs.shape[-2:])):
        raise ValueError("Effective kernel is larger than the padded input")
    windows = sliding_window_view(inputs, span, axis=(2, 3))
    return windows[:, :, ::sh, ::sw, ::dh, ::dw]


class Conv(Layer):
    """卷积层。kernel、stride、padding 和 dilation 均可分别指定高和宽。"""

    def __init__(
        self,
        in_channel,
        out_channel,
        kernel=3,
        stride=1,
        padding=1,
        initialize_method=He,
        weight_decay=0,
        optimizable=True,
        dilation=1,
    ):
        super().__init__()
        self.init = dict(
            in_channel=in_channel,
            out_channel=out_channel,
            kernel=kernel,
            stride=stride,
            padding=padding,
            initialize_method=initialize_method,
            weight_decay=weight_decay,
            optimizable=optimizable,
            dilation=dilation,
        )
        self.kernel = _pair(kernel, "kernel")
        self.stride = _pair(stride, "stride")
        self.padding = _pair(padding, "padding", 0)
        self.dilation = _pair(dilation, "dilation")
        self.params = {
            "W": initialize_method(size=(out_channel, in_channel, *self.kernel)),
            "b": initialize_method(size=(out_channel,)),
        }

    def _patches(self, x):
        # (N, Hout, Wout, C, Kh, Kw)，每个输出位置对应矩阵的一行。
        return sliding(x, self.kernel, self.stride, self.dilation).transpose(0, 2, 3, 1, 4, 5)

    def forward(self, X):
        W = self.params["W"]
        if X.ndim != 4 or X.shape[1] != W.shape[1]:
            raise ValueError(f"Expected NCHW with {W.shape[1]} channels, got {X.shape}")
        self.cache = zero_pad(X, self.padding)
        patches = self._patches(self.cache)
        n, h, w = patches.shape[:3]
        weights = W.reshape(W.shape[0], -1)
        y = patches.reshape(n * h * w, -1) @ weights.T + self.params["b"]
        return y.reshape(n, h, w, -1).transpose(0, 3, 1, 2)

    def backward(self, grads):
        X, W = self.cache, self.params["W"]
        patches = self._patches(X)
        n, h, w, _, kh, kw = patches.shape
        if grads.shape != (n, W.shape[0], h, w):
            raise ValueError(f"Expected gradient {(n, W.shape[0], h, w)}, got {grads.shape}")
        # Y = P @ W.T + b。重建 P，避免在层间长期缓存展开后的大矩阵。
        g = grads.transpose(0, 2, 3, 1).reshape(n * h * w, -1)
        self.grads["b"] = g.sum(axis=0)
        self.grads["W"] = (g.T @ patches.reshape(n * h * w, -1)).reshape(W.shape)
        dp = (g @ W.reshape(W.shape[0], -1)).reshape(patches.shape)

        # 前向从 (i*sh + u*dh, j*sw + v*dw) 取值，反向就往原位置累加。
        # 窗口未覆盖的行列保留零梯度，重叠部分累加所有贡献。
        sh, sw = self.stride
        dh, dw = self.dilation
        dx = cp.zeros(X.shape, dtype=dp.dtype)
        for u in range(kh):
            for v in range(kw):
                i, j = u * dh, v * dw
                dx[:, :, i : i + h * sh : sh, j : j + w * sw : sw] += dp[..., u, v].transpose(
                    0, 3, 1, 2
                )

        ph, pw = self.padding
        return dx[:, :, ph : X.shape[2] - ph, pw : X.shape[3] - pw]
