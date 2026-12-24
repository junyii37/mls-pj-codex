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
        *,
        algorithm="auto",
        cache_bytes=16 << 20,
        tile_bytes=32 << 20,
    ):
        super().__init__()
        if algorithm not in ("auto", "columns", "rows"):
            raise ValueError("algorithm must be auto, columns or rows")
        if not isinstance(cache_bytes, Integral) or cache_bytes < 0:
            raise ValueError("cache_bytes must be a nonnegative integer")
        if not isinstance(tile_bytes, Integral) or tile_bytes < 1:
            raise ValueError("tile_bytes must be a positive integer")
        self.training = True
        self.autotune = False
        self._plans = {}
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
            algorithm=algorithm,
            cache_bytes=int(cache_bytes),
            tile_bytes=int(tile_bytes),
        )
        self.kernel = _pair(kernel, "kernel")
        self.stride = _pair(stride, "stride")
        self.padding = _pair(padding, "padding", 0)
        self.dilation = _pair(dilation, "dilation")
        self.params = {
            "W": initialize_method(size=(out_channel, in_channel, *self.kernel)),
            "b": initialize_method(size=(out_channel,)),
        }

    def set_training(self, train):
        # Evaluation may still request dX. Keep the input view, not an expanded matrix.
        self.training = train

    def _use_rows(self, X, shape):
        algorithm = self.init["algorithm"]
        if algorithm != "auto":
            return algorithm == "rows"
        # Favor stacking planes on wide maps, patch rows when channels dominate.
        # This is a shape heuristic, independent of the machine and batch order.
        _, channels, h, w, _, _ = shape
        default = (
            self.stride != self.kernel
            and channels >= 8
            and (self.stride != (1, 1) or channels > h + w)
        )
        if not self.autotune:
            return default
        # Tune the first full batch per mode. Don't benchmark a short last batch.
        from ._conv_tuning import select_rows

        key = (X.shape, X.dtype, self.params["W"].dtype)
        if self.training not in self._plans:
            self._plans[self.training] = key, select_rows(self, X, default)
        saved_key, rows = self._plans[self.training]
        return rows if saved_key == key else default

    def _windows(self, X):
        if self.kernel == (1, 1):
            sh, sw = self.stride
            return X[:, :, ::sh, ::sw, None, None]
        return sliding(X, self.kernel, self.stride, self.dilation)

    def _tiles(self, shape, itemsize):
        """Partition by batch, then by output height. One output row is indivisible."""
        n, c, h, w, kh, kw = shape
        row_bytes = c * w * kh * kw * itemsize
        rows = max(1, self.init["tile_bytes"] // row_bytes)
        batch = max(1, rows // h)
        for b in range(0, n, batch):
            for r in range(0, h, rows):
                yield slice(b, b + batch), slice(r, r + rows)

    @staticmethod
    def _pack(windows, rows):
        n, c, h, w, kh, kw = windows.shape
        if rows:
            return windows.transpose(0, 2, 3, 4, 5, 1).reshape(n * h * w, kh * kw * c)
        return windows.transpose(1, 4, 5, 0, 2, 3).reshape(c * kh * kw, n * h * w)

    def _weights(self, rows):
        W = self.params["W"]
        if rows:
            W = W.transpose(0, 2, 3, 1)
        return W.reshape(W.shape[0], -1)

    def forward(self, X):
        W, b = self.params["W"], self.params["b"]
        if X.ndim != 4 or X.shape[1] != W.shape[1] or not all(X.shape):
            raise ValueError(f"Expected NCHW with {W.shape[1]} channels, got {X.shape}")
        self.cache = None
        padded = zero_pad(X, self.padding)
        windows = self._windows(padded)
        n, _, h, w, _, _ = windows.shape
        rows = self._use_rows(X, windows.shape)
        weights = self._weights(rows)
        single = windows.nbytes <= self.init["tile_bytes"]
        saved = None
        if not single:
            y = cp.empty((n, len(b), h, w), dtype=cp.result_type(X, W, b))
        for batch, height in self._tiles(windows.shape, X.itemsize):
            block = windows[batch, :, height]
            P = self._pack(block, rows)
            count, _, size = block.shape[:3]
            if rows:
                out = (P @ weights.T + b).reshape(count, size, w, -1).transpose(0, 3, 1, 2)
            else:
                out = (weights @ P + b[:, None]).reshape(-1, count, size, w).transpose(1, 0, 2, 3)
            if single:
                y = out
                if self.training and windows.nbytes <= self.init["cache_bytes"]:
                    saved = P
            else:
                y[batch, :, height] = out
                del out, P

        # Cache only one representation. Large matrices are recomputed tile by tile.
        self.cache = (
            padded.shape,
            windows.shape,
            rows,
            saved,
            windows if saved is None else None,
        )
        return y

    def backward_input(self, grads):
        return self.backward(grads, parameters=False)

    def backward(self, grads, *, parameters=True):
        input_shape, shape, rows, saved, windows = self.cache
        n, c, h, w, kh, kw = shape
        weights = self._weights(rows)
        expected = (n, weights.shape[0], h, w)
        if grads.shape != expected:
            raise ValueError(f"Expected gradient {expected}, got {grads.shape}")
        if parameters:
            self.grads["b"] = grads.sum(axis=(0, 2, 3))
        dtype = cp.result_type(grads, weights)
        # A cached matrix is a single tile. Otherwise limit both P and dP.
        itemsize = saved.itemsize if saved is not None else max(windows.itemsize, dtype.itemsize)
        tiled = n * c * h * w * kh * kw * itemsize > self.init["tile_bytes"]
        exact = (
            not tiled
            and self.stride == self.kernel
            and self.dilation == (1, 1)
            and input_shape[2:] == (h * kh, w * kw)
        )
        if not exact:
            base_shape = (n, *input_shape[2:], c) if rows else input_shape
            dx = cp.zeros(base_shape, dtype=dtype)
            if rows:
                dx = dx.transpose(0, 3, 1, 2)
        dw = None
        for batch, height in self._tiles(shape, itemsize):
            g = grads[batch, :, height]
            count, out, size, _ = g.shape
            if rows:
                G = g.transpose(0, 2, 3, 1).reshape(-1, out)
            else:
                G = g.transpose(1, 0, 2, 3).reshape(out, -1)
            # dX depends only on W and G. Avoid even unpacking the input for dX alone.
            if parameters:
                P = saved if saved is not None else self._pack(windows[batch, :, height], rows)
                partial = G.T @ P if rows else G @ P.T
                del P
                if dw is None:
                    dw = partial
                else:
                    dw += partial
            if rows:
                dp = (G @ weights).reshape(count, size, w, kh, kw, c).transpose(0, 5, 1, 2, 3, 4)
            else:
                dp = (weights.T @ G).reshape(c, kh, kw, count, size, w).transpose(3, 0, 4, 5, 1, 2)

            if exact:
                # Non-overlapping windows partition X. Invert that permutation directly.
                dx = dp.transpose(0, 1, 2, 4, 3, 5).reshape(input_shape)
            else:
                self._fold(dx[batch], dp, height.start)
            del dp

        if parameters:
            if rows:
                dw = dw.reshape(-1, kh, kw, c).transpose(0, 3, 1, 2)
            self.grads["W"] = dw.reshape(self.params["W"].shape)
        ph, pw = self.padding
        return dx[:, :, ph : input_shape[2] - ph, pw : input_shape[3] - pw]

    def _fold(self, dx, dp, first_row):
        # 原窗口取值的位置就是梯度累加的位置。相邻分块的覆盖区域也可能重叠。
        sh, sw = self.stride
        dh, dw = self.dilation
        h, w, kh, kw = dp.shape[2:]
        for u in range(kh):
            i = first_row * sh + u * dh
            for v in range(kw):
                j = v * dw
                dx[:, :, i : i + h * sh : sh, j : j + w * sw : sw] += dp[..., u, v]
