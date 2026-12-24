from mynn.backend import cp

from ..layer import Layer


class Pooling(Layer):
    """Non-overlapping max pooling. Ties go to the first maximum in row-major order."""

    def __init__(self, kernel=2, optimizable=False):
        super().__init__()
        if not isinstance(kernel, int) or kernel < 1:
            raise ValueError("kernel must be a positive integer")
        self.init = dict(kernel=kernel, optimizable=optimizable)

    def forward(self, X):
        k = self.init["kernel"]
        n, c, height, width = X.shape
        h, w = height // k, width // k
        if not h or not w:
            raise ValueError("Pooling window exceeds input size")
        blocks = X[:, :, : h * k, : w * k].reshape(n, c, h, k, w, k)
        patches = blocks.transpose(0, 1, 2, 4, 3, 5).reshape(-1, k * k)
        index = patches.argmax(axis=1)
        self.cache = X.shape, index
        return patches[cp.arange(index.size), index].reshape(n, c, h, w)

    def backward(self, grads_in):
        shape, index = self.cache
        k = self.init["kernel"]
        n, c, h, w = grads_in.shape
        patches = cp.zeros((index.size, k * k), dtype=grads_in.dtype)
        patches[cp.arange(index.size), index] = grads_in.reshape(-1)
        blocks = patches.reshape(n, c, h, w, k, k).transpose(0, 1, 2, 4, 3, 5)
        if shape[2:] == (h * k, w * k):
            return blocks.reshape(shape)
        dx = cp.zeros(shape, dtype=grads_in.dtype)
        dx[:, :, : h * k, : w * k] = blocks.reshape(n, c, h * k, w * k)
        return dx
