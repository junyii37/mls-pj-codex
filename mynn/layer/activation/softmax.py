from mynn.backend import cp

from ..layer import Layer


class Softmax(Layer):
    """沿类别维度计算 Softmax"""

    def __init__(self, optimizable=False):
        super().__init__()

        self.init = {
            "optimizable": optimizable  # 默认为不可优化网络层
        }

    def forward(self, X):
        exp_values = cp.exp(X - cp.max(X, axis=1, keepdims=True))  # 防止溢出
        self.cache = exp_values / cp.sum(exp_values, axis=1, keepdims=True)
        return self.cache

    def backward(self, grads):
        # Jacobian-vector product, without materializing a C x C matrix.
        p = self.cache
        return p * (grads - (p * grads).sum(axis=1, keepdims=True))
