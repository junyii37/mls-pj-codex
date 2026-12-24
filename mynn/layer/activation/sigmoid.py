from mynn.backend import cp

from ..layer import Layer


class Sigmoid(Layer):
    """Sigmoid layer，用于处理二分类问题"""

    def __init__(self, optimizable=False):
        super().__init__()

        self.init = {
            "optimizable": optimizable  # 默认为不可优化网络层
        }

    def forward(self, X):
        z = cp.exp(-cp.abs(X))
        self.cache = cp.where(X >= 0, 1 / (1 + z), z / (1 + z))
        return self.cache

    def backward(self, grads):
        sigmoid = self.cache  # 前向传递结果
        self.cache = None
        return sigmoid * (1 - sigmoid) * grads  # Sigmoid 的导数
