from mynn.backend import cp

from ..layer import Layer


class Tanh(Layer):
    """Tanh layer，不常用的激活函数"""

    def __init__(self, optimizable=False):
        super().__init__()

        self.init = {
            "optimizable": optimizable  # 默认为不可优化网络层
        }

    def forward(self, X):
        self.cache = cp.tanh(X)
        return self.cache

    def backward(self, grads):
        tanh = self.cache  # 前向传递结果
        self.cache = None
        return (1 - tanh**2) * grads  # Tanh 的导数
