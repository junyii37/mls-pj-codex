from mynn.backend import cp

from ..layer import Layer


class ReLU(Layer):
    """Rectified Linear Unit layer，常用的激活函数"""

    def __init__(self, optimizable=False):
        super().__init__()

        self.init = {
            "optimizable": optimizable  # 默认为不可优化网络层
        }

    def forward(self, X):
        self.cache = X > 0
        return cp.maximum(0, X)

    def backward(self, grads):
        mask = self.cache
        self.cache = None
        return mask * grads
