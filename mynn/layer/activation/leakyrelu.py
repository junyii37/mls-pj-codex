from mynn.backend import cp

from ..layer import Layer


class LeakyReLU(Layer):
    """Leaky Rectified Linear Unit layer，解决传统 ReLU 的神经元死亡问题"""

    def __init__(self, alpha=0.01, optimizable=False):
        super().__init__()

        self.init = {
            "alpha": alpha,  # 设置负区域的斜率
            "optimizable": optimizable,  # 默认为不可优化网络层
        }

    def forward(self, X):
        self.cache = X > 0
        return cp.where(self.cache, X, self.init["alpha"] * X)

    def backward(self, grads):
        return cp.where(self.cache, grads, self.init["alpha"] * grads)  # LeakyReLU 的导数
