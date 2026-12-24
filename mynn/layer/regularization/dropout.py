from mynn.backend import cp

from ..layer import Layer


class Dropout(Layer):
    """Dropout layer，放置于全连接之前，在训练时随机禁用部分神经元，从而防止过拟合"""

    def __init__(self, rate, train=True, optimizable=False):
        super().__init__()
        if not 0 <= rate < 1:
            raise ValueError("Dropout rate must be in [0, 1)")

        self.init = {
            "rate": rate,  # 丢失率
            "train": train,  # 判断是否在训练
            "optimizable": optimizable,  # 默认为不可优化网络层
        }

    def forward(self, X):
        train = self.init["train"]
        if train:
            # 生成掩码 mask
            mask = cp.random.rand(*X.shape) >= self.init["rate"]
            self.cache = mask
            return X * mask / (1.0 - self.init["rate"])  # 保持期望输出不变
        else:
            self.cache = None
            return X

    def backward(self, grad):
        if self.cache is None:
            return grad
        mask = self.cache
        return grad * mask / (1.0 - self.init["rate"])

    def set_training(self, train):
        self.init["train"] = train
