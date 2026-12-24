from mynn.backend import cp


class Layer:
    """基类，统一神经网络层的形式"""

    def __init__(self):
        # 可更新参数
        self.params = {}
        # 可优化参数
        self.init = {}
        # 参数梯度
        self.grads = {}

    def __call__(self, X):
        return self.forward(X)

    def forward(self, X):
        raise NotImplementedError

    def backward(self, grads):
        raise NotImplementedError

    def clear_grad(self):
        self.grads = dict.fromkeys(self.params)

    def set_params(self, params):
        if self.params.keys() != params.keys():
            raise ValueError(f"Unexpected parameters for {type(self).__name__}")
        for name, value in params.items():
            if self.params[name].shape != value.shape:
                raise ValueError(f"Invalid shape for {name}: {value.shape}")
            self.params[name] = cp.array(value)
