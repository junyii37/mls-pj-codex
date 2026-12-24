from math import prod

from mynn.backend import cp

from ..layer import Layer


class BN(Layer):
    """批归一化层"""

    def __init__(
        self,
        normalized_dims,
        param_shape,
        epsilon=1e-5,
        optimizable=True,
        weight_decay=0.0,
        momentum=0.9,
        train=True,
    ):
        super().__init__()
        normalized_dims = (
            (normalized_dims,) if isinstance(normalized_dims, int) else tuple(normalized_dims)
        )
        if not 0 <= momentum <= 1 or epsilon <= 0:
            raise ValueError("Invalid BatchNorm momentum or epsilon")
        # 初始化参数
        self.init = {
            "normalized_dims": normalized_dims,
            "param_shape": param_shape,
            "epsilon": epsilon,
            "optimizable": optimizable,
            "weight_decay": weight_decay,
            "momentum": momentum,
            "train": train,
        }
        # 可学习的缩放和平移参数
        self.params = {}
        if optimizable:
            self.params["gamma"] = cp.ones(param_shape, dtype=cp.float32)
            self.params["beta"] = cp.zeros(param_shape, dtype=cp.float32)
        # 训练过程中累积的均值和方差，用于测试时归一化
        self.running_mean = cp.zeros(param_shape, dtype=cp.float32)
        self.running_var = cp.ones(param_shape, dtype=cp.float32)

    def forward(self, X):
        """
        如果处于训练模式：
          - 计算当前 batch 的均值 mu 和方差 var
          - 更新 running_mean/ running_var
        否则：
          - 测试时使用 running 统计量
        然后：
          - 对输入做标准化
          - 按照 gamma 和 beta 生成输出
        """
        dims = self.init["normalized_dims"]
        eps = self.init["epsilon"]
        mom = self.init["momentum"]
        train = self.init["train"]

        dims = tuple(d if d >= 0 else d + X.ndim for d in dims)
        broadcast = tuple(1 if d in dims else size for d, size in enumerate(X.shape))
        if self.running_mean.size != prod(broadcast):
            raise ValueError(f"BN parameter shape is incompatible with {X.shape} and axes {dims}")
        if train:
            # 计算 batch 统计量
            mu = cp.mean(X, axis=dims, keepdims=True)
            var = cp.var(X, axis=dims, keepdims=True)
            # 更新移动平均
            self.running_mean = mom * self.running_mean + (1 - mom) * mu.reshape(
                self.running_mean.shape
            )
            count = prod(X.shape[d] for d in dims)
            # Batch normalization uses population variance, running state uses sample variance.
            sample_var = var * (count / (count - 1)) if count > 1 else var
            self.running_var = mom * self.running_var + (1 - mom) * sample_var.reshape(
                self.running_var.shape
            )
        else:
            # 直接使用累积值
            mu, var = self.running_mean.reshape(broadcast), self.running_var.reshape(broadcast)

        # 标准化：移除均值，再除以标准差
        inv_std = 1.0 / cp.sqrt(var + eps)
        X_norm = (X - mu) * inv_std
        # 缓存用于反向
        self.cache = (X_norm, inv_std, X.shape, dims, train)

        # 应用缩放和平移
        if self.init["optimizable"]:
            return self.params["gamma"].reshape(broadcast) * X_norm + self.params["beta"].reshape(
                broadcast
            )
        return X_norm

    def backward(self, grad):
        """
        计算 gamma、beta、和输入 X 的梯度：
          - gamma 梯度: grad * X_norm
          - beta  梯度: grad
          - X 梯度: 根据链式法则处理归一化部分
        """
        X_norm, inv_std, shape, dims, training = self.cache
        M = prod(shape[d] for d in dims)

        if self.init["optimizable"]:
            # 参数梯度
            self.grads["gamma"] = cp.sum(grad * X_norm, axis=dims).reshape(
                self.params["gamma"].shape
            )
            self.grads["beta"] = cp.sum(grad, axis=dims).reshape(self.params["beta"].shape)
            grad_norm = grad * self.params["gamma"].reshape(inv_std.shape)
        else:
            grad_norm = grad

        if not training:
            return grad_norm * inv_std
        # 输入梯度: 平衡减去均值和规范化项
        dY = cp.sum(grad_norm, axis=dims, keepdims=True)
        dYX = cp.sum(grad_norm * X_norm, axis=dims, keepdims=True)
        dX = (grad_norm - dY / M - X_norm * dYX / M) * inv_std
        return dX

    def set_training(self, train: bool):
        """切换训练/测试模式"""
        self.init["train"] = train
