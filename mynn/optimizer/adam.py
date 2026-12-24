from math import sqrt

from mynn.backend import cp

from .optimizer import Optimizer


class Adam(Optimizer):
    """Adam with the project's original decoupled weight decay (AdamW)."""

    def __init__(self, model=None, lr=0.001, beta1=0.9, beta2=0.999, eps=1e-8):
        super().__init__(model, lr)
        self.beta1, self.beta2, self.eps = beta1, beta2, eps
        self.state = {}

    def step(self):
        for key, param, grad in self._updates():
            if key not in self.state:
                self.state[key] = 0, cp.zeros_like(param), cp.zeros_like(param)
            t, m, v = self.state[key]
            t += 1
            m *= self.beta1
            m += (1 - self.beta1) * grad
            v *= self.beta2
            v += (1 - self.beta2) * grad**2
            self.state[key] = t, m, v
            # Move scalar bias corrections outside the elementwise operations.
            correction = sqrt(1 - self.beta2**t)
            step = self.lr * correction / (1 - self.beta1**t)
            param -= step * m / (cp.sqrt(v) + self.eps * correction)
