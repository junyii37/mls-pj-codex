from .optimizer import Optimizer


class SGD(Optimizer):
    def __init__(self, model=None, lr=0.01):
        super().__init__(model, lr)

    def step(self):
        for _, param, grad in self._updates():
            param -= self.lr * grad
