from .optimizer import Optimizer


class MomentGD(Optimizer):
    def __init__(self, model=None, lr=0.01, mu=0.9):
        super().__init__(model, lr)
        self.mu = mu
        self.velocities = {}

    def step(self):
        for key, param, grad in self._updates():
            velocity = self.mu * self.velocities.get(key, 0) + grad
            self.velocities[key] = velocity
            param -= self.lr * velocity
