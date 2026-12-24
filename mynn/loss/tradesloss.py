from mynn.backend import cp

from .crossentropy import accuracy, cross_entropy, cross_entropy_grad, log_softmax


class TRADESLoss:
    """CE(clean, y) + beta * KL(clean || adversarial), with both paths differentiable."""

    def __init__(self, model, beta=6.0):
        self.model = model
        self.beta = beta

    def __call__(self, logits_clean, logits_adv, y):
        return self.forward(logits_clean, logits_adv, y)

    def forward(self, logits_clean, logits_adv, y):
        logp, logq = log_softmax(logits_clean), log_softmax(logits_adv)
        p, q = cp.exp(logp), cp.exp(logq)
        ratio = logp - logq
        kl = (p * ratio).sum(axis=1, keepdims=True)
        self.cache = p, q, ratio, kl, y
        return cross_entropy(logp, y) + self.beta * kl.mean(), accuracy(p, y)

    def backward(self):
        p, q, ratio, kl, y = self.cache
        # Softmax 的雅可比会消去对 log(p) 求导产生的常数项。
        clean = cross_entropy_grad(p, y) + (self.beta / len(y)) * p * (ratio - kl)
        adv = (self.beta / len(y)) * (q - p)
        grad = cp.concatenate([clean, adv], axis=0)
        if self.model is not None:
            return self.model.backward(grad)
        return grad
