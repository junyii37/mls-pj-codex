from mynn.backend import cp


def log_softmax(x):
    shifted = x - x.max(axis=1, keepdims=True)
    return shifted - cp.log(cp.exp(shifted).sum(axis=1, keepdims=True))


def softmax(X):
    return cp.exp(log_softmax(X))


def accuracy(Y_pred, Y):
    labels = Y.argmax(axis=1) if Y.ndim == 2 else Y
    return (Y_pred.argmax(axis=1) == labels).mean()


def cross_entropy(logp, y):
    if y.ndim == 2:
        return -(y * logp).sum(axis=1).mean()
    return -logp[cp.arange(len(y)), y].mean()


def cross_entropy_grad(p, y):
    if y.ndim == 2:
        return (p - y) / len(y)
    grad = p.copy()
    grad[cp.arange(len(y)), y] -= 1
    return grad / len(y)


class CrossEntropy:
    """Mean cross-entropy for logits and class indices or one-hot labels."""

    def __init__(self, model=None):
        self.model = model

    def __call__(self, X, Y):
        return self.forward(X, Y)

    def forward(self, X, Y):
        if X.ndim != 2 or Y.shape not in ((len(X),), X.shape):
            raise ValueError("Expected logits (N, C) and labels (N,) or (N, C)")
        logp = log_softmax(X)
        self.cache = cp.exp(logp), Y
        return cross_entropy(logp, Y), accuracy(X, Y)

    def logits_gradient(self):
        return cross_entropy_grad(*self.cache)

    def backward(self):
        grad = self.logits_gradient()
        if self.model is not None:
            return self.model.backward(grad)
        return grad
