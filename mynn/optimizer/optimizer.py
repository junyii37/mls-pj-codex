class Optimizer:
    """Visit each trainable parameter once, including residual projections."""

    def __init__(self, model, lr):
        self.model = model
        self.lr = lr

    def _updates(self):
        for layer in self.model.leaf_layers(trainable_only=True):
            for name, param in layer.params.items():
                grad = layer.grads.get(name)
                if grad is None:
                    continue
                decay = layer.init.get("weight_decay", 0)
                if decay:
                    param *= 1 - self.lr * decay
                yield (layer, name), param, grad

    def step(self):
        raise NotImplementedError
