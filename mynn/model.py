import pickle
import warnings
from pathlib import Path

import mynn.layer as nn

from .backend import asnumpy, cp


def name_to_layer(name):
    classes = (
        nn.Linear,
        nn.Conv,
        nn.LeakyReLU,
        nn.ReLU,
        nn.Sigmoid,
        nn.Tanh,
        nn.Softmax,
        nn.BN,
        nn.Dropout,
        nn.Flatten,
        nn.Pooling,
        nn.BasicBlock,
    )
    mapping = {cls.__name__: cls for cls in classes}
    if name not in mapping:
        raise ValueError(f"Unknown layer name: {name}")
    return mapping[name]


def _params(layer):
    if layer is None:
        return None
    if isinstance(layer, nn.BasicBlock):
        return [_params(child) for child in layer.children()]
    return {key: asnumpy(value) for key, value in layer.params.items()}


class Model:
    """Sequential model with explicit backward and per-call train/eval mode."""

    def __init__(self, layers=None):
        self.layers = list(layers) if layers is not None else []

    def __call__(self, X, train=True):
        return self.forward(X, train=train)

    def forward(self, X, train=True):
        for layer in self.layers:
            if hasattr(layer, "set_training"):
                layer.set_training(train)
            X = layer.forward(X)
        return X

    def backward(self, grads):
        for layer in reversed(self.layers):
            grads = layer.backward(grads)
        self.grad_input = grads
        return grads

    def backward_input(self, grads):
        """Compute dX only. Built-in layers leave existing parameter gradients intact."""
        for layer in reversed(self.layers):
            grads = getattr(layer, "backward_input", layer.backward)(grads)
        self.grad_input = grads
        return grads

    def leaf_layers(self, *, trainable_only=False):
        for parent in self.layers:
            if trainable_only and not parent.init["optimizable"]:
                continue
            children = parent.children() if isinstance(parent, nn.BasicBlock) else (parent,)
            for child in children:
                if child is not None and (not trainable_only or child.init["optimizable"]):
                    yield child

    def tune_convolutions(self, enabled=True):
        """Calibrate on the next training and evaluation batches. Never serialize timings."""
        for layer in self.leaf_layers():
            if isinstance(layer, nn.Conv):
                layer.autotune = enabled
                layer._plans.clear()

    def _batch_norms(self):
        return [layer for layer in self.leaf_layers() if isinstance(layer, nn.BN)]

    def recalibrate_bn(self, batches):
        """Refresh missing running state from training minibatches, with dropout disabled."""
        norms = self._batch_norms()
        if not norms:
            return
        momenta = [bn.init["momentum"] for bn in norms]
        seen = 0
        try:
            for x, _ in batches:
                for bn in norms:
                    # The first minibatch replaces stale statistics entirely.
                    bn.init["momentum"] = seen / (seen + len(x))
                for layer in self.layers:
                    if hasattr(layer, "set_training"):
                        layer.set_training(not isinstance(layer, nn.Dropout))
                    x = layer.forward(x)
                seen += len(x)
            if not seen:
                raise ValueError("Recalibration requires training examples")
        finally:
            for bn, momentum in zip(norms, momenta):
                bn.init["momentum"] = momentum
            for layer in self.layers:
                if hasattr(layer, "set_training"):
                    layer.set_training(False)

    def save_model(self, file_path):
        """Store NumPy arrays so CPU and GPU checkpoints are interchangeable."""
        path = Path(file_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        info = {
            "layers": [type(layer).__name__ for layer in self.layers],
            "init": [layer.init for layer in self.layers],
            "params": [_params(layer) for layer in self.layers],
            "batch_norm": [
                (asnumpy(b.running_mean), asnumpy(b.running_var)) for b in self._batch_norms()
            ],
        }
        with path.open("wb") as f:
            pickle.dump(info, f, protocol=pickle.HIGHEST_PROTOCOL)

    def load_model(self, file_path):
        """Load a trusted pickle. Preserve the current model if reconstruction fails."""
        with Path(file_path).open("rb") as f:
            info = pickle.load(f)
        loaded = Model()
        for name, args, params in zip(info["layers"], info["init"], info["params"], strict=True):
            layer = name_to_layer(name)(**args)
            layer.set_params(params)
            loaded.layers.append(layer)

        norms = loaded._batch_norms()
        if "batch_norm" in info:
            for bn, (mean, var) in zip(norms, info["batch_norm"], strict=True):
                if mean.shape != bn.running_mean.shape or var.shape != bn.running_var.shape:
                    raise ValueError("Invalid BatchNorm statistics")
                bn.running_mean = cp.asarray(mean)
                bn.running_var = cp.asarray(var)
        elif norms:
            warnings.warn(
                "Legacy checkpoint lacks BatchNorm statistics. Recalibrate on "
                "training data before evaluation.",
                RuntimeWarning,
                stacklevel=2,
            )
        self.layers = loaded.layers
        return self
