"""Image-space perturbations for the project's [0, 1] classification datasets."""

from mynn.backend import cp
from mynn.data import dataloader
from mynn.loss import CrossEntropy


def project_steps(x, gradient, epsilon, steps, step_size, *, random_start):
    if epsilon < 0 or steps < 0 or step_size < 0:
        raise ValueError("epsilon, num_steps and step_size must be non-negative")
    lower, upper = cp.maximum(0, x - epsilon), cp.minimum(1, x + epsilon)
    adv = x
    if random_start:
        delta = cp.random.uniform(-epsilon, epsilon, x.shape).astype(x.dtype)
        adv = cp.clip(x + delta, lower, upper)
    for _ in range(steps):
        adv = cp.clip(adv + step_size * cp.sign(gradient(adv)), lower, upper)
    return adv


def classification_batch(model, x, y, loss_fn, epsilon, steps, step_size, *, random_start=False):
    def gradient(adv):
        logits = model.forward(adv, train=False)
        loss_fn.forward(logits, y)
        # Custom losses may override backward, so keep their original dispatch.
        if type(loss_fn) is CrossEntropy and hasattr(model, "backward_input"):
            return model.backward_input(loss_fn.logits_gradient())
        grad = loss_fn.backward()
        if getattr(loss_fn, "model", model) is None:
            return model.backward(grad)
        return model.grad_input

    return project_steps(x, gradient, epsilon, steps, step_size, random_start=random_start)


def batches(fn, model, images, labels, loss_fn, batch_size, **kwargs):
    loader = dataloader((images, labels), batch_size, shuffle=False)
    return cp.concatenate([fn(model, x, y, loss_fn, **kwargs) for x, y in loader])
