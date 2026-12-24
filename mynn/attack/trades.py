from tqdm import tqdm

from mynn.backend import cp
from mynn.loss import softmax

from ._shared import project_steps


def pgd_kl_attack(
    model, images, epsilon=8 / 255, num_steps=10, step_size=2 / 255, batch_size=64, verbose=False
):
    """Maximize KL(clean || perturbed) with frozen normalization and dropout."""

    backward = getattr(model, "backward_input", model.backward)

    def perturb(x):
        p = softmax(model.forward(x, train=False))

        def gradient(adv):
            q = softmax(model.forward(adv, train=False))
            return backward((q - p) / len(x))

        # Starting exactly at x would give zero KL gradient.
        return project_steps(x, gradient, epsilon, num_steps, step_size, random_start=True)

    starts = tqdm(range(0, len(images), batch_size), disable=not verbose)
    return cp.concatenate([perturb(cp.asarray(images[i : i + batch_size])) for i in starts])
