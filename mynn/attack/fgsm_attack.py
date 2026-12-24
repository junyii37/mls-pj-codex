from ._shared import batches, classification_batch


def generate_adversarial_batch_fgsm(
    model, x_batch, y_batch, loss_fn, epsilon=1 / 255, num_steps=None, step_size=None
):
    return classification_batch(
        model, x_batch, y_batch, loss_fn, epsilon, 1, epsilon, random_start=False
    )


def fgsm_attack(model, images, labels, loss_fn, epsilon=1 / 255, batch_size=64):
    return batches(
        generate_adversarial_batch_fgsm, model, images, labels, loss_fn, batch_size, epsilon=epsilon
    )
