from ._shared import batches, classification_batch


def generate_adversarial_batch_bim(
    model, x_batch, y_batch, loss_fn, epsilon=2 / 255, num_steps=5, step_size=0.5 / 255
):
    return classification_batch(
        model, x_batch, y_batch, loss_fn, epsilon, num_steps, step_size, random_start=False
    )


def bim_attack(
    model, images, labels, loss_fn, epsilon=2 / 255, num_steps=5, step_size=0.5 / 255, batch_size=64
):
    return batches(
        generate_adversarial_batch_bim,
        model,
        images,
        labels,
        loss_fn,
        batch_size,
        epsilon=epsilon,
        num_steps=num_steps,
        step_size=step_size,
    )
