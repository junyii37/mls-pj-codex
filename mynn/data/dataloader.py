import numpy as np

from mynn.backend import cp


def dataloader(dataset, batch_size, shuffle=True, transform=None):
    """Slice on the source device. Only upload a minibatch at a time."""
    images, labels = dataset
    n = len(images)
    if n == 0 or n != len(labels) or batch_size <= 0:
        raise ValueError("Expected equally sized nonempty data and positive batch_size")
    order = np.random.permutation(n) if shuffle else None
    for start in range(0, n, batch_size):
        idx = slice(start, start + batch_size)
        if order is not None:
            idx = order[idx]
        x = images[idx]
        if transform is not None:
            x = transform(x)
        yield cp.asarray(x), cp.asarray(labels[idx])
