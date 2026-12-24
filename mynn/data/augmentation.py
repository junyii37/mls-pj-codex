"""Optional torchvision transforms. Core layers and raw preprocessing need only NumPy."""

import numpy as np


def _to_pil(image):
    from PIL import Image
    from torchvision.transforms.functional import to_pil_image

    return image if isinstance(image, Image.Image) else to_pil_image(image)


def _noise(image):
    import torch

    return (image + 0.03 * torch.randn_like(image)).clamp_(0, 1)


def mnist_augment(train=True, *, normalize=True):
    from torchvision import transforms as T

    ops = [_to_pil]
    if train:
        ops.extend(
            [
                T.RandomAffine(degrees=20, translate=(0.15, 0.15), scale=(0.8, 1.2), shear=10),
                T.RandomPerspective(
                    distortion_scale=0.3, p=0.5, interpolation=T.InterpolationMode.NEAREST
                ),
                T.RandomApply([T.ColorJitter(brightness=0.3, contrast=0.3)], p=0.5),
            ]
        )
    ops.append(T.ToTensor())
    if train:
        ops.extend([T.RandomErasing(p=0.3, scale=(0.02, 0.15), value="random"), _noise])
    if normalize:
        ops.append(T.Normalize((0.1307,), (0.3081,)))
    return T.Compose(ops)


def basic_mnist_augment(train=True):
    return mnist_augment(train=False)


def cifar10_augment(train=True, *, normalize=True):
    from torchvision import transforms as T

    ops = [_to_pil]
    if train:
        ops.extend(
            [
                T.RandomCrop(32, padding=4, padding_mode="reflect"),
                T.RandomHorizontalFlip(p=0.5),
                T.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.02),
            ]
        )
    ops.append(T.ToTensor())
    if normalize:
        ops.append(T.Normalize((0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616)))
    if train:
        ops.append(T.RandomErasing(p=0.3, scale=(0.02, 0.15), value="random"))
    return T.Compose(ops)


def basic_cifar10_augment(train=True):
    return cifar10_augment(train=False)


def merge_datasets(original_set, augment_set):
    """Compatibility helper for notebooks with precomputed augmented images."""
    images, labels = (np.concatenate(pair) for pair in zip(original_set, augment_set))
    idx = np.random.permutation(len(images))
    return images[idx], labels[idx]


def augment_batch(dataset):
    """Training-only transform for batches of preprocessed NCHW images in [0, 1]."""
    import torch

    transform = {"mnist": mnist_augment, "cifar10": cifar10_augment}[dataset](normalize=False)

    def apply(images):
        batch = torch.from_numpy(images)
        return torch.stack([transform(image) for image in batch]).clamp_(0, 1).numpy()

    return apply
