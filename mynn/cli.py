"""Training and evaluation for MNIST and CIFAR-10. See python -m mynn.cli --help."""

import argparse
import json
from pathlib import Path

import numpy as np

from mynn import Model
from mynn.backend import cp
from mynn.data import augment_batch, preprocess
from mynn.layer import BN, BasicBlock, Conv, Dropout, Flatten, Linear, Pooling
from mynn.loss import CrossEntropy
from mynn.optimizer import Adam
from mynn.runner import CosineAnnealingLR, EarlyStopping, RunnerM


def build_model(dataset, rate, weight_decay):
    if dataset == "mnist":
        # 28 -> 14 -> 7 -> 1. Both shortcuts project to the new channel count.
        layers = [
            BasicBlock(1, 32, downsampling=True, weight_decay=weight_decay),
            BasicBlock(32, 64, downsampling=True, weight_decay=weight_decay),
            Pooling(7),
        ]
        width = 64
    else:
        width = 16
        layers = [
            Conv(3, width, 5, padding=2, weight_decay=weight_decay),
            BN((0, 2, 3), (1, width, 1, 1)),
        ]
        for channels in (16, 32, 64, 128):
            layers.extend(
                [
                    BasicBlock(
                        width, channels, downsampling=width != channels, weight_decay=weight_decay
                    ),
                    BasicBlock(channels, channels, weight_decay=weight_decay),
                ]
            )
            width = channels
        layers.append(Pooling(4))
    layers.extend([Flatten(), Dropout(rate), Linear(width, 10, weight_decay=weight_decay)])
    return Model(layers)


def find_latest_model(saved_dir):
    candidates = Path(saved_dir).glob("*/best_model.pickle")
    latest = max(candidates, key=lambda p: p.stat().st_mtime_ns, default=None)
    if latest is None:
        raise FileNotFoundError(
            f"No best_model.pickle in {saved_dir}. Train first or set --model_path."
        )
    return latest


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["train", "test"])
    parser.add_argument("dataset", choices=["mnist", "cifar10"])
    parser.add_argument("--data_dir", type=Path, default=Path("dataset"))
    parser.add_argument("--save_dir", "--saved_dir", type=Path)
    parser.add_argument("--model_path", type=Path, help="Trusted checkpoint to evaluate")
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--limit", type=int, help="Limit each split to N examples for smoke tests")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--tune-conv",
        action="store_true",
        help="Compare convolution algorithms once per layer and mode",
    )
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--weight_decay", type=float)
    parser.add_argument("--rate", type=float)
    parser.add_argument("--num_epochs", "--epochs", type=int)
    parser.add_argument("--T_max", type=int)
    parser.add_argument("--eta_min", type=float, default=1e-6)
    parser.add_argument("--patience", type=int, default=7)
    parser.add_argument("--delta", type=float, default=0.0001)
    for flag in ("shuffle", "augment", "plot", "progress"):
        parser.add_argument("--" + flag, action=argparse.BooleanOptionalAction, default=True)
    args = parser.parse_args(argv)
    mnist = args.dataset == "mnist"
    if args.save_dir is None:
        args.save_dir = Path("saved_models") / args.dataset
    if args.num_epochs is None:
        args.num_epochs = 5 if mnist else 100
    if args.T_max is None:
        args.T_max = args.num_epochs
    if args.rate is None:
        args.rate = 0.3 if mnist else 0.5
    if args.weight_decay is None:
        args.weight_decay = 0.2 if mnist else 0.35
    if min(args.batch_size, args.num_epochs, args.T_max) < 1 or (
        args.limit is not None and args.limit < 1
    ):
        parser.error("batch_size, num_epochs, T_max and limit must be positive")
    return args


def main(argv=None):
    args = parse_args(argv)
    import torch
    from torchvision.datasets import CIFAR10, MNIST

    np.random.seed(args.seed)
    cp.random.seed(args.seed)
    torch.manual_seed(args.seed)
    dataset = MNIST if args.dataset == "mnist" else CIFAR10
    print(f"Backend: {cp.__name__} | {args.dataset} | seed={args.seed}")
    if args.action == "train":
        data = dataset(root=args.data_dir, train=True, download=True)
        split = 50000 if args.dataset == "mnist" else 45000
        train = preprocess(data, subset=slice(0, min(args.limit or split, split)))
        dev = preprocess(data, subset=slice(split, split + args.limit if args.limit else None))
        model = build_model(args.dataset, args.rate, args.weight_decay)
        if args.tune_conv:
            model.tune_convolutions()
        optimizer = Adam(model, lr=args.lr)
        runner = RunnerM(model, CrossEntropy(model), optimizer)
        run = runner.train(
            train,
            dev,
            batch_size=args.batch_size,
            num_epochs=args.num_epochs,
            scheduler=CosineAnnealingLR(optimizer, args.T_max, args.eta_min),
            strategy=EarlyStopping(args.patience, args.delta),
            shuffle=args.shuffle,
            transform=augment_batch(args.dataset) if args.augment else None,
            save_dir=args.save_dir,
            plot=args.plot,
            progress=args.progress,
        )
        (run / "config.json").write_text(
            json.dumps(
                {
                    **vars(args),
                    "backend": cp.__name__,
                    "train_size": len(train[0]),
                    "dev_size": len(dev[0]),
                },
                default=str,
                indent=2,
            )
        )
        checkpoint = run / "best_model.pickle"
        del data, train, dev, runner, model, optimizer
    else:
        checkpoint = args.model_path or find_latest_model(args.save_dir)

    print(f"Evaluating {checkpoint}")
    model = Model().load_model(checkpoint)
    if args.tune_conv:
        model.tune_convolutions()
    test = preprocess(
        dataset(root=args.data_dir, train=False, download=True), subset=slice(args.limit)
    )
    loss, acc = RunnerM(model, CrossEntropy(model), None).evaluate(test, args.batch_size)
    if args.action == "train":
        (run / "test.json").write_text(
            json.dumps({"size": len(test[0]), "loss": loss, "accuracy": acc}, indent=2)
        )
    print(f"Test loss: {loss:.5f}, Test accuracy: {acc:.5f}")


if __name__ == "__main__":
    main()
