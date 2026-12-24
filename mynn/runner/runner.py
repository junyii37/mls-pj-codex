import json
import math
from collections import defaultdict
from datetime import datetime
from pathlib import Path

from tqdm import tqdm

from mynn.attack import (
    generate_adversarial_batch_bim,
    generate_adversarial_batch_fgsm,
    generate_adversarial_batch_pgd,
    pgd_kl_attack,
)
from mynn.backend import cp
from mynn.data import dataloader
from mynn.loss import CrossEntropy, TRADESLoss


class RunnerM:
    """Shared minibatch, evaluation and checkpoint loop for all training modes."""

    def __init__(self, model, loss, optimizer):
        self.model = model
        if isinstance(loss, (CrossEntropy, TRADESLoss)):
            if loss.model is not None and loss.model is not model:
                raise ValueError("Loss belongs to another model")
            loss.model = model
        if optimizer is not None and getattr(optimizer, "model", model) is not model:
            raise ValueError("Optimizer belongs to another model")
        self.loss = loss
        self.optimizer = optimizer
        self.results = defaultdict(list)
        self.path = None
        self.num_epochs = 0

    def train(self, train_set, dev_set, **kwargs):
        return self._fit(train_set, dev_set, **kwargs)

    def train_with_attack(
        self,
        train_set,
        dev_set,
        *,
        attack_strategy="fgsm",
        epsilon=1 / 255,
        num_steps=5,
        step_size=0.5 / 255,
        **kwargs,
    ):
        attacks = {
            "fgsm": generate_adversarial_batch_fgsm,
            "bim": generate_adversarial_batch_bim,
            "pgd": generate_adversarial_batch_pgd,
        }
        name = attack_strategy.lower()
        if name not in attacks:
            raise ValueError(f"Unknown attack strategy: {name}")

        def mix(x, y):
            half = len(x) // 2
            adv = attacks[name](
                self.model, x[half:], y[half:], self.loss, epsilon, num_steps, step_size
            )
            return cp.concatenate([x[:half], adv])

        return self._fit(train_set, dev_set, prepare=mix, **kwargs)

    def train_with_trade(
        self, train_set, dev_set, *, epsilon=8 / 255, num_steps=10, step_size=1 / 255, **kwargs
    ):
        if not isinstance(self.loss, TRADESLoss):
            raise TypeError("train_with_trade requires TRADESLoss")

        def pair(x, y):
            adv = pgd_kl_attack(self.model, x, epsilon, num_steps, step_size)
            return cp.concatenate([x, adv])

        return self._fit(train_set, dev_set, prepare=pair, trades=True, **kwargs)

    train_with_trades = train_with_trade

    def _fit(
        self,
        train_set,
        dev_set,
        *,
        batch_size=128,
        num_epochs=50,
        scheduler=None,
        strategy=None,
        shuffle=True,
        save_dir="saved_models",
        plot=True,
        progress=True,
        transform=None,
        prepare=None,
        trades=False,
    ):
        if batch_size <= 0 or num_epochs <= 0:
            raise ValueError("batch_size and num_epochs must be positive")
        self.results.clear()
        self.path = Path(save_dir) / datetime.now().strftime("%Y-%m-%d_%H-%M-%S_%f")
        self.path.mkdir(parents=True)
        self.num_epochs = num_epochs
        best_score = -math.inf
        total_iters = math.ceil(len(train_set[0]) / batch_size)
        for epoch in range(1, num_epochs + 1):
            loader = dataloader(train_set, batch_size, shuffle, transform)
            self.results["lr"].append(float(self.optimizer.lr))
            with tqdm(
                loader,
                total=total_iters,
                desc=f"Epoch {epoch}/{num_epochs}",
                disable=not progress,
                unit="batch",
            ) as bar:
                for x, y in bar:
                    if prepare is not None:
                        x = prepare(x, y)
                    logits = self.model(x, train=True)
                    if trades:
                        loss, acc = self.loss(logits[: len(y)], logits[len(y) :], y)
                    else:
                        loss, acc = self.loss(logits, y)
                    self.loss.backward()
                    self.optimizer.step()
                    loss, acc = float(loss), float(acc)
                    self.results["train_loss_iter"].append(loss)
                    self.results["train_acc_iter"].append(acc)
                    bar.set_postfix(loss=loss, accuracy=acc, refresh=False)

            for split, dataset in (("train", train_set), ("dev", dev_set)):
                loss, acc = self.evaluate(dataset, batch_size=batch_size)
                self.results[split + "_loss_epoch"].append(loss)
                self.results[split + "_acc_epoch"].append(acc)
                print(f"Epoch {epoch} {split}: loss={loss:.5f} accuracy={acc:.5f}")
            self.results["epoch_iters"].append(len(self.results["train_loss_iter"]))
            dev_acc = self.results["dev_acc_epoch"][-1]
            if dev_acc > best_score:
                self.save_model(self.path / "best_model.pickle")
                best_score = dev_acc
            (self.path / "metrics.json").write_text(json.dumps(self.results))
            if scheduler is not None:
                scheduler.step()
            if strategy is not None and strategy.step(dev_acc):
                break
        if plot:
            self.plot()
        return self.path

    def evaluate(self, dataset, batch_size=256, loss_fn=None):
        if loss_fn is None:
            loss_fn = CrossEntropy() if isinstance(self.loss, TRADESLoss) else self.loss
        total_loss = total_acc = 0.0
        for x, y in dataloader(dataset, batch_size=batch_size, shuffle=False):
            loss, acc = loss_fn(self.model(x, train=False), y)
            total_loss += len(x) * loss
            total_acc += len(x) * acc
        count = len(dataset[0])
        return float(total_loss / count), float(total_acc / count)

    def save_model(self, save_path):
        self.model.save_model(save_path)

    def plot(self):
        """Write a figure without requiring a display or changing global plot settings."""
        from matplotlib.figure import Figure

        fig = Figure(figsize=(10, 6), layout="constrained")
        axes = fig.subplots(2, 2)
        for col, metric in enumerate(("loss", "acc")):
            axes[0, col].plot(self.results[f"train_{metric}_iter"], linewidth=1)
            axes[0, col].set(xlabel="Step", ylabel=metric, title="Training")
            for split in ("train", "dev"):
                axes[1, col].plot(
                    self.results["epoch_iters"],
                    self.results[f"{split}_{metric}_epoch"],
                    "o-",
                    label=split,
                )
            axes[1, col].set(xlabel="Step", ylabel=metric, title="Clean evaluation")
            axes[1, col].legend()
        fig.savefig(self.path / "training_metrics.png", dpi=150)
