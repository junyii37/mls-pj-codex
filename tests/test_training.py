import json
import pickle
from types import SimpleNamespace

import numpy as np
import pytest

from mynn import Model
from mynn.attack import bim_attack, fgsm_attack, pgd_attack, pgd_kl_attack
from mynn.backend import asnumpy, cp
from mynn.cli import build_model, find_latest_model, parse_args
from mynn.data import augment_batch, dataloader, preprocess
from mynn.layer import BN, BasicBlock, Dropout, Flatten, Linear
from mynn.loss import CrossEntropy, TRADESLoss
from mynn.optimizer import SGD, Adam, MomentGD
from mynn.runner import CosineAnnealingLR, EarlyStopping, RunnerM, StepLR


@pytest.fixture(autouse=True)
def seed():
    cp.random.seed(123)
    np.random.seed(123)


@pytest.mark.parametrize("dataset,shape", [("mnist", (1, 28, 28)), ("cifar10", (3, 32, 32))])
def test_classifier_training_step_and_reload(dataset, shape, tmp_path):
    model = build_model(dataset, 0.25, 0)
    x = cp.asarray(np.random.rand(3, *shape).astype("f"))
    y = cp.array([2, 4, 6])
    loss = CrossEntropy(model)
    logits = model(x)
    assert logits.shape == (3, 10)
    loss(logits, y)
    dx = loss.backward()
    assert dx.shape == x.shape and bool(cp.isfinite(dx).all())
    Adam(model).step()
    state = [(b.running_mean.copy(), b.running_var.copy()) for b in model._batch_norms()]
    expected = model(x, train=False)
    for (m, v), b in zip(state, model._batch_norms()):
        np.testing.assert_array_equal(asnumpy(b.running_mean), asnumpy(m))
        np.testing.assert_array_equal(asnumpy(b.running_var), asnumpy(v))
    model.save_model(tmp_path / "model.pickle")
    restored = Model().load_model(tmp_path / "model.pickle")
    actual = restored(x, train=False)
    np.testing.assert_allclose(asnumpy(actual), asnumpy(expected), rtol=1e-6, atol=1e-6)
    alone = restored(x[:1], train=False)
    np.testing.assert_allclose(asnumpy(alone), asnumpy(expected[:1]), rtol=2e-4, atol=2e-4)


@pytest.mark.parametrize("optimizer", [Adam, SGD, MomentGD])
def test_projection_and_freezing(optimizer):
    frozen = BasicBlock(2, 2, optimizable=False)
    block = BasicBlock(2, 4)
    model = Model([frozen, block])
    x = cp.random.rand(2, 2, 5, 7).astype(cp.float32)
    fixed = frozen.conv1.params["W"].copy()
    trainable = block.short_conv.params["W"].copy()
    y = model(x)
    assert y.shape == (2, 4, 5, 7)
    assert model.backward(cp.ones_like(y)).shape == x.shape
    optimizer(model).step()
    np.testing.assert_array_equal(asnumpy(frozen.conv1.params["W"]), asnumpy(fixed))
    assert bool(cp.any(block.short_conv.params["W"] != trainable))


def test_legacy_checkpoint(tmp_path):
    model = Model([Linear(2, 2, optimizable=False), BN((0,), (1, 2))])
    path = tmp_path / "old.pickle"
    model.save_model(path)
    info = pickle.loads(path.read_bytes())
    info.pop("batch_norm")
    path.write_bytes(pickle.dumps(info))
    with pytest.warns(RuntimeWarning, match="BatchNorm"):
        restored = Model().load_model(path)
    np.testing.assert_array_equal(
        asnumpy(restored.layers[0].params["W"]), asnumpy(model.layers[0].params["W"])
    )


def test_weighted_evaluation_and_last_batch():
    x = np.array([[3.0, 1.0], [3.0, 1.0], [1.0, 3.0]])
    y = np.array([0, 0, 0])
    runner = RunnerM(Model([]), CrossEntropy(), None)
    loss, acc = runner.evaluate((x, y), batch_size=2)
    assert acc == pytest.approx(2 / 3)
    assert loss == pytest.approx(np.log1p(np.exp(-2)) + 2 / 3)
    assert [len(batch) for batch, _ in dataloader((x, y), 2, False)] == [2, 1]
    with pytest.raises(ValueError):
        runner.evaluate((x[:0], y[:0]))


def tiny():
    return Model([BN((0, 2, 3), (1, 1, 1, 1)), Dropout(0.1), Flatten(), Linear(4, 2)])


@pytest.mark.parametrize("attack", [fgsm_attack, bim_attack, pgd_attack, pgd_kl_attack])
def test_perturbations_do_not_update_bn(attack):
    x = cp.random.rand(5, 1, 2, 2).astype(cp.float32)
    model = tiny()
    args = () if attack is pgd_kl_attack else (cp.array([1, 0, 1, 0, 0]), CrossEntropy(model))
    adv = attack(model, x, *args, epsilon=0.1, batch_size=2)
    assert 0 < float(cp.abs(adv - x).max()) <= 0.100001
    assert adv.dtype == x.dtype
    assert float(adv.min()) >= 0 and float(adv.max()) <= 1
    assert float(model.layers[0].running_mean.item()) == 0


@pytest.mark.parametrize("mode", ["train", "train_with_attack", "train_with_trades"])
def test_training_modes_and_artifacts(mode, tmp_path):
    model = tiny()
    data = (np.random.rand(5, 1, 2, 2).astype("f"), np.array([0, 1, 1, 1, 0]))
    loss = TRADESLoss(model) if mode == "train_with_trades" else CrossEntropy(model)
    runner = RunnerM(model, loss, Adam(model))
    extra = {"attack_strategy": "pgd"} if mode == "train_with_attack" else {}
    path = getattr(runner, mode)(
        data,
        data,
        batch_size=2,
        num_epochs=1,
        plot=False,
        progress=False,
        save_dir=tmp_path,
        **extra,
    )
    assert find_latest_model(tmp_path) == path / "best_model.pickle"
    results = json.loads((path / "metrics.json").read_text())
    assert results["epoch_iters"] == [3] and np.isfinite(results["train_loss_iter"]).all()
    np.testing.assert_allclose(
        runner.evaluate(data), runner.evaluate(data, batch_size=2), atol=1e-6
    )


def test_training_learns_and_schedule(tmp_path):
    x = np.tile(np.eye(2, dtype="f"), (6, 1))
    y = np.tile(np.arange(2), 6)
    model = Model([Linear(2, 2)])
    opt = SGD(model, 0.3)
    runner = RunnerM(model, CrossEntropy(model), opt)
    before = runner.evaluate((x, y))[0]
    runner.train(
        (x, y),
        (x, y),
        batch_size=3,
        num_epochs=8,
        plot=False,
        progress=False,
        scheduler=StepLR(opt, 2, 0.5),
        save_dir=tmp_path,
    )
    assert runner.results["lr"][:3] == [0.3, 0.3, 0.15]
    assert runner.evaluate((x, y))[0] < before
    schedule = CosineAnnealingLR(opt, 2, eta_min=1e-5)
    schedule.step()
    schedule.step()
    assert opt.lr == pytest.approx(1e-5)
    stop = EarlyStopping(2)
    assert not stop.step(0.5) and not stop.step(0.4) and stop.step(0.3)


@pytest.mark.parametrize("dataset,shape", [("mnist", (28, 28)), ("cifar10", (32, 32, 3))])
def test_data_and_cli(dataset, shape):
    data = SimpleNamespace(
        data=np.random.randint(0, 256, size=(6, *shape), dtype=np.uint8),
        targets=[0, 1, 2, 3, 4, 5],
        classes=list(range(10)),
    )
    x, y = preprocess(data, subset=slice(3))
    assert x.shape == (3, 1 if dataset == "mnist" else 3, *shape[:2])
    assert y.shape == (3, 10)
    original = x.copy()
    transformed = augment_batch(dataset)(x)
    np.testing.assert_array_equal(x, original)
    assert transformed.shape == x.shape and 0 <= transformed.min() <= transformed.max() <= 1
    args = parse_args(["train", dataset, "--no-shuffle", "--no-augment", "--epochs", "1"])
    assert not args.shuffle and not args.augment and args.num_epochs == 1


def test_recalibration_ignores_dropout_and_weights_last_batch():
    model = Model([Dropout(0.7), BN(0, (1, 2))])
    data = (np.arange(10, dtype="f").reshape(5, 2), np.zeros(5))
    model.recalibrate_bn(dataloader(data, 3, shuffle=False))
    bn = model.layers[1]
    assert bn.init["momentum"] == 0.9 and not bn.init["train"]
    np.testing.assert_allclose(asnumpy(bn.running_mean), [[4.0, 5.0]])


def test_save_at_zero_accuracy(tmp_path):
    model = Model([Linear(2, 2)])
    model.layers[0].params["W"].fill(0)
    data = (np.ones((3, 2), dtype="f"), np.ones(3, dtype=int))
    runner = RunnerM(model, CrossEntropy(model), SGD(model, lr=0))
    run = runner.train(data, data, num_epochs=1, progress=False, plot=False, save_dir=tmp_path)
    assert runner.results["dev_acc_epoch"] == [0.0]
    assert (run / "best_model.pickle").is_file()


def test_cli_train_and_test_without_network(tmp_path, monkeypatch, capsys):
    import torchvision.datasets

    from mynn.cli import main

    def fake(root, train, download):
        samples = 50004 if train else 3
        images = np.broadcast_to(np.zeros((1, 28, 28), dtype=np.uint8), (samples, 28, 28))
        return SimpleNamespace(
            data=images, targets=np.arange(samples) % 10, classes=list(range(10))
        )

    monkeypatch.setattr(torchvision.datasets, "MNIST", fake)
    base = ["mnist", "--save_dir", str(tmp_path), "--batch_size", "2", "--limit", "3"]
    main(["train", *base, "--no-plot", "--no-progress", "--num_epochs", "1"])
    saved = find_latest_model(tmp_path).parent
    assert json.loads((saved / "config.json").read_text())["train_size"] == 3
    assert json.loads((saved / "test.json").read_text())["size"] == 3
    train_output = capsys.readouterr().out.splitlines()[-1]
    main(["test", *base])
    assert train_output == capsys.readouterr().out.splitlines()[-1]


def test_flat_bn_params_keep_their_shape(tmp_path):
    model = Model([BN(0, (3,))])
    x = cp.random.rand(4, 3).astype(cp.float32)
    model.backward(cp.ones_like(model(x)))
    SGD(model).step()
    model.save_model(tmp_path / "flat.pickle")
    output = Model().load_model(tmp_path / "flat.pickle")(x, train=False)
    np.testing.assert_array_equal(asnumpy(output), asnumpy(model(x, train=False)))


@pytest.mark.parametrize("downsample", [True, False])
def test_whole_residual_block_directional_derivative(downsample):
    model = Model([BasicBlock(2, 3, downsampling=downsample)])
    x = cp.random.randn(2, 2, 7, 9)
    direction = cp.random.randn(*x.shape)
    g = cp.random.randn(*model(x).shape)
    analytic = (model.backward(g) * direction).sum()
    h = 1e-6
    difference = ((model(x + h * direction) - model(x - h * direction)) * g).sum() / (2 * h)
    np.testing.assert_allclose(asnumpy(analytic), asnumpy(difference), rtol=1e-6, atol=1e-7)


@pytest.mark.parametrize("training", [True, False])
@pytest.mark.parametrize("projection", [True, False])
def test_input_only_gradients(training, projection):
    channels = 4 if projection else 2
    side = 3 if projection else 7
    block = BasicBlock(2, channels, downsampling=projection)
    model = Model([block, Flatten(), Linear(channels * side * side, 3)])
    x = cp.random.randn(3, 2, 7, 7)
    g = cp.random.randn(3, 3)
    model(x, train=training)
    reference = model.backward(g)
    saved = [
        (layer, key, v.copy()) for layer in model.leaf_layers() for key, v in layer.grads.items()
    ]
    model(x, train=training)
    actual = model.backward_input(-g)
    assert model.grad_input is actual
    np.testing.assert_allclose(asnumpy(actual), -asnumpy(reference), atol=1e-9, rtol=1e-9)
    for layer, key, before in saved:
        np.testing.assert_array_equal(asnumpy(layer.grads[key]), asnumpy(before))


@pytest.mark.parametrize("attack", [fgsm_attack, bim_attack, pgd_attack, pgd_kl_attack])
def test_perturbations_match_full_backward(attack, monkeypatch):
    model = Model([BasicBlock(1, 3), Flatten(), Linear(3 * 4 * 4, 2)])
    x = cp.random.rand(3, 1, 4, 4).astype(cp.float32)
    args = () if attack is pgd_kl_attack else (cp.array([1, 0, 1]), CrossEntropy(model))
    cp.random.seed(926)
    actual = attack(model, x, *args, epsilon=0.1, batch_size=2)
    assert all(not layer.grads for layer in model.leaf_layers())
    monkeypatch.setattr(model, "backward_input", model.backward)
    cp.random.seed(926)
    expected = attack(model, x, *args, epsilon=0.1, batch_size=2)
    np.testing.assert_allclose(asnumpy(actual), asnumpy(expected), atol=1e-6)
