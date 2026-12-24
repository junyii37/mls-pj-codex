import numpy as np
import pytest
import torch
import torch.nn.functional as F

from mynn import Model
from mynn.backend import asnumpy, cp
from mynn.layer import BN, Dropout, He, LeakyReLU, Linear, Pooling, ReLU, Sigmoid, Softmax, Tanh
from mynn.loss import CrossEntropy, TRADESLoss
from mynn.optimizer import SGD, Adam, MomentGD


def match(actual, expected, tol=1e-9):
    np.testing.assert_allclose(asnumpy(actual), expected.detach().numpy(), rtol=tol, atol=tol)


@pytest.mark.parametrize(
    "layer,reference",
    [
        (Softmax, lambda x: x.softmax(dim=1)),
        (Sigmoid, torch.sigmoid),
        (Tanh, torch.tanh),
        (ReLU, F.relu),
        (LeakyReLU, F.leaky_relu),
        (Pooling, lambda x: F.max_pool2d(x, 2)),
    ],
)
def test_layer_jacobian(layer, reference):
    rng = np.random.default_rng(45)
    x = rng.standard_normal((2, 3, 5, 7))
    x[0, 0, :2, :2] = 2.0  # max pool: tie within one window
    t = torch.tensor(x, requires_grad=True)
    y = reference(t)
    g = rng.standard_normal(tuple(y.shape))
    y.backward(torch.tensor(g))
    op = layer()
    match(op(cp.asarray(x)), y)
    match(op.backward(cp.asarray(g)), t.grad)


def test_extreme_logits():
    x = cp.array([[1000.0, -1000.0, 0.0]])
    layer = Softmax()
    with np.errstate(over="raise", divide="raise", invalid="raise"):
        layer(x)
        np.testing.assert_array_equal(asnumpy(layer.backward(cp.ones_like(x))), [[0.0, 0.0, 0.0]])
        assert float(CrossEntropy()(x, cp.array([1]))[0]) == 2000
        assert bool(cp.isfinite(Sigmoid()(x)).all())


@pytest.mark.parametrize("one_hot", [True, False])
@pytest.mark.parametrize("trades", [True, False])
def test_loss_derivatives(trades, one_hot):
    x = torch.tensor(np.random.default_rng(25).normal(size=(6, 4)), requires_grad=True)
    a, b = x.chunk(2)
    labels = torch.tensor([1, 0, 3])
    y = F.one_hot(labels, 4).double() if one_hot else labels
    p, q, t = [cp.asarray(v.detach().numpy()) for v in (a, b, y)]
    expected = F.cross_entropy(a, y)
    if trades:
        expected += 2.5 * F.kl_div(b.log_softmax(1), a.softmax(1), reduction="batchmean")
        layer = TRADESLoss(None, beta=2.5)
        loss, _ = layer(p, q, t)
    else:
        layer = CrossEntropy()
        loss, _ = layer(p, t)
    expected.backward()
    match(loss, expected)
    match(layer.backward(), x.grad if trades else x.grad[:3])


def test_batch_norm_train_and_eval():
    rng = np.random.default_rng(4)
    layer = BN((0, 2, 3), (1, 3, 1, 1))
    model = Model([layer])
    bn = torch.nn.BatchNorm2d(3).double()
    # The input-gradient formula factors gamma out of two reductions.
    # Also cover negative and zero scales instead of checking only the identity.
    with torch.no_grad():
        bn.weight.copy_(torch.tensor([0.0, -1.5, 2.0]))
        layer.params["gamma"][...] = cp.asarray(bn.weight.detach().numpy()).reshape(1, 3, 1, 1)
    for train in [True, True, False]:
        t = torch.tensor(rng.normal(size=(3, 3, 4, 5)), requires_grad=True)
        bn.train(train)
        bn.zero_grad()
        y = bn(t)
        g = torch.tensor(rng.normal(size=tuple(y.shape)))
        y.backward(g)
        match(model(cp.asarray(t.detach().numpy()), train=train), y, 1e-6)
        match(model.backward(cp.asarray(g.numpy())), t.grad, 1e-6)
        match(layer.grads["gamma"].reshape(-1), bn.weight.grad, 1e-6)
        match(layer.grads["beta"].reshape(-1), bn.bias.grad, 1e-6)
        match(layer.running_var.reshape(-1), bn.running_var, 1e-6)
        match(layer.running_mean.reshape(-1), bn.running_mean, 1e-6)


def test_dropout_mask_and_eval():
    x = cp.ones((32, 32))
    model = Model([Dropout(0.5)])
    train = model(x)
    np.testing.assert_array_equal(asnumpy(train), asnumpy(model.backward(x)))
    assert model(x, train=False) is x
    assert model.backward(x) is x


def test_he_initialization():
    cp.random.seed(123)
    w = He((64, 16, 5, 5))
    assert float(w.var()) == pytest.approx(2 / (16 * 25), rel=0.03)


@pytest.mark.parametrize(
    "optimizer,reference,options",
    [
        (Adam, torch.optim.AdamW, dict(weight_decay=0.02)),
        (SGD, torch.optim.SGD, dict(weight_decay=0.02)),
        (MomentGD, torch.optim.SGD, dict(momentum=0.9)),
    ],
)
def test_optimizer(optimizer, reference, options):
    rng = np.random.default_rng(5)
    op = Linear(4, 3, weight_decay=options.get("weight_decay", 0))
    opt = optimizer(Model([op]), lr=0.01)
    params = {k: torch.tensor(asnumpy(v), requires_grad=True) for k, v in op.params.items()}
    ref = reference(params.values(), lr=0.01, **options)
    for _ in range(4):
        x = torch.tensor(rng.normal(size=(2, 4)), dtype=torch.float32, requires_grad=True)
        ref.zero_grad()
        y = x @ params["W"] + params["b"]
        y.sum().backward()
        value = op(cp.asarray(x.detach().numpy()))
        match(value, y, 1e-6)
        match(op.backward(cp.ones_like(value)), x.grad, 1e-6)
        opt.step()
        ref.step()
        for k, v in params.items():
            match(op.params[k], v, 1e-6)


@pytest.mark.parametrize("training", [True, False])
def test_batch_norm_without_affine(training):
    data = np.random.default_rng(3).standard_normal((3, 4, 5, 7))
    x = torch.tensor(data, requires_grad=True)
    bn = torch.nn.BatchNorm2d(4, affine=False).double().train(training)
    ref = bn(x)
    g = torch.cos(x.detach())
    ref.backward(g)
    layer = BN((0, -2, -1), (4,), optimizable=False, train=training)
    match(layer(cp.asarray(data)), ref, 1e-6)
    match(layer.backward(cp.asarray(g.numpy())), x.grad, 1e-6)
    assert not layer.grads
