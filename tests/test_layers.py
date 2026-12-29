import numpy as np
import pytest

from mantissa_gru import GRU
from mantissa_gru import _numpy_backend as B
from mantissa_nn._engine import engine

ENGINE = engine().session()


def gru(units=5, inputs=3, seed=0):
    layer = GRU(units)
    layer.build((inputs,), np.random.default_rng(seed))
    layer.b[...] = np.random.default_rng(seed + 1).normal(size=layer.b.shape)
    return layer


def sequence(steps=7, batch=4, inputs=3, seed=1):
    return np.random.default_rng(seed).normal(size=(steps, batch, inputs)).astype(np.float32)


def states(W, U, b, X):
    """The equations of the class docstring in float64, one gate at a time."""
    sigmoid = lambda v: 1 / (1 + np.exp(-v))
    u = U.shape[1]
    (Wr, Wz, Wm), (Ur, Uz, Um), (br, bz, bm) = (np.split(p, 3) for p in (W, U, b))
    h, out = np.zeros((X.shape[1], u)), []
    for x in X:
        r = sigmoid(x @ Wr.T + h @ Ur.T + br)
        z = sigmoid(x @ Wz.T + h @ Uz.T + bz)
        m = np.tanh(x @ Wm.T + r * (h @ Um.T) + bm)
        h = (1 - z) * m + z * h
        out.append(h)
    return np.stack(out)


@pytest.mark.parametrize("backend", [B, ENGINE])
@pytest.mark.parametrize("units, batch", [(5, 4), (64, 32)])
def test_forward_is_the_recurrence(backend, units, batch):
    layer, X = gru(units), sequence(batch=batch)
    want = states(*(p.astype(np.float64) for p in (layer.W, layer.U, layer.b, X)))
    np.testing.assert_allclose(layer.forward(X, backend), want, atol=1e-6)


@pytest.mark.parametrize("backend", [B, ENGINE])
def test_gradients_match_differences(backend):
    """Every gradient of sum(G * H), against the float64 recurrence."""
    layer, X = gru(), sequence()
    G = np.random.default_rng(2).normal(size=(7, 4, 5)).astype(np.float32)
    layer.forward(X, backend)
    dX = layer.backward(G, backend)
    args = [a.astype(np.float64) for a in (layer.W, layer.U, layer.b, X)]
    for arg, grad in zip(args, (layer.dW, layer.dU, layer.db, dX)):
        for at in np.ndindex(arg.shape):
            keep = arg[at]
            arg[at] = keep + 1e-5
            up = (G * states(*args)).sum()
            arg[at] = keep - 1e-5
            down = (G * states(*args)).sum()
            arg[at] = keep
            assert grad[at] == pytest.approx((up - down) / 2e-5, abs=1e-4)


def test_backends_agree_on_a_layer_of_real_size():
    a, b, X = gru(96, 20), gru(96, 20), sequence(12, 32, 20)
    G = np.random.default_rng(2).normal(size=(12, 32, 96)).astype(np.float32)
    grads = []
    for layer, backend in ((a, ENGINE), (b, B)):
        layer.forward(X, backend)
        dX = layer.backward(G, backend)
        grads.append((layer.dW, layer.dU, layer.db, dX))
    for one, other in zip(*grads):
        np.testing.assert_allclose(one, other, atol=1e-5 * np.abs(other).max())


def test_backward_runs_once_per_forward():
    """It works in the memory of the gates, so a second call would be wrong."""
    layer, X, G = gru(), sequence(), np.ones((7, 4, 5), np.float32)
    layer.forward(X, B)
    layer.backward(G, B)
    with pytest.raises(RuntimeError, match="forward"):
        layer.backward(G, B)


@pytest.mark.parametrize("backend", [B, ENGINE])
def test_the_state_carries_over(backend):
    layer, X = gru(), sequence(steps=10)
    whole = layer.forward(X, backend).copy()
    layer.reset_state()
    first = layer.forward(X[:6], backend).copy()
    second = layer.forward(X[6:], backend, train=False)
    np.testing.assert_allclose(np.concatenate([first, second]), whole, atol=1e-6)


def test_a_shorter_last_piece_uses_its_own_steps():
    layer, fresh, X = gru(), gru(), sequence(steps=9)
    G = np.ones((9, 4, 5), np.float32)
    layer.forward(X, B)
    layer.backward(G, B)
    for each in (layer, fresh):
        each.reset_state()
        each.forward(X[:4], B)
        each.backward(G[:4], B)
    np.testing.assert_array_equal(layer.dU, fresh.dU)


def test_recurrent_weights_start_orthogonal():
    for block in gru(units=32).U.reshape(3, 32, 32):
        np.testing.assert_allclose(block @ block.T, np.eye(32), atol=1e-5)
