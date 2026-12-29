"""The gated recurrent unit, on the Layer contract of mantissa-nn.

Sequences are time-major, ``(steps, batch, features)``, as in mantissa-rnn.
"""
from __future__ import annotations

import numpy as np

from mantissa_nn.layers import Layer, Scratch
from mantissa_rnn._numpy_backend import IDENTITY

__all__ = ["GRU"]


class GRU(Layer):
    """The gated recurrent unit of Cho et al. (2014):

        r = sigmoid(W_r x + U_r h + b_r)          how much of the state to look at
        z = sigmoid(W_z x + U_z h + b_z)          how much of it to keep
        m = tanh(W_m x + r * (U_m h) + b_m)       what to write
        h = (1 - z) * m + z * h

    The reset gate r multiplies the product U_m h and not h itself. That is the form
    of cuDNN and PyTorch: all three products with h can be computed as one.

    W, U and b hold the rows of r, z and m one below the other. The last state is kept
    and starts the next call; :meth:`reset_state` clears it. Backward stops at the
    first step of the last forward call.

    Initialization: Glorot uniform for W, a random orthogonal matrix for each block of
    U (Saxe, McClelland & Ganguli, 2014), zero biases.
    """

    params = ("W", "U", "b")

    def __init__(self, units: int):
        super().__init__()
        self.units = int(units)
        self._states, self._a, self._b = Scratch(), Scratch(), Scratch()

    def build(self, in_shape, rng):
        self.in_shape = tuple(in_shape)
        (d,), u = self.in_shape, self.units
        limit = np.sqrt(6.0 / (d + u))
        self.W = rng.uniform(-limit, limit, (3 * u, d)).astype(np.float32)
        self.U = np.empty((3 * u, u), dtype=np.float32)
        for block in self.U.reshape(3, u, u):
            Q, R = np.linalg.qr(rng.normal(size=(u, u)))
            block[...] = Q * np.sign(np.diag(R))         # uniform over rotations
        self.b = np.zeros(3 * u, dtype=np.float32)
        self.dW, self.dU, self.db = map(np.empty_like, (self.W, self.U, self.b))
        self.out_shape = (u,)
        self.reset_state()
        return self.out_shape

    def reset_state(self) -> None:
        self.state = None

    def forward(self, X, backend, train: bool = True):
        steps, n, d = X.shape
        u = self.units
        X = np.ascontiguousarray(X)
        S = self._states.get((steps + 1, n, u))          # S[t] is the state before step t
        S[0] = 0 if self.state is None or len(self.state) != n else self.state
        backend.gru_forward(self.W, self.U, self.b, X, S, self._a.get((steps, n, 3 * u)),
                            self._b.get((steps, n, 3 * u)), steps, n, d, u)
        self._X = X if train else None
        self.state = S[steps].copy()
        return S[1:]

    def backward(self, dY, backend, need_dx: bool = True):
        if self._X is None:
            raise RuntimeError("GRU.backward() needs a forward(train=True) first, "
                               "one for each backward")
        X, self._X = self._X, None               # the gradients replace what forward kept
        steps, n, d = X.shape
        u, rows = self.units, steps * n
        S = self._states.get((steps + 1, n, u))
        dA, dB = self._a.get((steps, n, 3 * u)), self._b.get((steps, n, 3 * u))
        backend.gru_backward(self.U, S, np.ascontiguousarray(dY), dA, dB, steps, n, u)

        # Two dense layers without activation: X -> A and the states before each step -> B.
        dX = self._dx.get((steps, n, d)) if need_dx else None
        flat = dA.reshape(rows, 3 * u)
        backend.linear_backward_batch(
            self.W, X.reshape(rows, d), flat, flat, self.dW, self.db,
            None if dX is None else dX.reshape(rows, d), rows, 3 * u, d, IDENTITY)
        flat = dB.reshape(rows, 3 * u)
        backend.linear_backward_batch(self.U, S[:steps].reshape(rows, u), flat, flat, self.dU,
                                      None, None, rows, 3 * u, u, IDENTITY)
        return dX
