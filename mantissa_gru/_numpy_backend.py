"""The numpy backend of mantissa-rnn, plus the two functions the engine has for this
package. Same signatures, same results; the tests hold one against the other.
"""
import numpy as np

from mantissa_rnn._numpy_backend import *  # noqa: F401,F403


def _sigmoid(v):
    return 1 / (1 + np.exp(-v))


def gru_forward(W, U, b, X, S, A, B, steps, n, d, u):
    np.matmul(X, W.T, out=A)                     # the inputs of all steps at once
    A += b
    for t in range(steps):
        h, a, by_state = S[t], A[t], B[t]
        np.matmul(h, U.T, out=by_state)
        a[:, :2 * u] = _sigmoid(a[:, :2 * u] + by_state[:, :2 * u])
        r, z, m = a[:, :u], a[:, u:2 * u], a[:, 2 * u:]
        m[...] = np.tanh(m + r * by_state[:, 2 * u:])
        S[t + 1] = m + z * (h - m)
    return S


def gru_backward(U, S, dH, A, B, steps, n, u):
    later = 0
    for t in range(steps - 1, -1, -1):
        a, by_state = A[t], B[t]
        r, z, m = a[:, :u].copy(), a[:, u:2 * u].copy(), a[:, 2 * u:].copy()
        g = dH[t] + later                        # gradient of the state after step t
        dm = g * (1 - z) * (1 - m * m)
        a[:, :u] = dm * by_state[:, 2 * u:] * r * (1 - r)
        a[:, u:2 * u] = g * (S[t] - m) * z * (1 - z)
        a[:, 2 * u:] = dm
        by_state[:, :2 * u] = a[:, :2 * u]
        by_state[:, 2 * u:] = dm * r
        later = g * z + by_state @ U
