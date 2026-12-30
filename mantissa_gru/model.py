"""The language model of mantissa-rnn with gated recurrent units."""
from __future__ import annotations

import mantissa_rnn

from . import _numpy_backend
from .layers import GRU

__all__ = ["LanguageModel"]


class LanguageModel(mantissa_rnn.LanguageModel):
    """Embedding -> one or more GRU layers -> Dense logits over the vocabulary.
    Arguments and methods are those of :class:`mantissa_rnn.LanguageModel`."""

    cell = GRU
    numpy_backend = _numpy_backend

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        if not hasattr(self._backend, "gru_forward"):
            raise RuntimeError("mantissa >= 0.2.13 required for GRU layers — "
                               "run: pip install --upgrade mantissa-core")

    def fit(self, tokens, epochs: int = 1, batch_size: int = 32, seq_len: int = 64,
            lr: float = 0.004, *args, **kwargs):
        """As in mantissa-rnn, with half its learning rate: at 0.008 a GRU of 256 units
        learns faster at first and falls apart in the fifth epoch."""
        return super().fit(tokens, epochs, batch_size, seq_len, lr, *args, **kwargs)
