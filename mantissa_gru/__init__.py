"""mantissa-gru: a gated recurrent unit and a character-level language model on the
mantissa C engine.

>>> from mantissa_rnn import text
>>> from mantissa_gru import LanguageModel
>>> corpus = text.tiny_shakespeare()
>>> vocab = text.CharVocab(corpus)
>>> model = LanguageModel(len(vocab)).fit(vocab.encode(corpus))
>>> print(vocab.decode(model.generate(vocab.encode("ROMEO:"), 200)))
"""
from .layers import GRU
from .model import LanguageModel

__version__ = "0.2.0"
__all__ = ["GRU", "LanguageModel"]
