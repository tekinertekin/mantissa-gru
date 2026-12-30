import numpy as np
import pytest

from mantissa_gru import GRU, LanguageModel

ABC = np.tile(np.arange(5), 200)


def small(**kw):
    return LanguageModel(5, embed_dim=8, units=16, **kw)


def test_learns_a_cycle_and_continues_it():
    model = small().fit(ABC, epochs=20, batch_size=4, seq_len=10, lr=0.01)
    assert isinstance(model.layers[1], GRU)
    assert model.history_["loss"][-1] < 0.05 < model.history_["loss"][0]
    np.testing.assert_array_equal(model.generate([3, 4], 7, temperature=0), [0, 1, 2, 3, 4, 0, 1])


def test_backends_agree():
    a, b = (small(layers=2, backend=name).fit(ABC, batch_size=4, seq_len=7)
            for name in ("mantissa", "numpy"))
    assert a.history_["loss"][0] == pytest.approx(b.history_["loss"][0], abs=1e-4)
    np.testing.assert_allclose(a.layers[1].U, b.layers[1].U, atol=1e-4)


def test_same_seed_same_model():
    a, b = (small(seed=3).fit(ABC, batch_size=4) for _ in range(2))
    np.testing.assert_array_equal(a.layers[1].U, b.layers[1].U)
    np.testing.assert_array_equal(a.generate([0], 20, seed=1), b.generate([0], 20, seed=1))


def test_fit_takes_the_arguments_of_the_simple_network():
    a = small().fit(ABC, 2, 4, 7, 0.01, 0.5)
    b = small().fit(ABC, epochs=2, batch_size=4, seq_len=7, lr=0.01, clip=0.5)
    np.testing.assert_array_equal(a.layers[1].U, b.layers[1].U)


def test_an_old_engine_is_named(monkeypatch):
    import mantissa
    monkeypatch.delattr(mantissa.Session, "gru_forward")
    with pytest.raises(RuntimeError, match="0.2.13"):
        small()
