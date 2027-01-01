# mantissa-gru

![License](https://img.shields.io/badge/license-MIT-blue.svg)
![Python](https://img.shields.io/badge/python-3.9%2B-3776AB.svg)
[![Engine](https://img.shields.io/badge/engine-mantissa-00599C.svg)](https://github.com/tekinertekin/mantissa)

**A gated recurrent unit and a character-level language model on the
[mantissa](https://github.com/tekinertekin/mantissa) C engine.**

The simple recurrent network of
[mantissa-rnn](https://github.com/tekinertekin/mantissa-rnn) overwrites its whole memory
at every step. The gated recurrent unit of Cho et al. (2014) learns what to overwrite:

```
r = sigmoid(W_r x + U_r h + b_r)          how much of the state to look at
z = sigmoid(W_z x + U_z h + b_z)          how much of it to keep
m = tanh(W_m x + r * (U_m h) + b_m)       what to write
h = (1 - z) * m + z * h
```

Embeddings, text tools and the training loop come from mantissa-rnn; this package adds
the cell.

## Install

```sh
pip install mantissa-gru
```

This pulls [mantissa-core](https://github.com/tekinertekin/mantissa), the C engine, as a
prebuilt wheel. The benchmark also needs PyTorch and a checkout of this repository.

## Quickstart

```sh
python -m mantissa_rnn.text download      # 1.1 MB; nothing downloads by itself
```

```python
from mantissa_rnn import text
from mantissa_gru import LanguageModel

corpus = text.tiny_shakespeare()
vocab = text.CharVocab(corpus)            # 65 characters <-> ids
tokens = vocab.encode(corpus)

model = LanguageModel(len(vocab), embed_dim=64, units=256)
model.fit(tokens[:1_000_000], epochs=8, verbose=True)

print(model.loss(tokens[1_000_000:]))     # nats per character on unseen text
print(vocab.decode(model.generate(vocab.encode("ROMEO:"), 400, temperature=0.6)))
```

The methods are those of `mantissa_rnn.LanguageModel`. `GRU` is an ordinary mantissa-nn
layer over `(steps, batch, features)` arrays.

## How it works

- **The reset gate multiplies the product `U_m h`, not `h`.** That is the form of cuDNN
  and PyTorch. The three products with the state become one, with the weights stacked.
- **The inputs of all steps are known beforehand**, so their three products run as one
  batch over the whole sequence. Only the product with the state is done step by step.
- **Backward** walks the steps in reverse inside the memory of the gates. The weight
  gradient of `U` is summed every 256 rows on the way, so the products behind it need not be
  kept for the whole sequence; the one of `W` is a dense backward pass at the end.

## Results

Tiny Shakespeare, 1,003,854 characters for training, the last tenth of the text for the
test loss in nats per character. Adam.

**Against the simple network**, eight epochs, learning rate 0.008, three seeds:

| model | parameters | test loss |
|---|--:|--:|
| GRU, 143 units | 102,752 | **1.559 ± 0.006** |
| RNN, 256 units | 103,041 | 1.588 ± 0.009 |

With 256 units (267,393 parameters) and the default rate of 0.004 the GRU reaches 1.486,
the mean of two seeds.

**Against PyTorch**, one epoch, 256 units, the same initial weights and batches, five
seeds:

| engine | one epoch | peak memory | test loss |
|---|--:|--:|--:|
| mantissa | **1.6 s** | **56 MiB** | 1.652 ± 0.007 |
| this package's numpy backend | 6.0 s | 65 MiB | 1.652 ± 0.007 |
| PyTorch 2.8 | 5.6 s | 313 MiB | 1.652 ± 0.007 |

![One epoch, peak memory and test loss of the three engines](https://raw.githubusercontent.com/tekinertekin/mantissa-gru/main/assets/benchmark.png)

Apple M4, learning rate 0.004, each run a process of its own in random order;
`python -m bench.speed` repeats it.

A rate of 0.008 is better for a single epoch (1.618 in all three engines), but over eight
epochs it is too high for 256 units: the loss climbs again from the fourth epoch on, here
and in PyTorch alike.

## References

- Cho et al. (2014), "Learning Phrase Representations using RNN Encoder-Decoder for
  Statistical Machine Translation", EMNLP
  ([arXiv:1406.1078](https://arxiv.org/abs/1406.1078))
- Saxe, McClelland & Ganguli (2014), "Exact Solutions to the Nonlinear Dynamics of
  Learning in Deep Linear Neural Networks", ICLR
  ([arXiv:1312.6120](https://arxiv.org/abs/1312.6120))
- Werbos (1990), "Backpropagation Through Time: What It Does and How to Do It",
  *Proceedings of the IEEE* 78(10)

The text is the "Tiny Shakespeare" file of Karpathy's
[char-rnn](https://github.com/karpathy/char-rnn).

## The mantissa family

Part of the **mantissa** family: a low-precision engine written in C, with small
Python packages built on top. ⭐ marks where you are.

- [mantissa](https://github.com/tekinertekin/mantissa) — low-precision neural-network engine in C (the core)
  - [mantissa-perceptron](https://github.com/tekinertekin/mantissa-perceptron) — perceptron & ADALINE, the linear classics
  - [mantissa-nn](https://github.com/tekinertekin/mantissa-nn) — shared neural-net primitives (layers, engine binding)
    - [mantissa-cnn](https://github.com/tekinertekin/mantissa-cnn) — convolutional networks for images
      - [mantissa-auto-encoder](https://github.com/tekinertekin/mantissa-auto-encoder) — autoencoders for denoising & super-resolution
      - [mantissa-interpret](https://github.com/tekinertekin/mantissa-interpret) — CNN interpretability (occlusion, saliency, Grad-CAM)
      - [mantissa-embed](https://github.com/tekinertekin/mantissa-embed) — CNN metric learning (image embeddings for similarity & retrieval)
    - [mantissa-mlp](https://github.com/tekinertekin/mantissa-mlp) — multilayer perceptrons, fully-connected nets
    - [mantissa-rnn](https://github.com/tekinertekin/mantissa-rnn) — a simple recurrent network for sequences
      - ⭐ **mantissa-gru** — a gated recurrent unit *(you are here)*

## License

MIT — © Tekin Ertekin.
