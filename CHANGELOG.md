# Changelog

Release notes for **mantissa-gru**, newest first.

---

## v0.2.0 (January 1, 2027)

- One epoch of the benchmark takes 1.6 s instead of 2.7 on an M4 and peaks at 56 MiB
  instead of 65, with the same loss: the samples of a batch are shared among threads, the
  gates are computed several at a time, and the engine sums the gradient of `U` on the way
  back instead of keeping its operands.
- Needs mantissa-core 0.3.0 and mantissa-rnn 0.2.0; 0.1.0 does not work with that engine.

## v0.1.0 (December 30, 2026)

First version: the `GRU` layer and `LanguageModel`, with a benchmark against PyTorch.
Needs mantissa-core 0.2.13 and mantissa-rnn 0.1.0.
