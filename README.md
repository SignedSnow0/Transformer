# BERT from scratch

A small, readable implementation of the BERT encoder and three end-to-end
examples built directly on a local reverse-mode autograd engine. The tensor
kernels come from the `numr` crate; the model, attention, training loop, and
optimizer are implemented in this repository.

This project is **BERT-only**. It does not implement a Transformer decoder,
causal self-attention, cross-attention, or a sequence-to-sequence demo.

## What is implemented

- Learned token, position, and segment embeddings, followed by LayerNorm and
  dropout
- Bidirectional multi-head self-attention with per-head query/key/value
  projections and concatenated head outputs
- Post-LayerNorm residual encoder blocks with GELU feed-forward networks
- A masked-language-model head with a dense projection, GELU, LayerNorm, and a
  vocabulary projection tied to the token embedding table
- BERT's 80/10/10 masking rule: 80% `[MASK]`, 10% random token, 10% unchanged
- MLM as the only pretraining objective; next-sentence prediction (NSP) is not
  implemented
- AdamW with bias correction, decoupled weight decay, and a linear warmup /
  cosine decay learning-rate schedule
- Device-resident checkpoints, early stopping, and validation-based model
  selection

The encoder follows Devlin et al. (2019). Architecture choices from Vaswani et
al. (2017) are used only where they also apply to BERT (for example scaled
dot-product attention and post-LayerNorm residual blocks).

## Examples

### Masked language modelling

The MLM demo learns a WordPiece vocabulary from English–Italian Tatoeba pairs,
masks tokens in both languages, and predicts the masked tokens from their
bidirectional context.

- Default data: `data/eng-it-full.tsv` (239,245 pairs)
- Default training length: 20,000 steps
- Validation: a fixed sample of up to 512 masked examples
- Checkpoint selection: validation masked-token loss
- Test: a fixed sample of up to 512 masked examples, scored once

The corpus is deduplicated on both the English and Italian text before being
shuffled and split 80/10/10 into train, validation, and test sets. The
vocabulary is learned from the training split only. Test metrics are reported
once, after the best validation checkpoint has been restored.

### SMS spam classification

The spam demo trains a BERT encoder from scratch with a two-class
classification head.

- Default data: `data/sms-spam-full.tsv` (5,574 messages)
- Default training length: 1,000 steps
- Default model: 4 layers, `d_model=128`, `d_ff=512`, 4 heads, `max_len=128`
- Loss: inverse-frequency-weighted cross-entropy
- Decision threshold: chosen on validation to maximize F1

Duplicate messages are removed before a deterministic 80/10/10 split. Training
always runs the requested number of steps. The final weights are scored on the
validation split to choose the threshold, and the test split is scored once with
that threshold, so test data never influences the model or threshold.

The compact default keeps a 1,000-step CPU run practical. BERT-base dimensions
are still available through the capacity flags, but that size needs far more
than 1,000 single-example steps to learn beyond the class prior.

### Fixed-length sequence reversal

The reversal demo shows the encoder performing a supervised, non-autoregressive
task. It reads `[CLS] d1 d2 ... dL [SEP]` and a linear head predicts the reverse
sequence `dL ... d1` at the content positions. No decoder or causal mask is
involved: the model makes one forward pass and classifies every position
independently.

- Data: synthetic sequences of distinct digits, generated from a fixed seed
- Default training length: 5,000 steps
- Default sequence length: 4 content tokens (`--seq-len`)
- Default model: 2 layers, `d_model=64`, 4 heads, `max_len=16`
- Validation: a fixed sample from the synthetic pool, used for checkpoint
  selection
- Test: a disjoint fixed sample, scored once after the best checkpoint is
  restored

This task only works for fixed-length sequences. Reversal with variable lengths
or arbitrary text would need padding/length handling or a decoder, neither of
which is part of this demo. The token classifier is trained from scratch; it
does not reuse the pretrained MLM head.

## Running

CPU backend:

```bash
cargo run --release -- --cpu
cargo run --release -- --cpu --spam
cargo run --release -- --cpu --reverse
```

The binary uses WebGPU when an adapter is available and falls back to CPU
otherwise. Pass `--cpu` to force the CPU backend.

The MLM example defaults to BERT-base dimensions: `d_model=768`, `d_ff=3072`,
12 heads, 12 layers, `max_len=512`, and `dropout=0.1`, with a 30,000-piece
WordPiece vocabulary. The spam example defaults to a compact 4-layer model
(`d_model=128`, `d_ff=512`, 4 heads, `max_len=128`) so its 1,000-step CPU run
learns useful features. The MLM learning rate defaults to `1e-3` with 500
warmup steps; the spam example defaults to `1e-4` with 50 warmup steps. The
reversal demo uses the smaller defaults listed above, a learning rate of
`3e-3`, and 100 warmup steps. For quick experiments, pass a smaller capacity,
fewer steps, or a different corpus:

```bash
cargo run --release -- --cpu --d-model 64 --d-ff 128 --n-heads 4 --layers 2 \
  --max-len 64 data/eng-it-full.tsv 2000
cargo run --release -- --cpu --spam --d-model 64 --d-ff 128 --n-heads 4 \
  --layers 2 --max-len 64 data/sms-spam-full.tsv 500
cargo run --release -- --cpu --reverse --seq-len 4 5000
```

For MLM and spam, the positional arguments are `[DATA_TSV] [STEPS]`; the
reversal demo takes only `[STEPS]`. Capacity flags are `--d-model`, `--d-ff`,
`--n-heads`, `--layers`, `--max-len`, and `--dropout`; `--lr` overrides the peak
learning rate and `--seq-len` sets the reversal length. `--n-heads` must divide
`--d-model`, `--max-len` must be at least four, and reversal requires
`--max-len >= --seq-len + 2`.

## Data

The committed TSVs are described in [`data/README.md`](data/README.md), with
per-corpus provenance, licensing, and citation notes in the companion
`data/*.md` files. The preprocessing filters and source checksums are recorded
there; no network access is needed to run the examples.

## Tests

```bash
cargo test --release
cargo clippy --all-targets -- -D warnings
```

The test suite covers the autograd operations, attention and encoder shapes and
gradients, vocabulary and masking behavior, checkpointing, early stopping, data
splitting, and all three training loops.

## References

1. Devlin, J., Chang, M.-W., Lee, K., and Toutanova, K. 2019.
   [BERT: Pre-training of Deep Bidirectional Transformers for Language
   Understanding](https://aclanthology.org/N19-1423). NAACL-HLT 2019,
   pp. 4171–4186.
2. Vaswani, A., Shazeer, N., Parmar, N., Uszkoreit, J., Jones, L., Gomez,
   A. N., Kaiser, Ł., and Polosukhin, I. 2017.
   [Attention is All You Need](https://arxiv.org/abs/1706.03762). NeurIPS 2017.
3. Tiedemann, J. 2012. [Parallel Data, Tools and Interfaces in
   OPUS](https://aclanthology.org/L12-1246). LREC 2012.
4. Almeida, T. A., Gómez Hidalgo, J. M., and Yamakami, A. 2011.
   [Contributions to the study of SMS spam filtering: new collection and
   results](https://doi.org/10.1145/2034691.2034742). ACM DOCENG 2011.
