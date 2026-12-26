# Transformers from Scratch

**`simple_transformer`** is a small, readable Rust implementation of a **BERT encoder**, a full **encoder-decoder Transformer**, a local **reverse-mode autograd engine**, and four end-to-end runnable training examples.

Tensor kernels are provided by the [`numr`](https://crates.io/crates/numr) crate (with WebGPU and CPU backends); the autograd graph, attention layers, embeddings, tokenizers, AdamW optimizer, and training loops are implemented directly in this repository.

---

## Highlights

- **Reverse-mode autograd** — Computational graph (`Graph`, `NodeId`, `Operation`) with fused `numr` kernels (`matmul_bias`, `matmul_bias_activation`, `fused_add_layer_norm`, `layer_norm`, `gelu`, `softmax_bwd`) to minimize kernel launches on CPU and WebGPU.
- **BERT encoder** — Learned token, position, and segment embeddings, bidirectional multi-head self-attention, post-LayerNorm residual blocks, GELU feed-forward networks, weight-tied MLM head, and BERT's 80/10/10 masking rule.
- **Encoder-decoder Transformer** — Separate source/target embeddings, causal self-attention with an additive triangular mask, encoder-decoder cross-attention, teacher-forced training, and batched KV-cached greedy autoregressive decoding.
- **On-device training utilities** — AdamW with decoupled weight decay, bias correction, linear warmup + cosine decay learning-rate schedule, device-resident checkpoints, and early stopping.
- **Four self-contained examples** — Variable-length `--seq2seq` reversal, bilingual English–Italian masked language modeling, SMS `--spam` classification, and encoder-only fixed-length `--reverse`, with committed corpora requiring zero network downloads.

## Quickstart

Run any of the four examples with Cargo (pass `--cpu` to force the CPU backend instead of WebGPU):

```bash
# Masked language modeling on English–Italian Tatoeba pairs (default)
cargo run --release -- --cpu

# Variable-length digit reversal with the full encoder-decoder Transformer
cargo run --release -- --cpu --seq2seq

# SMS ham/spam classification with a 4-layer BERT encoder
cargo run --release -- --cpu --spam

# Fixed-length digit reversal with a non-autoregressive BERT encoder
cargo run --release -- --cpu --reverse
```

## Documentation Map

| Section | What you'll find |
| --- | --- |
| [Getting Started](getting-started.md) | CLI flags, capacity overrides, backend selection, tests, and local doc builds |
| [Architecture Overview](architecture/index.md) | Crate module layout, data flow, and CPU/WebGPU execution model |
| [Module Deep Dives](architecture/autograd.md) | Detailed workings of [`autograd`](architecture/autograd.md), [`transformer`](architecture/transformer.md), [`bert`](architecture/bert.md), [`bert::encoding`](architecture/encoding.md), [`seq2seq`](architecture/seq2seq.md), [`training`](architecture/training.md), and [`examples & CLI`](architecture/examples-internals.md) |
| [Examples](examples.md) | Detailed breakdown of all four runnable demos and quick-experiment commands |
| [Datasets & Provenance](datasets.md) | Committed TSV corpora, filtering, deduplication, checksums, and citations |
| [Rustdoc API Reference](api/simple_transformer/index.html){ target="_blank" } | Auto-generated type, module, and source-code reference from `cargo doc` |
