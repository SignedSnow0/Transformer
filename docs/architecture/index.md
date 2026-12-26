# Architecture Overview

The crate is organized into five core modules plus the CLI and runnable demos under `src/`, with clear separation between low-level tensor differentiation, reusable neural network layers, model assemblies, on-device optimization, and end-to-end training loops.

```mermaid
flowchart TD
    main["src/main.rs<br/>CLI dispatch & backend selection"]
    examples["bert::examples & seq2seq::reverse<br/>Datasets, splits, training loops"]
    bert["bert<br/>Bert encoder, MLM head, WordPiece/BPE"]
    seq2seq["seq2seq<br/>Seq2SeqTransformer & greedy decoding"]
    transformer["transformer<br/>Embeddings, MHA, Encoder, Decoder, KV cache"]
    training["training<br/>AdamW & warmup/cosine LR schedule"]
    autograd["autograd<br/>Reverse-mode Graph, NodeId, Operation"]
    numr["numr crate<br/>CPU & WebGPU fused tensor kernels"]

    main --> examples
    examples --> bert
    examples --> seq2seq
    examples --> training
    bert --> transformer
    seq2seq --> transformer
    bert --> autograd
    seq2seq --> autograd
    transformer --> autograd
    training --> autograd
    autograd --> numr
```

---

## Module Breakdown

Each module has a dedicated deep-dive page explaining its internal data structures, tensor shapes, forward/backward math, and implementation details, alongside its generated Rustdoc reference:

| Module | Source | Deep Dive | Rustdoc |
| --- | --- | --- | --- |
| **Autograd** | `src/autograd/mod.rs` | [`autograd`](autograd.md) — tape lifecycle, 18 ops, fused kernels, broadcast reduction, device caches | [`autograd`](../api/simple_transformer/autograd/index.html){ target="_blank" } |
| **Transformer blocks** | `src/transformer/` | [`transformer`](transformer.md) — `TokenEmbedding`, `MultiHeadAttention`, `Encoder`, `Decoder`, graph-free `DecoderKvCache` | [`transformer`](../api/simple_transformer/transformer/index.html){ target="_blank" } |
| **BERT model** | `src/bert/mod.rs` | [`bert`](bert.md) — `BertEmbeddings`, encoder stack, masked gathering, weight-tied `BertMlmHead` | [`bert`](../api/simple_transformer/bert/index.html){ target="_blank" } |
| **Tokenization** | `src/bert/encoding.rs` | [`bert::encoding`](encoding.md) — pre-tokenizer, heap-driven WordPiece, BPE, Word vocabularies | [`bert::encoding`](../api/simple_transformer/bert/encoding/index.html){ target="_blank" } |
| **Seq2Seq model** | `src/seq2seq/mod.rs` | [`seq2seq`](seq2seq.md) — teacher-forced training, padding masks, `Seq2SeqKvCache` decoding | [`seq2seq`](../api/simple_transformer/seq2seq/index.html){ target="_blank" } |
| **Training** | `src/training/mod.rs` | [`training`](training.md) — flattened on-device `AdamW`, WebGPU chunking, `LRSchedule` | [`training`](../api/simple_transformer/training/index.html){ target="_blank" } |
| **Examples & CLI** | `src/main.rs`, `src/bert/examples/`, `src/seq2seq/reverse.rs` | [`examples & CLI`](examples-internals.md) — dispatch, `Checkpoint`, `EarlyStopping`, losses, and evaluation loops | [`bert::examples`](../api/simple_transformer/bert/examples/index.html){ target="_blank" } |

---

## Cross-Cutting Design Choices

### Tensor Layout

Reusable layers in `transformer` accept both unbatched **sequence-major** tensors (`[seq_len, d_model]`) and **batched** tensors (`[batch, seq_len, d_model]`), reshaping attention projections to `[n_heads, seq_len, d_head]` or `[batch, n_heads, seq_len, d_head]`.

### Device Residency (CPU & WebGPU)

Both `Graph<R>` and `AdamW<R>` are generic over `numr::runtime::Runtime` (`CpuRuntime` or `WgpuRuntime`):

- Parameters, forward activations, gradients, optimizer moments (`m`, `v`), cached position/causal tensors, and validation checkpoints stay resident on the active device.
- Fused `numr` kernels minimize GPU kernel launches, and `AdamW` chunks element-wise updates at `1 << 20` elements to stay within WebGPU's 65,535-workgroup dispatch limit.
- Autoregressive KV-cached decoding executes completely outside `Graph` on raw `Tensor`s so inference allocates zero autograd nodes.

### Paper Alignment

- The **BERT encoder** follows Devlin et al. (2019): learned token/position/segment embeddings, post-LayerNorm residual blocks, tanh-approximated GELU, weight-tied MLM head, and 80/10/10 masking (MLM only; Next Sentence Prediction is omitted).
- The **encoder-decoder Transformer** follows Vaswani et al. (2017) for scaled dot-product attention, causal masking, encoder-decoder cross-attention, and post-LayerNorm blocks, using learned absolute position embeddings.
