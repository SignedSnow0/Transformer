# `bert` — Bidirectional Encoder & MLM Head

The [`bert`](../api/simple_transformer/bert/index.html){ target="_blank" } module (`src/bert/mod.rs`) composes the reusable blocks from `transformer` into a task-agnostic BERT encoder with an optional weight-tied masked-language-model (MLM) head.

---

## Structs & Configuration

- **[`BertConfig`](../api/simple_transformer/bert/struct.BertConfig.html){ target="_blank" }** — `vocab_size`, `d_model`, `d_ff`, `n_heads`, `n_layers`, `max_len`, `dropout`, `tie_word_embeddings`. `validate()` ensures all sizes are `> 0`, `n_heads` divides `d_model`, and `dropout` is in `[0.0, 1.0)`.
- **[`BertEmbeddings`](../api/simple_transformer/bert/struct.BertEmbeddings.html){ target="_blank" }** — Three `TokenEmbedding` tables plus LayerNorm parameters:
  - `token`: `[vocab_size, d_model]`
  - `position`: `[max_len, d_model]`
  - `token_type`: `[2, d_model]` (segments `0` and `1`)
  - `gamma` (ones `[1, d_model]`), `beta` (zeros `[1, d_model]`)
- **[`BertMlmHead`](../api/simple_transformer/bert/struct.BertMlmHead.html){ target="_blank" }** — `dense_w` (`kaiming_init` `[d_model, d_model]`), `dense_b` (`[1, d_model]`), `gamma`/`beta` (`[1, d_model]`), `vocab_w: Option<NodeId>` (`None` when tied, else `kaiming_init` `[d_model, vocab_size]`), and `vocab_b` (`[1, vocab_size]`).
- **[`Bert`](../api/simple_transformer/bert/struct.Bert.html){ target="_blank" }** — Owns `config`, `embeddings`, `layers: Vec<Encoder>`, and `mlm: BertMlmHead`.
- **[`BertOutput`](../api/simple_transformer/bert/struct.BertOutput.html){ target="_blank" }** — Wraps `pub logits: NodeId`.

---

## Forward Pass & Tensor Shapes

`Bert` operates on unbatched `[seq_len, d_model]` sequences:

```mermaid
flowchart TD
    IN["token_ids [S], token_type_ids [S]<br/>positions = graph.positions_tensor(S)"] --> EMB["token + position (graph.sum)<br/>fused_add_layer_norm(..., token_type, gamma, beta, 1e-5)<br/>→ [S, D]"]
    EMB --> DROP["optional Dropout (if training)"]
    DROP --> ENC["n_layers × Encoder<br/>(bidirectional MHA + Post-LN FFN)<br/>→ hidden [S, D]"]
    ENC -->|"encode / spam / reverse"| CLS["Downstream head<br/>(e.g. [CLS] or content slice)"]
    ENC -->|"forward_masked"| GATH["graph.gather_rows(hidden, masked_positions)<br/>→ [M, D]"]
    ENC -->|"forward (full)"| MLM["BertMlmHead:<br/>LinearGelu → optional Dropout → LayerNorm"]
    GATH --> MLM
    MLM --> PROJ["Vocab projection:<br/>Tied: matmul_transpose_b(h, token.table) + vocab_b<br/>Untied: linear(h, vocab_w, vocab_b)<br/>→ logits [M or S, V]"]
```

### Key Implementation Details

1. **Embedding fusion:** Rather than performing two separate additions followed by LayerNorm, `BertEmbeddings` sums `token` and `position` with `graph.sum`, then folds the `token_type` addition directly into `graph.fused_add_layer_norm(..., BERT_LAYER_NORM_EPS)` (`1e-5`).
2. **Masked-position gathering (`forward_masked_with_dropout`):** For MLM training and evaluation, `graph.gather_rows(hidden, masked_positions)` selects only the $M$ masked rows (`[M, d_model]`) **before** `BertMlmHead`, avoiding the expensive `[d_model, vocab_size]` vocabulary projection (30,000 columns in BERT-base) on unmasked tokens.
3. **Weight tying:** When `tie_word_embeddings == true` (used by all examples), `BertMlmHead::vocab_w` is `None`. Instead of transposing the embedding table into a separate node, it invokes `graph.matmul_transpose_b(normalized, self.embeddings.token.table)` followed by `graph.sum(logits, vocab_b)`, so gradients flow directly into `embeddings.token.table`.
4. **Stateless train/eval switching:** There is no mutable `train()` / `eval()` flag on `Bert`. Every `*_with_dropout` method takes `training: bool` and `rng: &mut impl RngExt`. When `training == false`, dropout is skipped and `rng` is never touched; convenience wrappers (`encode`, `forward`, `forward_masked`) pass `training = false` with a dummy local RNG.
5. **Deterministic parameter prefix (`Bert::parameters`):** Parameters are allocated during `Bert::new` in fixed order (`embeddings` $\rightarrow$ `layers[0..n]` $\rightarrow$ `mlm`), forming a contiguous prefix in `Graph::nodes` preserved across `Graph::truncate`.
