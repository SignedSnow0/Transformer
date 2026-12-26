# `seq2seq` — Encoder-Decoder Transformer

The [`seq2seq`](../api/simple_transformer/seq2seq/index.html){ target="_blank" } module (`src/seq2seq/mod.rs`) implements a task-agnostic encoder-decoder Transformer with both teacher-forced training (unbatched and padded mini-batched) and graph-free KV-cached autoregressive decoding.

---

## Structs & Parameters

- **[`Seq2SeqConfig`](../api/simple_transformer/seq2seq/struct.Seq2SeqConfig.html){ target="_blank" }** — `vocab_size`, `d_model`, `d_ff`, `n_heads`, `n_encoder_layers`, `n_decoder_layers`, `max_len` (`>= 2`), and `dropout` (`[0, 1)`).
- **[`Seq2SeqEmbeddings`](../api/simple_transformer/seq2seq/struct.Seq2SeqEmbeddings.html){ target="_blank" }** — Learned `token` (`[vocab_size, d_model]`) and `position` (`[max_len, d_model]`) tables plus LayerNorm (`gamma`, `beta`, $\varepsilon = 10^{-5}$). Unlike BERT, there are **no segment embeddings**; source and target each own an independent `Seq2SeqEmbeddings` instance.
- **[`Seq2SeqTransformer`](../api/simple_transformer/seq2seq/struct.Seq2SeqTransformer.html){ target="_blank" }** — Owns `source_embeddings`, `target_embeddings`, `encoder_layers: Vec<Encoder>`, `decoder_layers: Vec<Decoder>`, and an **untied** autoregressive output projection:
  - `output_w`: `[d_model, vocab_size]`, initialized with `normal_init(..., 0.02)`.
  - `output_b`: `[1, vocab_size]`, zeros.
- **[`Seq2SeqKvCache<R>`](../api/simple_transformer/seq2seq/struct.Seq2SeqKvCache.html){ target="_blank" }** — Holds `layers: Vec<DecoderKvCache<R>>`, optional `memory_mask: Option<Tensor<R>>`, `batched: bool`, and `step: usize`.

---

## Teacher-Forced Training Path (On `Graph`)

```mermaid
flowchart LR
    SRC["source_ids<br/>[S] or [B, S]"] --> SE["source_embeddings"]
    SE --> ENC["encoder_layers<br/>(bidirectional MHA + source_mask)"]
    ENC --> MEM["memory<br/>[S, D] or [B, S, D]"]

    TGT["shifted target_ids<br/>[T] or [B, T]"] --> TE["target_embeddings"]
    TE --> DEC["decoder_layers<br/>(causal self-MHA + cross-MHA)"]
    MEM --> DEC
    DEC --> OUT["linear(output_w, output_b)<br/>→ logits [T, V] or [B, T, V]"]
```

### Unbatched vs. Batched Embedding Paths

- **Unbatched (`forward_with_dropout`):** Looks up `[S, D]` token and `[S, D]` position embeddings and combines them in one kernel via `graph.fused_add_layer_norm`.
- **Batched (`forward_batch_with_dropout`):** Looks up `[B, S, D]` token embeddings and `[S, D]` position embeddings, reshapes positions to `[1, S, D]`, adds via broadcast `graph.sum`, and applies `graph.layer_norm` (unfused because of the broadcast axis).
- **Padding masks:** `encode_batch_with_dropout` and `decode_batch_with_dropout` accept an optional `source_mask: Option<&Tensor<R>>` of shape `[B, 1, 1, S]` (`0.0` for valid source tokens, `-1e9` for padding), applied in encoder self-attention and decoder cross-attention.

---

## KV-Cached Autoregressive Inference Path

At evaluation or generation time, the encoder runs once and the decoder steps token-by-token outside `Graph`:

```mermaid
sequenceDiagram
    participant Caller
    participant Graph as Graph (encoder only)
    participant Cache as Seq2SeqKvCache (raw Tensors)

    Caller->>Graph: encode / encode_batch_with_dropout (training=false)
    Graph-->>Caller: memory NodeId ([S, D] or [B, S, D])
    Caller->>Cache: init_kv_cache(graph, memory, source_mask)
    Note over Cache: Precomputes static cross_k and cross_v<br/>for every decoder layer and sets step = 0

    loop Each decode step until SEP or max_len
        Caller->>Cache: decode_step_cached / decode_step_cached_batch(token_ids)
        Note over Cache: 1. target_embeddings.forward_step_tensor (pos = step)<br/>2. Decoder::forward_step_cached appends self_k/self_v<br/>and reuses cached cross_k/cross_v<br/>3. step += 1<br/>4. linear_tensor(..., output_w, output_b)
        Cache-->>Caller: logits Tensor ([1, V] or [B, 1, V])
    end
```

1. **Zero tape growth during decoding:** `target_embeddings.forward_step_tensor`, `Decoder::forward_step_cached`, and `linear_tensor` all execute directly on `numr` tensors without allocating any `Graph::nodes`.
2. **Unified single/batched stepping:** `decode_step_cached(graph, device, token_id, cache)` simply wraps `&[token_id as i64]` and delegates to `decode_step_cached_batch`.
3. **Position tracking:** `Seq2SeqKvCache::step` automatically feeds the current absolute position index into `target_embeddings.forward_step_tensor` (validating `step < max_len`) and increments after each step.
