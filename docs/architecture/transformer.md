# `transformer` — Attention, Embeddings & Layers

The [`transformer`](../api/simple_transformer/transformer/index.html){ target="_blank" } module (`src/transformer/embedding.rs` and `src/transformer/mod.rs`) implements the reusable neural network building blocks shared by both `bert` and `seq2seq`.

!!! info "Single-block naming convention"
    There are no separate `FeedForward`, `EncoderLayer`, or `DecoderLayer` structs. Both [`Encoder`](../api/simple_transformer/transformer/struct.Encoder.html){ target="_blank" } and [`Decoder`](../api/simple_transformer/transformer/struct.Decoder.html){ target="_blank" } represent **one** post-LayerNorm Transformer block with an inlined two-layer GELU feed-forward network. Full stacks are held as `Vec<Encoder>` / `Vec<Decoder>` in `Bert` and `Seq2SeqTransformer`.

---

## Parameter Initialization

Parameter initialization in `src/transformer/mod.rs` uses a process-wide lazily initialized `StdRng` seeded once with `DEFAULT_INIT_SEED = 0x5EED_5EED` behind `INIT_RNG: Mutex<Option<StdRng>>`:

- **`normal_init(size, std)`** — Box-Muller Gaussian sampling $\mathcal{N}(0, \text{std}^2)$, using both `cos` and `sin` outputs per uniform pair (clamping $u_1 \ge \text{f32::MIN\_POSITIVE}$).
- **`kaiming_init(size, fan_in)`** — He normal initialization calling `normal_init(size, (2.0 / fan_in).sqrt())`.
- **`LAYER_NORM_EPS = 1e-5`** — Used across all encoder/decoder LayerNorm blocks.

---

## `TokenEmbedding`

Defined in `src/transformer/embedding.rs` and re-exported as [`transformer::TokenEmbedding`](../api/simple_transformer/transformer/embedding/struct.TokenEmbedding.html){ target="_blank" }:

- **Parameters:** `table: NodeId` of shape `[vocab_size, d_model]`, initialized with `normal_init(..., 1.0 / sqrt(d_model))`.
- **`forward(graph, device, token_ids)`** — Validates IDs `< vocab_size`, uploads 1-D `i64` `[seq_len]`, calls `graph.embedding_lookup` $\rightarrow$ `[seq_len, d_model]`.
- **`forward_tensor(graph, indices)`** — Accepts an already-on-device `[seq_len]` or `[batch, seq_len]` index tensor $\rightarrow$ `[seq_len, d_model]` or `[batch, seq_len, d_model]`.

---

## `MultiHeadAttention`

[`MultiHeadAttention`](../api/simple_transformer/transformer/struct.MultiHeadAttention.html){ target="_blank" } stores unified `[d_model, d_model]` projections (`w_q`, `w_k`, `w_v`, `w_o`, initialized via `kaiming_init`) and `[1, d_model]` zero biases (`b_q`, `b_k`, `b_v`, `b_o`), with `d_head = d_model / n_heads`.

### Graph-Based Forward Pass (Training & Full-Sequence Eval)

`forward_attention_masked` handles bidirectional self-attention (`causal = false`), causal self-attention (`causal = true`), and cross-attention (`query != memory`), in both unbatched (`[L, D]`) and batched (`[B, L, D]`) layouts:

$$
\text{Attention}(Q, K, V) = \text{softmax}\!\left(\frac{Q K^\top}{\sqrt{d_{\text{head}}}} + M_{\text{causal}} + M_{\text{pad}}\right) V
$$

| Step | Unbatched shape | Batched shape | Graph op |
| --- | --- | --- | --- |
| Input `query` / `memory` | `[Q, D]` / `[M, D]` | `[B, Q, D]` / `[B, M, D]` | — |
| Linear projections | `[Q, D]`, `[M, D]` | `[B, Q, D]`, `[B, M, D]` | `graph.linear` |
| Split heads | `[H, Q, d_h]`, `[H, M, d_h]` | `[B, H, Q, d_h]`, `[B, H, M, d_h]` | `reshape` + `transpose_dims` |
| Raw scores $QK^\top$ | `[H, Q, M]` | `[B, H, Q, M]` | `matmul_transpose_b` |
| Scale by $1/\sqrt{d_h}$ | `[H, Q, M]` | `[B, H, Q, M]` | `mul_scalar` |
| Causal & padding masks | `[H, Q, M]` | `[B, H, Q, M]` | `add_const` (`[1,Q,Q]` / `[1,1,Q,Q]`, `[B,1,1,M]`) |
| Softmax + optional dropout | `[H, Q, M]` | `[B, H, Q, M]` | `softmax` + `dropout` |
| Context $P V$ | `[H, Q, d_h]` | `[B, H, Q, d_h]` | `matmul` |
| Merge heads | `[Q, D]` | `[B, Q, D]` | `transpose_dims` + `reshape` |
| Output projection | `[Q, D]` | `[B, Q, D]` | `graph.linear` |

---

## `Encoder` and `Decoder` Blocks

Both blocks use **post-LayerNorm** residual connections via `graph.fused_add_layer_norm` and a fused `graph.linear_gelu` $\rightarrow$ `graph.linear` FFN (`d_model -> d_ff -> d_model`, both weights initialized with `kaiming_init`):

```mermaid
flowchart LR
    subgraph Enc["Encoder (16 params)"]
        E0["x"] --> E1["Bidirectional MHA<br/>(optional pad mask)"]
        E1 --> E2["Dropout → Fused Add + LN"]
        E2 --> E3["LinearGelu → Linear"]
        E3 --> E4["Dropout → Fused Add + LN"]
    end

    subgraph Dec["Decoder (26 params)"]
        D0["x"] --> D1["Causal Self-MHA<br/>(causal mask only)"]
        D1 --> D2["Dropout → Fused Add + LN"]
        D2 --> D3["Cross-MHA<br/>(K, V = memory, pad mask)"]
        D3 --> D4["Dropout → Fused Add + LN"]
        D4 --> D5["LinearGelu → Linear"]
        D5 --> D6["Dropout → Fused Add + LN"]
    end

    E4 -.->|"encoder memory"| D3
```

Notice that inside `Decoder::forward_masked_with_dropout`, causal self-attention applies only the causal triangular mask, while `memory_mask` (the source padding mask) is applied only in cross-attention.

---

## Graph-Free KV-Cached Inference Path

Autoregressive decoding does **not** push nodes onto `Graph`. Instead, [`DecoderKvCache`](../api/simple_transformer/transformer/struct.DecoderKvCache.html){ target="_blank" } and the `*_cached` methods borrow `&Graph<R>` immutably solely to read parameter tensors (`&graph.nodes[id].data`), executing directly through raw `Tensor` operations and `numr` fused kernels (`linear_tensor`, `linear_gelu_tensor`, `fused_add_layer_norm_tensor`).

### Cache Structure (`DecoderKvCache<R>`)

- `self_k: Option<Tensor<R>>`, `self_v: Option<Tensor<R>>` — Growing decoder self-attention cache: `[H, past_len, d_h]` (unbatched) or `[B, H, past_len, d_h]` (batched).
- `cross_k: Tensor<R>`, `cross_v: Tensor<R>` — Static encoder cross-attention projections: `[H, src_len, d_h]` or `[B, H, src_len, d_h]`.

### Execution Flow

1. **Initialization (`Decoder::init_kv_cache`):** Projects encoder `memory` once via `cross_attn.project_kv_heads` to populate `cross_k` and `cross_v`; sets `self_k = None, self_v = None`.
2. **Per-step decode (`Decoder::forward_step_cached`):** Given single-step input `x` of shape `[1, D]` or `[B, 1, D]`:
   - Projects `(new_k, new_v)` from `x` via `self_attn.project_kv_heads`.
   - Appends along sequence axis (`cat_dim = 1` unbatched, `2` batched) via `Tensor::cat` to form `all_k`/`all_v` of length `t + 1`, updating `cache.self_k`/`cache.self_v`.
   - Computes `self_attn.forward_step_with_kv(graph, x, &all_k, &all_v, None)` — no causal mask is needed because the cache only contains positions `0..=t`.
   - Applies `fused_add_layer_norm_tensor`, runs `cross_attn.forward_step_with_kv` against the precomputed `cache.cross_k`/`cache.cross_v` (with optional `memory_mask`), applies `fused_add_layer_norm_tensor`, then runs the graph-free `linear_gelu_tensor` $\rightarrow$ `linear_tensor` $\rightarrow$ `fused_add_layer_norm_tensor` FFN.
