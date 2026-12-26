# `autograd` — Reverse-Mode Computational Graph

The [`autograd`](../api/simple_transformer/autograd/index.html){ target="_blank" } module (`src/autograd/mod.rs`) implements a tape-based reverse-mode automatic differentiation engine generic over any `numr` runtime (`CpuRuntime` or `WgpuRuntime`).

---

## Core Data Structures

- **`NodeId = usize`** — Index into `Graph::nodes`, returned by every builder method.
- **`Node<R>`** — One entry on the tape:
  - `data: Tensor<R>` — Forward pass output tensor on the active device.
  - `grad: Option<Tensor<R>>` — Lazily allocated accumulated gradient (`None` until first upstream contribution).
  - `op: Option<Operation<R>>` — Producing operation (`None` for leaf variables or nodes built inside `no_grad`).
- **`Graph<R>`** — Owns the tape (`nodes: Vec<Node<R>>`), `grad_enabled: bool`, and two lazily grown on-device caches:
  - `cached_positions: Option<Tensor<R>>` — 1-D `i64` tensor `[0, 1, ..., cap - 1]` (`cap >= 16`).
  - `cached_causal_mask: Option<Tensor<R>>` — `[1, cap, cap]` `f32` additive upper-triangular mask (`0.0` for `col <= row`, `-1e9` for `col > row`).

---

## Tape Lifecycle & Memory Reuse

```mermaid
flowchart LR
    P["1. Register parameters<br/>nodes[0..base_len]<br/>(op = None)"] --> F["2. Forward pass<br/>push_node appends intermediates<br/>nodes[base_len..]"]
    F --> B["3. backward_with_grad<br/>walk output..=0 in reverse<br/>accumulate into Node::grad"]
    B --> O["4. AdamW::step & zero_grad<br/>update nodes[0..base_len]"]
    O --> T["5. Graph::truncate(base_len)<br/>drop intermediates,<br/>keep params & device caches"]
    T --> F
```

1. **Parameter prefix:** Model weights are registered first via `Graph::variable`, which always inserts a leaf node (`op: None`). They occupy a contiguous prefix `nodes[0..base_len]`.
2. **Forward tape recording:** Operations call `push_node(data, op)`, which stores `op` only when `grad_enabled == true`. Operations with backward payloads (`Dropout`, `EmbeddingLookup`, `Reshape`, `FusedAddLayerNorm`, `Concat`) also skip constructing those payloads when `grad_enabled == false`.
3. **Evaluation mode (`Graph::no_grad`):** Temporarily sets `grad_enabled = false`, executes a closure, and restores the prior flag (nestable).
4. **Graph reuse (`Graph::truncate(base_len)`):** After each training or evaluation step, all intermediate nodes are dropped while keeping model parameters, `cached_positions`, and `cached_causal_mask` resident on the device.

---

## Backward Pass & Broadcast Reduction

`Graph::backward_with_grad(output, seed_grad)` writes `Some(seed_grad)` into `nodes[output].grad` and iterates `for i in (0..=output).rev()`:

- Nodes with `grad == None` or `op == None` are skipped.
- Gradients are accumulated lazily via `accumulate_grad`: the first contribution is stored directly (`Some(grad)`), avoiding zero-tensor initialization; subsequent contributions add into the existing tensor.
- Whenever a forward op broadcast an input (such as bias addition or batched matrix multiplication), `reduce_broadcast(grad, target_shape)` reduces the gradient back to `target_shape`:
  1. Fast path returns `grad.clone()` if shapes already match.
  2. Leading extra axes are summed out along axis `0` (`sum(&[0], false)`).
  3. Any axis where `target_dim == 1` and `grad_dim > 1` is summed with `keepdim = true`.

---

## `Operation` Reference (Forward, Kernels & Backward)

Let $G = \partial L / \partial y$ denote the upstream gradient at the current node.

| Variant | Forward (`numr` kernel / op) | Cached for backward | Backward derivative |
| --- | --- | --- | --- |
| `Sum(a, b)` | `a.add(b)` | — | $\text{reduce}(G, a)$, $\text{reduce}(G, b)$ |
| `AddConst(a)` | `a.add(constant)` (e.g. masks) | — | $\text{reduce}(G, a)$ only; constant gets no gradient |
| `Mul(a, b)` | `a.mul(b)` | — | $\text{reduce}(G \odot b, a)$, $\text{reduce}(a \odot G, b)$ |
| `MulScalar(a, s)` | `a.mul_scalar(s)` | `s: f64` | $G \cdot s$ |
| `MatMul(a, b)` | `a.matmul(b)` on last 2 dims | — | $\text{reduce}(G b^\top, a)$, $\text{reduce}(a^\top G, b)$ |
| `MatMulTransposeB(a, b)` | `a.matmul(&b^T)` | — | $\text{reduce}(G b, a)$, $\text{reduce}(G^\top a, b)$ |
| `Linear(x, w, b)` | `client.matmul_bias` (flattens leading dims if rank > 2) | — | $G_{2\text{D}} w^\top$, $x_{2\text{D}}^\top G_{2\text{D}}$, $\sum_0 G_{2\text{D}}$ |
| `LinearGelu(x, w, b)` | `client.matmul_bias_activation(..., GELU)` | — | `client.matmul_bias_activation_bwd(..., GELU)` |
| `SoftMax(a)` | `a.softmax(-1)` | — *(reuses node `data`)* | `client.softmax_bwd(&G, softmax_out, -1)` |
| `Gelu(a)` | `a.gelu()` (tanh approx.) | — | Explicit derivative of $0.5x(1+\tanh(\sqrt{2/\pi}(x+0.044715x^3)))$ |
| `Dropout(a, mask)` | Host RNG inverted mask (`0` or $\frac{1}{1-p}$), `a.mul(&mask)` | `mask: Tensor<R>` | $G \odot \text{mask}$ (short-circuits when $p = 0$) |
| `EmbeddingLookup(t, idx, shape)` | `client.embedding_lookup(&t, &idx_1d)` | `flat_indices`, `index_shape` | On-device `client.scatter_reduce(..., Sum, include_self)` into `nodes[t].grad` |
| `Transpose(a, d0, d1)` | `a.transpose(d0, d1).contiguous()` | `d0`, `d1` | `G.transpose(d0, d1).contiguous()` |
| `Reshape(a, in_shape)` | `ensure_contiguous(a).reshape(out)` | `input_shape` | `ensure_contiguous(G).reshape(&input_shape)` |
| `Narrow(a, dim, off, len)` | `a.narrow(dim, off, len).contiguous()` | `dim`, `off`, `len` | Pads `G` with zero tensors before/after along `dim` via `Tensor::cat` |
| `LayerNorm(x, g, b, eps)` | `client.layer_norm(x, g_1d, b_1d, eps)` | `eps` | `client.fused_add_layer_norm_bwd(&G, x, g_1d, b_1d, eps)` |
| `FusedAddLayerNorm(x, r, g, b, eps, pre)` | `client.fused_add_layer_norm` $\rightarrow (\text{out}, x+r)$ | `eps`, `pre_norm` | `fused_add_layer_norm_bwd` on `pre_norm`; sends $d_{\text{pre}}$ to both `x` and `r` |
| `Concat(inputs, dim)` | `Tensor::cat(&tensors, dim)` | `inputs`, `dim` | Slices `G` back with `narrow(dim, offset, len)` per input |

!!! note "Bias and normalization shape normalization"
    Private helper `as_1d(tensor, len)` lets biases, $\gamma$, and $\beta$ parameters be stored as `[1, N]` or `[N]` while always passing 1-D `[N]` tensors to `numr`'s fused kernels, and reshaping their gradients back during backward.

---

## Utility Helpers on `Graph`

- **`positions_tensor(device, len)`** — Returns a `[len]` `i64` tensor `[0..len)` sliced from `cached_positions` (rebuilding only if `len` exceeds current capacity).
- **`causal_mask_tensor(device, len, batched)`** — Slices `[1, len, len]` (unbatched) or reshapes to `[1, 1, len, len]` (batched) from `cached_causal_mask`.
- **`gather_rows(x, positions)`** — Validates `x` is 2-D `[rows, width]`, converts `positions` to 1-D `i64`, and delegates to `embedding_lookup` so gradients scatter-add back to the selected rows. Used by `Bert::forward_masked_with_dropout` to project only masked token positions.

Loss functions are intentionally **not** part of `autograd`; each task computes its own loss and seed gradient on device and passes the seed to [`Graph::backward_with_grad`](../api/simple_transformer/autograd/struct.Graph.html){ target="_blank" }.
