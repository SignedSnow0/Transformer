# `training` — AdamW Optimizer & LR Schedule

The [`training`](../api/simple_transformer/training/index.html){ target="_blank" } module (`src/training/mod.rs`) provides an on-device **AdamW** optimizer with decoupled weight decay and a **linear warmup + cosine decay** learning-rate schedule.

---

## `AdamW` Architecture & State

[`AdamW<R>`](../api/simple_transformer/training/struct.AdamW.html){ target="_blank" } holds:

- `config: AdamWConfig` — `learning_rate` (`1e-3`), `beta1` (`0.9`), `beta2` (`0.999`), `eps` (`1e-8`), `weight_decay` (`0.01`).
- `parameters: Vec<NodeId>` — Validated at construction to be non-empty and duplicate-free.
- `step: usize` — Monotonic optimizer step counter (starts at `0`).
- `state: Option<AdamWState<R>>` — Lazily initialized on the first `step()` call:
  - `shapes: Vec<Vec<usize>>` and `lengths: Vec<usize>` — Original shape and element count of every parameter.
  - `flat_parameters: Tensor<R>` — Single contiguous 1-D `[total]` vector of all parameters on device.
  - `last_param_ids: Vec<TensorId>` — Tracks the `TensorId` last written to each `graph.nodes[p].data`.
  - `first_moment: Tensor<R>`, `second_moment: Tensor<R>` — Device-resident 1-D `[total]` `f32` buffers ($m$, $v$) initialized to zeros.

---

## Step Execution Pipeline

Every call to `AdamW::step(&mut self, graph: &mut Graph<R>)` stays 100% on-device with zero host transfers:

1. **Lazy initialization (first step only):** Verifies all parameters are `DType::F32`, flattens and concatenates them into `flat_parameters`, and allocates zeroed `first_moment` and `second_moment`.
2. **External-replacement detection:** Compares each `graph.nodes[p].data.id()` against `last_param_ids`:
   - If all IDs match, reuses `state.flat_parameters` directly without re-concatenating parameters.
   - If any tensor was replaced externally (for example by `Checkpoint::restore`), re-flattens and concatenates the live parameters from `graph`.
3. **Gradient gathering:** Flattens each parameter's `node.grad` (allocating a zero slice for parameters whose `grad` is `None` so decoupled weight decay and moment decay still apply) and concatenates them once into `flat_gradient: [total]`.
4. **WebGPU dispatch chunking:** Splits `flat_parameters`, `flat_gradient`, `first_moment`, and `second_moment` into slices of at most `MAX_ELEMENTS_PER_KERNEL = 1 << 20` ($1{,}048{,}576$ elements) so BERT-base (~109M params) stays safely below WebGPU's 65,535-workgroup dispatch limit per dimension.
5. **Decoupled update (`adamw_update_chunk`):** Increments `self.step += 1` and computes per chunk:
   $$
   \begin{aligned}
   m_t &= \beta_1 m_{t-1} + (1 - \beta_1) g_t \\
   v_t &= \beta_2 v_{t-1} + (1 - \beta_2) g_t^2 \\
   \hat{m}_t &= \frac{m_t}{1 - \beta_1^t}, \qquad \hat{v}_t = \frac{v_t}{1 - \beta_2^t} \\
   \theta_t &= (1 - \eta \lambda)\,\theta_{t-1} - \eta \frac{\hat{m}_t}{\sqrt{\hat{v}_t} + \varepsilon}
   \end{aligned}
   $$
   Weight decay multiplies the pre-update parameter $\theta_{t-1}$ directly by $(1 - \eta\lambda)$ instead of adding $\lambda\theta$ into the gradient $g_t$.
6. **Write-back:** Slices `updated` back into each parameter's original shape (`narrow` $\rightarrow$ `reshape` $\rightarrow$ `contiguous`), writes to `graph.nodes[p].data`, and records the new `TensorId` in `last_param_ids`.

`AdamW::zero_grad` simply sets `graph.nodes[p].grad = None` for every tracked parameter without allocating zero tensors.

---

## `LRSchedule` — Warmup & Cosine Decay

[`LRSchedule`](../api/simple_transformer/training/struct.LRSchedule.html){ target="_blank" } (`warmup_steps`, `min_lr_ratio` in `[0, 1]`) computes the 1-based step learning rate in `learning_rate(peak, step, total_steps)`:

- Clamps `step = step.max(1)`, `total_steps = total_steps.max(step)`, and `warmup = warmup_steps.min(total_steps.saturating_sub(1))` so warmup never consumes the entire run.
- **Warmup phase** ($1 \le t \le T_w$):
  $$\eta(t) = \eta_{\text{peak}} \cdot \frac{t}{T_w}$$
- **Cosine decay phase** ($T_w < t \le T$, when $T > T_w + 1$):
  $$\text{progress} = \min\!\left(1,\; \frac{t - T_w}{T - T_w}\right), \qquad \eta(t) = \eta_{\text{peak}} \cdot \left(r_{\min} + (1 - r_{\min}) \cdot \frac{1 + \cos(\pi \cdot \text{progress})}{2}\right)$$

At $t = 1$ (with warmup), $\eta = \eta_{\text{peak}} / T_w$; at $t = T_w$, $\eta = \eta_{\text{peak}}$; at $t = T$, $\eta = \eta_{\text{peak}} \cdot r_{\min}$.
