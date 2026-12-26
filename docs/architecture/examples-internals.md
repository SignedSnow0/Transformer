# `examples` & CLI — Training Loops and Evaluation

This page documents how the CLI entry point ([`src/main.rs`](../api/simple_transformer/fn.main.html){ target="_blank" }), shared training helpers ([`bert::examples`](../api/simple_transformer/bert/examples/index.html){ target="_blank" }), and all four end-to-end example pipelines work internally.

---

## Entry Point (`src/main.rs`)

`main()` parses mode flags (`--spam`, `--reverse`, `--seq2seq`, rejecting combinations) and `--cpu`, checks `numr::runtime::wgpu::is_wgpu_available()`, prints a fallback notice to `stderr` if no WebGPU adapter is present, and dispatches one of four generic runners parameterized by either `<WgpuRuntime>(&WgpuDevice::new(0))` or `<CpuRuntime>(&CpuDevice::new())`:

- `bert::examples::run_mlm`
- `bert::examples::run_spam`
- `bert::examples::run_reverse`
- `seq2seq::reverse::run_seq2seq_reverse`

---

## Shared Infrastructure (`src/bert/examples/mod.rs`)

All four examples share a common set of utilities:

- **`ExampleArgs` & `ModelCapacity`:** Parses `--flag VALUE` and `--flag=VALUE` options (`--d-model`, `--d-ff`, `--n-heads`, `--layers`, `--max-len`, `--dropout`, `--lr`, `--batch-size`, `--seq-len`) plus positional `[DATA_TSV] [STEPS]` (corpus demos) or `[STEPS]` (synthetic demos), applying task-specific default capacities and validating constraints (`max_len >= 4`, `n_heads | d_model`, `dropout in [0, 1)`).
- **`Checkpoint<R>`:** `capture` deep-clones each parameter tensor on device (`data.clone_deep()`); `restore` writes snapshots back into `graph.nodes` (which `AdamW` automatically detects via `TensorId`).
- **`EarlyStopping`:** Tracks `best_loss` and `stale_validations`. `observe(loss, min_delta, patience)` reports `(improved, should_stop)` where improvement requires `loss + min_delta < best_loss`.
- **`split_train_validation_test`:** Deterministic Fisher-Yates shuffle followed by an 80 / 10 / 10 split (guaranteeing at least 1 validation and 1 test item when `total >= 3`).
- **`reservoir_sample`:** Algorithm R uniform sampling without replacement, used to cap the MLM vocabulary training corpus (`20,000` pairs) and MLM evaluation sets (`512` examples).

---

## Inside Each Example Pipeline

=== "MLM (`bert/examples/mlm.rs`)"

    1. **Load & deduplicate:** Reads `english<TAB>italian` TSV, strips BOM/comments, and drops any pair whose English **or** Italian text was already seen (`deduplicate_pairs`). Splits 80/10/10 with seed `23`.
    2. **Vocabulary:** Reservoir-samples up to `20,000` training pairs (seed `21`) and builds a `30,000`-piece `WordPiece` `BertVocab`.
    3. **Input packing:** Formats `[CLS] English [SEP] Italian [SEP]` with `token_type_ids = 0` on the English segment (including `[CLS]` and first `[SEP]`) and `1` on the Italian segment. Truncates to `max_len - 3` by splitting budget evenly and redistributing unused slots to English first, then Italian. Encoded training pairs are lazily cached per index.
    4. **80/10/10 masking (`apply_token_mask`):** Selects each `vocab.is_maskable` position with probability `0.15` (forcing at least 1 position if none selected): 80% `[MASK]`, 10% uniform random non-special token ID, 10% unchanged.
    5. **Loss & step:** Runs `model.forward_masked_with_dropout` (`[M, V]`), computes on-device `log_softmax(-1)` cross-entropy and seed gradient `(softmax - one_hot) / M`, backpropagates, updates via `AdamW`, and calls `graph.truncate(base_len)`.
    6. **Validation & Top-5 metrics:** Evaluates up to `512` fixed validation examples (seed `101`) every `steps.div_ceil(20)` steps with `Checkpoint` + `EarlyStopping` (`patience = 8`, `min_delta = 1e-4`), restores the best checkpoint, and scores up to `512` test examples once. Top-5 accuracy runs `5` iterative `argmax` rounds on device, masking each picked class by subtracting `1e9`.

=== "SMS Spam (`bert/examples/spam.rs`)"

    1. **Load & deduplicate:** Parses `ham|spam<TAB>text`, deduplicates on exact message text, splits 80/10/10 (seed `23`), and builds a `WordPiece` vocab from training messages only.
    2. **Head (`SpamHead`):** Registered right after `Bert` parameters (`weight: [d_model, 2]` initialized $\mathcal{N}(0, 0.02)$, zero `bias: [1, 2]`). Extracts row `0` (`[CLS]`) via `graph.narrow(hidden, 0, 0, 1)` (no intermediate tanh pooler) and projects to `[1, 2]` logits.
    3. **Class-weighted loss:** Computes training inverse-frequency weights $w_c = N / (2 N_c)$ so average weight is `1.0`. Backpropagates `w[label] * (softmax - one_hot)` while logging unweighted loss.
    4. **Full run & threshold sweep:** Runs all requested steps without early stopping. On validation, collects `p(spam)` across all validation messages, computes Mann-Whitney U **ROC-AUC** (with average ranks for ties), and sweeps a candidate set of `0.00..=1.00` (step `0.01`) **plus** every observed validation `p(spam)` to pick the threshold maximizing F1 (tie-breaking by accuracy, then proximity to `0.5`).
    5. **Single test pass:** Calls `evaluate_spam_at_threshold` once on the test split using the final validation threshold.

=== "Fixed Reversal (`bert/examples/reverse.rs`)"

    1. **Synthetic pool:** Builds a `Word` vocab over `"0".."9"` (`REVERSE_DIGITS = 10`) and rejection-samples up to `1,024` unique `seq_len`-length permutations without replacement (seed `17`), then splits 80/10/10.
    2. **Forward & head (`ReverseHead`):** Encodes `[CLS] d1 ... dL [SEP]` (`token_type_ids = 0`), slices content positions with `graph.narrow(hidden, 0, 1, L)` (`[L, d_model]`), and projects via a linear head (`[d_model, vocab_size]`, $\mathcal{N}(0, 0.02)$) to `[L, vocab_size]`.
    3. **Loss & evaluation:** Mean cross-entropy over all `L` content positions against `[dL, ..., d1]`, with `Checkpoint` + `EarlyStopping` (`patience = 10`). Tracks token accuracy and exact-match accuracy (requiring all `L` positions correct) on validation and once on test.

=== "Seq2Seq Reversal (`seq2seq/reverse.rs`)"

    1. **Variable-length synthetic pool:** Samples `1,024` distinct digit sequences of random length `1..=--seq-len` (default `8`, seed `17`), split 80/10/10. Each example defines `source = d1..dL [SEP]`, `decoder_input = [CLS] dL..d1`, and `target = dL..d1 [SEP]`.
    2. **Mini-batch packing (`PackedBatch<R>`):** When `batch_size > 1` (default `64`), right-pads each batch to `seq_len = max_content_len + 1`, producing:
        - `source_mask`: `[B, 1, 1, seq_len]` (`0.0` valid, `-1e9` padded).
        - `valid_mask`: `[B * seq_len]` (`1.0` valid, `0.0` padded) and `valid_tokens` total count.
    3. **Masked teacher-forced loss (`batched_cross_entropy_and_gradient`):** Flattens logits to `[B * seq_len, V]`, multiplies NLL and `(softmax - one_hot)` by `valid_mask`, and normalizes by `valid_tokens` so padded slots contribute exact zero loss and zero gradient.
    4. **Chunked evaluation (`EVAL_CHUNK = 128`) & batched KV-cached greedy decoding:** Under `graph.no_grad`, each validation/test chunk computes:
        - **Teacher-forced loss & token accuracy** (including `[SEP]`).
        - **Autoregressive exact-match accuracy** via `greedy_decode_batch`: initializes `Seq2SeqKvCache` from encoder `memory` and `source_mask`, starts every row with `[CLS]`, calls `decode_step_cached_batch` up to `max_content_len + 1` times, stops each row when it emits `[SEP]` or reaches its length bound, and compares generated tokens against `example.target_tokens()`.
    5. **Model selection:** Uses `Checkpoint` + `EarlyStopping` (`patience = 10`, `min_delta = 1e-4`), restores the best checkpoint, and scores the test split once.
