# Examples

The repository includes four end-to-end training demos exercising both the BERT encoder and the full encoder-decoder Transformer.

## Comparison at a Glance

| Demo | Flag | Architecture | Data | Default size | Steps | Peak LR |
| --- | --- | --- | --- | --- | ---: | ---: |
| **Seq2Seq reversal** | `--seq2seq` | Encoder-decoder Transformer | Synthetic variable-length digits (`1..=8`) | 2+2 layers, `d=64`, `ff=128`, 4h, `drop=0` | 500 (`bs=64`) | `3e-3` |
| **Masked LM** | *(default)* | BERT encoder + tied MLM head | `data/eng-it-full.tsv` (239k pairs) | 12 layers, `d=768`, `ff=3072`, 12h, `max=512` | 20,000 | `1e-3` |
| **SMS spam** | `--spam` | BERT encoder + 2-class head | `data/sms-spam-full.tsv` (5,574 msgs) | 4 layers, `d=128`, `ff=512`, 4h, `max=128` | 1,000 | `1e-4` |
| **Fixed reversal** | `--reverse` | BERT encoder + token head | Synthetic fixed-length digits (`len=4`) | 2 layers, `d=64`, 4h, `max=16` | 5,000 | `3e-3` |

---

## 1. Full Transformer Sequence Reversal (`--seq2seq`)

Trains [`Seq2SeqTransformer`](api/simple_transformer/seq2seq/struct.Seq2SeqTransformer.html){ target="_blank" } on variable-length sequences of distinct digits (`1` to `--seq-len`, default `8`):

- **Encoder input:** `d1 ... dL [SEP]`
- **Decoder input (teacher forced):** `[CLS] dL ... d1`
- **Target:** `dL ... d1 [SEP]`
- **Evaluation:** Batched teacher-forced token accuracy and batched **KV-cached greedy exact-match accuracy**, where the decoder feeds each predicted token back in until emitting `[SEP]`.
- **Model selection:** Validation selects the checkpoint; the disjoint test split is scored once.

```bash
# Default run (500 mini-batched steps, batch size 64)
cargo run --release -- --cpu --seq2seq

# Shorter sequences, more steps
cargo run --release -- --cpu --seq2seq --seq-len 4 --max-len 8 10000
```

!!! note "Dropout default"
    Dropout defaults to `0.0` in `--seq2seq` so gradients stay clean on the compact synthetic task. Pass `--dropout` to regularize larger runs.

---

## 2. Masked Language Modelling (Default)

Trains a BERT encoder with a weight-tied MLM head on English–Italian Tatoeba sentence pairs:

- **Vocabulary:** 30,000-piece WordPiece learned from the training split only (up to 20,000 pairs).
- **Masking:** 15% of eligible tokens using BERT's 80/10/10 rule across both languages.
- **Evaluation:** Fixed sample of up to 512 validation examples selects the best checkpoint by masked-token loss; up to 512 test examples are scored once after restoring that checkpoint.

```bash
# Default BERT-base configuration
cargo run --release -- --cpu

# Compact CPU-friendly experiment
cargo run --release -- --cpu --d-model 64 --d-ff 128 --n-heads 4 --layers 2 \
  --max-len 64 data/eng-it-full.tsv 2000
```

---

## 3. SMS Spam Classification (`--spam`)

Trains a BERT encoder from scratch with a two-class classification head on the UCI SMS Spam Collection:

- **Class imbalance handling:** Inverse-frequency-weighted cross-entropy loss.
- **Thresholding:** After running the requested number of steps, the decision threshold is chosen on the validation split to maximize F1, and the test split is scored once with that threshold.
- **Default size:** Compact 4-layer model (`d_model=128`, `d_ff=512`, 4 heads, `max_len=128`) so a 1,000-step CPU run learns meaningful features. Full BERT-base sizes are available via capacity flags for longer runs.

```bash
# Default 4-layer model (1,000 steps)
cargo run --release -- --cpu --spam

# Quick small experiment
cargo run --release -- --cpu --spam --d-model 64 --d-ff 128 --n-heads 4 \
  --layers 2 --max-len 64 data/sms-spam-full.tsv 500
```

---

## 4. Fixed-Length Sequence Reversal (`--reverse`)

Demonstrates a BERT encoder performing a **non-autoregressive**, supervised token-classification task:

- Reads `[CLS] d1 d2 ... dL [SEP]` in a single forward pass and predicts `dL ... d1` independently at each content position via a linear head.
- No decoder or causal mask is involved, and the head is trained from scratch without reusing an MLM head.
- Only works for fixed sequence lengths (`--seq-len`, default `4`); for variable lengths and autoregressive generation, use `--seq2seq`.

```bash
cargo run --release -- --cpu --reverse --seq-len 4 5000
```
