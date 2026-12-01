# Corpora

The corpus-backed BERT examples use the two TSVs in this directory by default.
They are checked in, so no download or preprocessing step is needed to run the
demos. The filtering rules, source URLs, checksums, licenses, and citations are
recorded in each companion `.md` file.

The third demo, `--reverse`, is synthetic and does not read a data file. It
generates fixed-length digit sequences from a seeded RNG and splits them into
train, validation, and test sets in memory.

| File | Rows | Format | Used by | Provenance |
|---|---:|---|---|---|
| `eng-it-full.tsv` | 239,245 | `english<TAB>italian` | MLM demo (default) | [`eng-it-full.md`](eng-it-full.md) |
| `sms-spam-full.tsv` | 5,574 | `ham\|spam<TAB>message` | Spam demo (default) | [`sms-spam-full.md`](sms-spam-full.md) |

The OPUS archive contains 540,976 raw Tatoeba pairs; 239,245 pass the corpus
quality filters. The resulting file is about 15 MB. The SMS file keeps the
source corpus's natural class imbalance: 747 spam and 4,827 ham messages.

## Splits and deduplication

The two corpus-backed examples remove duplicate text before splitting so the
same input cannot appear in more than one split.

- The MLM demo drops pairs whose English or Italian side was already seen.
  English sentences are already unique, so this removes 16,295 pairs that reuse
  an Italian translation, leaving 222,950 pairs. The remaining pairs are
  shuffled with a fixed seed and split 80/10/10 into train, validation, and test
  sets. WordPiece merges are learned from the training split only.
- The SMS demo drops repeated message texts, leaving 5,160 unique messages. It
  uses the same deterministic 80/10/10 split.

## Running the defaults

```bash
cargo run --release -- --cpu
cargo run --release -- --cpu --spam
cargo run --release -- --cpu --reverse
```

The corpus-backed defaults are 20,000 MLM steps / 1,000 spam steps. MLM uses
BERT-base dimensions: `d_model=768`, `d_ff=3072`, 12 heads, 12 layers,
`max_len=512`, and `dropout=0.1`, with a 30,000-piece WordPiece vocabulary; its
validation uses a fixed sample of up to 512 examples so longer runs stay
practical and selects checkpoints by validation masked-token loss. Spam uses a
compact 4-layer model (`d_model=128`, `d_ff=512`, 4 heads, `max_len=128`) so a
1,000-step CPU run learns useful features; it applies inverse-frequency class
weights and chooses the decision threshold on validation F1. Both evaluate the
test split once, after all selection decisions are complete; MLM uses a fixed
sample of up to 512 examples, while spam scores every test message. Pass
positional `[DATA_TSV] [STEPS]`, capacity flags, or `--lr` to override the
defaults.

The reversal demo uses no data file and takes only `[STEPS]`. It defaults to
5,000 steps, 4 content tokens, and a small 2-layer model; use `--seq-len`,
`--max-len`, or the other capacity flags to change the task or model size.
