# `bert::encoding` — Tokenization & Vocabularies

The [`bert::encoding`](../api/simple_transformer/bert/encoding/index.html){ target="_blank" } module (`src/bert/encoding.rs`) handles text pre-tokenization, reserved special tokens, and three vocabulary/subword strategies (`Word`, `WordPiece`, and `Bpe`).

---

## Pre-Tokenizer & Special Tokens

`tokenize(text: &str) -> Vec<String>` performs deterministic, allocation-light normalization:

1. Normalizes curly single quotes (`\u{2018}`, `\u{2019}`) to ASCII `'`.
2. Groups consecutive characters where `c.is_alphanumeric() || c == '\''`, lowercasing each character via `char::to_lowercase()`.
3. Flushes the current word on any other character; discards whitespace and emits non-whitespace punctuation as individual 1-character tokens.

Every [`BertVocab`](../api/simple_transformer/bert/encoding/struct.BertVocab.html){ target="_blank" } reserves the first five IDs (`BERT_SPECIAL_TOKENS`, `BERT_NUM_SPECIAL_TOKENS = 5`):

| ID | Constant | Token |
| ---: | --- | --- |
| `0` | *(index 0)* | `[PAD]` |
| `1` | `BERT_UNK_TOKEN` | `[UNK]` |
| `2` | `BERT_CLS_TOKEN` | `[CLS]` |
| `3` | `BERT_SEP_TOKEN` | `[SEP]` |
| `4` | `BERT_MASK_TOKEN` | `[MASK]` |

---

## Encoding Strategies (`EncodingStrategy`)

All builders clamp `max_size >= 5` and `min_frequency >= 1`, count pre-tokenized words across the training texts (ignoring strings matching `BERT_SPECIAL_TOKENS`), and discard words below `min_frequency`.

=== "WordPiece (BERT default)"

    Used by the **MLM** and **SMS spam** demos. Continuation pieces carry the `##` prefix.

    **Training (`build_wordpiece_vocab`):**

    1. **Base alphabet:** Collects every distinct character `c` across retained words, adds both `c` and `##c` (sorted lexicographically) after the 5 special tokens up to `max_size`.
    2. **Word splitting:** Represents each unique word `(symbols, count)` as `[c0, "##c1", "##c2", ...]`.
    3. **Incremental heap-driven merges:** Maintains `pair_counts`, an inverted index `pair_words: HashMap<Pair, HashSet<usize>>`, and a max-heap `BinaryHeap<(usize, Pair)>`.
        - Pops the highest-frequency non-stale pair `(a, b)` from the heap.
        - Forms the merged token by stripping `##` from `b` and appending it to `a` (keeping `##` iff `a` had `##`).
        - Updates **only** the word indices listed in `pair_words.remove(&pair)`: decrements old adjacent pair counts, applies left-to-right non-overlapping merge (`merge_wordpiece_pair`), increments new adjacent pair counts, and pushes updated entries onto the heap.
    4. **Maskability:** All non-special IDs (`id >= 5`) are maskable.

    **Encoding (`encode_wordpiece_word`):**

    - Greedy longest-match scan from `start = 0` using precomputed UTF-8 byte boundaries and one reused scratch `String`:
      - Scans `end` from `char_len` down to `start + 1` (prepending `"##"` when `start > 0`).
      - Emits the longest piece found in `self.index` and advances `start = end`.
      - If even a single character is unknown, emits `BERT_UNK_TOKEN` and advances `start += 1` (character-level `[UNK]` fallback rather than dropping the whole word).

    **Decoding (`decode`):** Strips `"##"` and appends continuation pieces directly to the preceding token without a space; normalizes spacing around special tokens.

=== "Word"

    Used by both synthetic **digit reversal** demos (`--reverse` and `--seq2seq`).

    - **Training:** Sorts words by descending frequency (tie-breaking lexicographically ascending), truncates to `max_size - 5`, and prepends `BERT_SPECIAL_TOKENS`.
    - **Encoding / Decoding:** Direct hash lookup (`self.id(token)` with `BERT_UNK_TOKEN` fallback) and space-joined decoding.
    - **Maskability:** All non-special IDs (`id >= 5`).

=== "BPE (legacy)"

    Retained for comparison and testing. Uses `BPE_END_OF_WORD = "</w>"` to track word boundaries.

    - **Training:** Starts from character frequencies plus `</w>`, splits words into `[c0, c1, ..., "</w>"]`, and iteratively merges the most frequent adjacent pair (breaking ties lexicographically), recording merge priority in `merges: HashMap<(String, String), usize>`.
    - **Encoding:** Splits into `[c0, ..., "</w>"]` (returning `[BERT_UNK_TOKEN]` if any base symbol is missing), then repeatedly merges the lowest-rank adjacent pair in `self.merges`.
    - **MLM maskable filtering:** Excludes special tokens, standalone `</w>`, single-character pieces, punctuation-only, and digit-only pieces (`is_word_piece`), and requires post-merge frequency $\ge \min(50, \max\text{word-piece count})$ (`BPE_MIN_MASK_FREQUENCY = 50`).
    - **Decoding:** Strips trailing `</w>` and inserts a space; concatenates non-terminal pieces directly.

---

## Word-to-Subword Alignment

`BertVocab::encode_token_groups` returns `Vec<Vec<usize>>` mapping each pre-tokenized word to the exact slice of subword token IDs it produced, useful when inspecting how words decompose into pieces.
