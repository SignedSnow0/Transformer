# Datasets & Provenance

The two corpus-backed examples read committed TSV files from `data/`, so running the demos requires no network access or external preprocessing. The two reversal demos (`--reverse` and `--seq2seq`) generate synthetic digit sequences in memory from a fixed RNG seed.

## Committed Corpora

| File | Rows | Format | Used by |
| --- | ---: | --- | --- |
| `data/eng-it-full.tsv` | 239,245 | `english<TAB>italian` | MLM demo *(default)* |
| `data/sms-spam-full.tsv` | 5,574 | `ham\|spam<TAB>message` | Spam demo (`--spam`) |

---

## Deduplication & Split Protocol

Both corpus-backed loaders deduplicate before shuffling so the same text can never leak across train, validation, and test splits:

- **MLM (`eng-it-full.tsv`):** Drops pairs whose English or Italian side was already seen. English sentences are already unique, removing 16,295 pairs that reuse an Italian translation and leaving **222,950** pairs. Shuffled deterministically and split **80 / 10 / 10**. WordPiece merges are learned from the **training split only**.
- **SMS Spam (`sms-spam-full.tsv`):** Preserves the natural class imbalance (**747 spam** / **4,827 ham** raw) and drops repeated messages at load time, leaving **5,160** unique messages split deterministically **80 / 10 / 10**.

---

## Provenance Details

### English–Italian Tatoeba Corpus (`eng-it-full.tsv`)

- **Source:** OPUS Tatoeba `v2026-07-08` Moses package (`en-it.txt.zip`, 540,976 raw pairs filtered to 239,245 rows, ~15 MB)
- **URL:** <https://object.pouta.csc.fi/OPUS-Tatoeba/v2026-07-08/moses/en-it.txt.zip>
- **Source SHA-256:** `cc2549ab5b38f4bf74adee586ef24104e00d8d627ae2c981969188a135358d8f`
- **License:** [CC BY 2.0 FR](https://creativecommons.org/licenses/by/2.0/fr/) ([Tatoeba Terms of Use](https://tatoeba.org/eng/terms_of_use))
- **Quality filters:** Both sides are 12–180 characters and 3–18 words, contain no URLs, email addresses, or markup characters, and differ from each other. English sentences are unique case-insensitively and rows are sorted after filtering.

### SMS Spam Collection (`sms-spam-full.tsv`)

- **Source:** UCI SMS Spam Collection archive (`SMSSpamCollection`, 5,574 rows: 747 spam / 4,827 ham)
- **URL:** <https://archive.ics.uci.edu/static/public/228/sms+spam+collection.zip>
- **Source SHA-256:** `1587ea43e58e82b14ff1f5425c88e17f8496bfcdb67a583dbff9eefaf9963ce3`
- **License:** UCI lists [CC BY 4.0](https://archive.ics.uci.edu/dataset/228/sms+spam+collection); the original corpus README requests attribution and provides the data "as is".
- **Filtering:** Malformed and empty lines are skipped.

---

## Academic References

1. Devlin, J., Chang, M.-W., Lee, K., and Toutanova, K. (2019). [*BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding*](https://aclanthology.org/N19-1423). NAACL-HLT 2019, pp. 4171–4186.
2. Vaswani, A., Shazeer, N., Parmar, N., Uszkoreit, J., Jones, L., Gomez, A. N., Kaiser, Ł., and Polosukhin, I. (2017). [*Attention is All You Need*](https://arxiv.org/abs/1706.03762). NeurIPS 2017.
3. Loshchilov, I., and Hutter, F. (2019). [*Decoupled Weight Decay Regularization*](https://arxiv.org/abs/1711.05101). ICLR 2019.
4. Tiedemann, J. (2012). [*Parallel Data, Tools and Interfaces in OPUS*](https://aclanthology.org/L12-1246). LREC 2012.
5. Almeida, T. A., Gómez Hidalgo, J. M., and Yamakami, A. (2011). [*Contributions to the study of SMS spam filtering: new collection and results*](https://doi.org/10.1145/2034691.2034742). ACM DOCENG 2011.
