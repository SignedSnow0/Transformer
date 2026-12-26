# Getting Started

## Prerequisites

- **Rust toolchain** (Edition 2024 — any recent stable Rust via `rustup`)
- **Optional GPU:** A WebGPU-capable adapter is used automatically when available; otherwise the binary falls back to the CPU backend.

All corpus files are committed under `data/`, so no downloads or preprocessing scripts are required.

---

## Running the Examples

The binary in `src/main.rs` selects a compute backend and dispatches to one of four training demos:

```text
cargo run --release -- [--cpu] [--spam | --reverse | --seq2seq]
                         [--d-model N] [--d-ff N] [--n-heads N]
                         [--layers N] [--max-len N] [--dropout P]
                         [--lr P] [--batch-size N] [--seq-len N]
                         [DATA_TSV] [STEPS]
```

### Modes

Mode flags are mutually exclusive (`--spam`, `--reverse`, and `--seq2seq` cannot be combined):

| Flag | Task | Default steps | Positional args |
| --- | --- | ---: | --- |
| *(none)* | Bilingual English–Italian MLM (BERT) | 20,000 | `[DATA_TSV] [STEPS]` |
| `--seq2seq` | Variable-length digit reversal (encoder-decoder) | 500 | `[STEPS]` |
| `--spam` | SMS ham/spam classification (BERT) | 1,000 | `[DATA_TSV] [STEPS]` |
| `--reverse` | Fixed-length digit reversal (encoder-only) | 5,000 | `[STEPS]` |

### Backend Selection

- By default, the CLI checks `numr::runtime::wgpu::is_wgpu_available()` and runs on **WebGPU** when an adapter is found, falling back to **CPU** otherwise.
- Pass `--cpu` to force the CPU backend explicitly.

### CLI Options

| Flag | Description | Constraints |
| --- | --- | --- |
| `--d-model N` | Hidden / embedding dimension | Must be `> 0` and divisible by `--n-heads` |
| `--d-ff N` | Feed-forward inner dimension | Must be `> 0` |
| `--n-heads N` | Number of attention heads | Must divide `--d-model` |
| `--layers N` | Number of encoder layers (and decoder layers in `--seq2seq`) | Must be `> 0` |
| `--max-len N` | Maximum sequence length for learned position embeddings | Must be `>= 4` (and `>= seq_len + 2` for `--reverse`, `>= seq_len + 1` for `--seq2seq`) |
| `--dropout P` | Inverted dropout probability applied during training | Must be in `[0, 1)` |
| `--lr P` | Peak AdamW learning rate | Positive float |
| `--batch-size N` | Mini-batch size (used by `--seq2seq`) | Default `64` |
| `--seq-len N` | Content length (`--reverse`) or max content length (`--seq2seq`) | Defaults: `4` (`--reverse`), `8` (`--seq2seq`) |

---

## Tests and Linting

```bash
cargo test --release
cargo clippy --all-targets -- -D warnings
```

The test suite covers autograd forward/backward gradients, attention and encoder/decoder tensor shapes, causal masking, cross-attention, vocabulary encoding and 80/10/10 masking, checkpointing, early stopping, dataset splitting, and all four training loops.

---

## Building This Documentation Locally

This documentation combines a **Zensical** guide site with **Rustdoc** API documentation mounted at `/api/`.

=== "Live preview (Zensical)"

    ```bash
    # Install Zensical once (or run via uvx)
    pip install zensical
    zensical serve
    ```

    Or with [`uv`](https://docs.astral.sh/uv/):

    ```bash
    uvx zensical serve
    ```

=== "Full hybrid build (Zensical + Rustdoc)"

    ```bash
    # 1. Build the Zensical site into site/
    zensical build

    # 2. Generate Rustdoc output into target/doc/
    cargo doc --no-deps --all-features

    # 3. Mount Rustdoc under site/api/
    cp -r target/doc site/api
    echo '<meta http-equiv="refresh" content="0; url=simple_transformer/index.html">' > site/api/index.html
    ```

!!! tip "GitHub Pages Deployment"
    Pushes to `main` automatically run [.github/workflows/docs.yml](https://github.com/SignedSnow0/Transformer/blob/main/.github/workflows/docs.yml), which builds both Zensical and `cargo doc` (mounted at `/api/`), deploys the combined site to GitHub Pages, and mirrors the built output to the orphan `docs` branch.
