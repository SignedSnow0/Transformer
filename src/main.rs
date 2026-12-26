//! Command-line entry point for the Transformer examples.
//!
//! Usage:
//!
//! ```text
//! cargo run --release -- [--cpu] [--spam | --reverse | --seq2seq]
//!                          [--d-model N] [--d-ff N] [--n-heads N]
//!                          [--layers N] [--max-len N] [--dropout P]
//!                          [--lr P] [--batch-size N] [--seq-len N] [DATA_TSV] [STEPS]
//! ```
//!
//! By default this runs the masked-language-model example on
//! `data/eng-it-full.tsv` for 20,000 steps. With `--spam` it runs the SMS
//! ham/spam classifier on `data/sms-spam-full.tsv` for 1,000 steps. With
//! `--reverse` it trains the encoder on a synthetic fixed-length digit
//! reversal task for 5,000 steps. With `--seq2seq` it trains a full
//! encoder-decoder Transformer on variable-length digit reversal for 500
//! mini-batched steps (`--batch-size 64`). The two reversal demos take only `[STEPS]` as a positional argument
//! and accept `--seq-len`. The MLM example defaults to BERT-base dimensions:
//! `d_model=768`, `d_ff=3072`, 12 heads, 12 layers, `max_len=512`, and
//! `dropout=0.1`. The spam example defaults to a compact 4-layer model
//! (`d_model=128`, `d_ff=512`, 4 heads, `max_len=128`). The reversal demos
//! default to small models (`d_model=64`, 2 layers) that train quickly. For every demo, `--max-len` must be at least
//! four and `--n-heads` must divide `--d-model`. The committed corpora and their
//! provenance are described in `data/README.md`; no preprocessing step is
//! required. The implementation of each example lives in `src/bert/examples/`
//! and `src/seq2seq/`.
//!
//! The tensor math runs on WebGPU when an adapter is available and falls back
//! to the CPU backend otherwise. Pass `--cpu` to force the CPU.

mod autograd;
mod bert;
mod seq2seq;
mod training;
mod transformer;

use bert::examples::{run_mlm, run_reverse, run_spam};
use numr::runtime::cpu::{CpuDevice, CpuRuntime};
use numr::runtime::wgpu::{WgpuDevice, WgpuRuntime, is_wgpu_available};
use seq2seq::reverse::run_seq2seq_reverse;
use std::env;
use std::error::Error;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Mode {
    Mlm,
    Spam,
    Reverse,
    Seq2Seq,
}

fn main() -> Result<(), Box<dyn Error>> {
    let args: Vec<String> = env::args().collect();
    let spam_mode = args.iter().any(|argument| argument == "--spam");
    let reverse_mode = args.iter().any(|argument| argument == "--reverse");
    let seq2seq_mode = args.iter().any(|argument| argument == "--seq2seq");
    let selected_modes = [spam_mode, reverse_mode, seq2seq_mode]
        .into_iter()
        .filter(|selected| *selected)
        .count();
    if selected_modes > 1 {
        return Err("--spam, --reverse, and --seq2seq cannot be combined".into());
    }
    let mode = if spam_mode {
        Mode::Spam
    } else if reverse_mode {
        Mode::Reverse
    } else if seq2seq_mode {
        Mode::Seq2Seq
    } else {
        Mode::Mlm
    };
    let force_cpu = args.iter().any(|argument| argument == "--cpu");
    let use_wgpu = !force_cpu && is_wgpu_available();

    if !force_cpu && !use_wgpu {
        eprintln!("No WebGPU adapter found; falling back to the CPU backend.");
    }

    match (mode, use_wgpu) {
        (Mode::Spam, true) => run_spam::<WgpuRuntime>(&WgpuDevice::new(0)),
        (Mode::Spam, false) => run_spam::<CpuRuntime>(&CpuDevice::new()),
        (Mode::Reverse, true) => run_reverse::<WgpuRuntime>(&WgpuDevice::new(0)),
        (Mode::Reverse, false) => run_reverse::<CpuRuntime>(&CpuDevice::new()),
        (Mode::Seq2Seq, true) => run_seq2seq_reverse::<WgpuRuntime>(&WgpuDevice::new(0)),
        (Mode::Seq2Seq, false) => run_seq2seq_reverse::<CpuRuntime>(&CpuDevice::new()),
        (Mode::Mlm, true) => run_mlm::<WgpuRuntime>(&WgpuDevice::new(0)),
        (Mode::Mlm, false) => run_mlm::<CpuRuntime>(&CpuDevice::new()),
    }
}
