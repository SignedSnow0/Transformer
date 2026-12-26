//! Runnable BERT demos.
//!
//! The command-line binary in `src/main.rs` only selects a backend and calls
//! one of these examples. `mlm.rs` contains the whole English–Italian masked
//! language-model example (data loading, masking, training, evaluation, and
//! prediction); `spam.rs` contains the whole labelled SMS classification
//! example; and `reverse.rs` contains a synthetic fixed-length sequence
//! reversal task that uses the encoder with a per-position classification
//! head. The generic BERT model lives in the parent `bert` module.
//!
//! The argument parser, checkpoint, early-stopping, and dataset-splitting
//! helpers in this module are also used by the encoder-decoder reversal example
//! in `crate::seq2seq`.

mod mlm;
mod reverse;
mod spam;

pub use mlm::run_mlm;
pub use reverse::run_reverse;
pub use spam::run_spam;

use crate::autograd::{Graph, NodeId};
use crate::bert::BertConfig;
use numr::error::Result;
use numr::prelude::*;
use numr::runtime::Runtime;
use rand::RngExt;
use std::env;
use std::error::Error as StdError;
use std::path::PathBuf;

/// Probability used by the masked-language-model example.
pub(crate) const MASK_PROBABILITY: f32 = 0.15;
/// Maximum sequence length used by the corpus-backed examples by default.
pub(crate) const MAX_LEN: usize = 512;
/// Default corpus for the masked-language-model example.
pub(crate) const DEFAULT_MLM_DATA: &str = "data/eng-it-full.tsv";
/// Default corpus for the spam example.
pub(crate) const DEFAULT_SPAM_DATA: &str = "data/sms-spam-full.tsv";
/// Default optimizer steps for the masked-language-model example.
pub(crate) const DEFAULT_MLM_STEPS: usize = 20_000;
/// BERT-base WordPiece vocabulary size.
pub(crate) const BERT_VOCAB_SIZE: usize = 30_000;
/// Number of training pairs used to learn subword merges on large corpora.
pub(crate) const MLM_VOCAB_CORPUS_PAIRS: usize = 20_000;
/// Maximum number of fixed held-out examples used for validation and test.
pub(crate) const MLM_MAX_EVAL_EXAMPLES: usize = 512;
/// Default linear warmup length for the MLM learning-rate schedule.
pub(crate) const MLM_WARMUP_STEPS: usize = 500;
/// Default optimizer steps for the spam example.
pub(crate) const DEFAULT_SPAM_STEPS: usize = 1_000;
/// Default optimizer steps for the sequence-reversal example.
pub(crate) const DEFAULT_REVERSE_STEPS: usize = 5_000;
/// Default number of content tokens in a reversal example.
pub(crate) const DEFAULT_REVERSE_SEQ_LEN: usize = 4;

/// Model size settings shared by all three demos.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct ModelCapacity {
    pub d_model: usize,
    pub d_ff: usize,
    pub n_heads: usize,
    pub n_layers: usize,
    pub max_len: usize,
    pub dropout: f32,
}

impl Default for ModelCapacity {
    fn default() -> Self {
        Self {
            d_model: 768,
            d_ff: 3072,
            n_heads: 12,
            n_layers: 12,
            max_len: MAX_LEN,
            dropout: 0.1,
        }
    }
}

impl ModelCapacity {
    /// Compact defaults for the synthetic reversal task.
    ///
    /// The corpus-backed examples default to BERT-base dimensions because they
    /// are meant to be trained at scale. Reversal is a toy task, so it starts
    /// from a small model that trains in seconds to minutes on a CPU; every
    /// capacity flag still overrides these values.
    pub(crate) fn reverse_default() -> Self {
        Self {
            d_model: 64,
            d_ff: 128,
            n_heads: 4,
            n_layers: 2,
            max_len: 16,
            dropout: 0.1,
        }
    }

    /// Compact defaults for the encoder-decoder reversal demo.
    ///
    /// The toy model is trained one example at a time, so dropout makes the
    /// already-noisy gradients much harder to fit. The demo starts with
    /// dropout disabled; pass `--dropout` to regularize a larger run.
    pub(crate) fn seq2seq_default() -> Self {
        Self {
            d_model: 64,
            d_ff: 128,
            n_heads: 4,
            n_layers: 2,
            max_len: 16,
            dropout: 0.0,
        }
    }

    /// Compact defaults for the spam classification demo.
    ///
    /// The MLM example defaults to BERT-base dimensions because it is meant to
    /// be trained at scale. Spam is a small single-label task and its default
    /// run is only 1,000 steps, so a BERT-base encoder would remain close to its
    /// initialization and collapse to the class prior. This compact model
    /// learns useful features in about a minute on a CPU; every capacity flag
    /// still overrides these values for larger experiments.
    pub(crate) fn spam_default() -> Self {
        Self {
            d_model: 128,
            d_ff: 512,
            n_heads: 4,
            n_layers: 4,
            max_len: 128,
            dropout: 0.1,
        }
    }

    pub(crate) fn validate(&self) -> std::result::Result<(), String> {
        if self.d_model == 0 || self.d_ff == 0 || self.n_heads == 0 || self.n_layers == 0 {
            return Err("model dimensions must be greater than zero".to_string());
        }
        if self.max_len < 4 {
            return Err("--max-len must be at least four".to_string());
        }
        if !self.d_model.is_multiple_of(self.n_heads) {
            return Err(format!(
                "--n-heads ({}) must divide --d-model ({})",
                self.n_heads, self.d_model
            ));
        }
        if !(0.0..1.0).contains(&self.dropout) || !self.dropout.is_finite() {
            return Err("--dropout must be in [0, 1)".to_string());
        }
        Ok(())
    }

    pub(crate) fn bert_config(&self, vocab_size: usize) -> BertConfig {
        BertConfig {
            vocab_size,
            d_model: self.d_model,
            d_ff: self.d_ff,
            n_heads: self.n_heads,
            n_layers: self.n_layers,
            max_len: self.max_len,
            dropout: self.dropout,
            tie_word_embeddings: true,
        }
    }
}

/// Deep snapshot of the parameters with the best validation score so far.
pub(crate) struct Checkpoint<R: Runtime> {
    step: usize,
    parameters: Vec<Tensor<R>>,
}

impl<R: Runtime> Checkpoint<R> {
    pub(crate) fn capture(graph: &Graph<R>, parameters: &[NodeId], step: usize) -> Result<Self> {
        let snapshot = parameters
            .iter()
            .map(|&id| graph.nodes[id].data.clone_deep())
            .collect::<Result<Vec<_>>>()?;
        Ok(Self {
            step,
            parameters: snapshot,
        })
    }

    pub(crate) fn step(&self) -> usize {
        self.step
    }

    pub(crate) fn restore(&self, graph: &mut Graph<R>, parameters: &[NodeId]) -> Result<()> {
        for (&id, snapshot) in parameters.iter().zip(&self.parameters) {
            graph.nodes[id].data = snapshot.clone_deep()?;
        }
        Ok(())
    }
}

/// Tracks validation improvements and decides when to stop early.
#[derive(Debug, Clone, Copy)]
pub(crate) struct EarlyStopping {
    best_loss: f32,
    stale_validations: usize,
}

impl EarlyStopping {
    pub(crate) fn new() -> Self {
        Self {
            best_loss: f32::INFINITY,
            stale_validations: 0,
        }
    }

    /// Records one validation loss.
    ///
    /// Returns whether this is a new best and whether training should stop.
    pub(crate) fn observe(&mut self, loss: f32, min_delta: f32, patience: usize) -> (bool, bool) {
        let improved = loss + min_delta < self.best_loss;
        if improved {
            self.best_loss = loss;
            self.stale_validations = 0;
        } else {
            self.stale_validations += 1;
        }
        let should_stop = patience > 0 && self.stale_validations >= patience;
        (improved, should_stop)
    }
}

/// Which demo is parsing arguments.
///
/// The corpus-backed demos share a `[DATA_TSV] [STEPS]` positional layout. The
/// synthetic reversal demo has no data file and takes only `[STEPS]`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ExampleKind {
    MaskedLanguageModel,
    Spam,
    Reverse,
    Seq2Seq,
}

impl ExampleKind {
    fn default_capacity(self) -> ModelCapacity {
        match self {
            Self::Reverse => ModelCapacity::reverse_default(),
            Self::Seq2Seq => ModelCapacity::seq2seq_default(),
            Self::Spam => ModelCapacity::spam_default(),
            Self::MaskedLanguageModel => ModelCapacity::default(),
        }
    }
}

/// Parsed command-line arguments used by all demos.
#[derive(Debug, Clone)]
pub(crate) struct ExampleArgs {
    pub data_path: Option<PathBuf>,
    pub steps: Option<usize>,
    pub learning_rate: Option<f32>,
    pub batch_size: Option<usize>,
    pub capacity: ModelCapacity,
    /// Content length for the synthetic reversal task.
    pub sequence_length: Option<usize>,
}

impl ExampleArgs {
    /// Parses arguments after removing the backend flags handled by `main`.
    pub(crate) fn parse(kind: ExampleKind) -> std::result::Result<Self, Box<dyn StdError>> {
        let raw: Vec<String> = env::args()
            .skip(1)
            .filter(|argument| {
                argument != "--cpu"
                    && argument != "--spam"
                    && argument != "--reverse"
                    && argument != "--seq2seq"
            })
            .collect();
        let mut capacity = kind.default_capacity();
        let mut args_learning_rate = None;
        let mut args_batch_size = None;
        let mut sequence_length = None;
        let mut positional: Vec<String> = Vec::new();
        let mut index = 0;

        while index < raw.len() {
            let argument = &raw[index];
            let (name, inline_value) = match argument.split_once('=') {
                Some((name, value)) => (name, Some(value.to_string())),
                None => (argument.as_str(), None),
            };

            match name {
                "--d-model" | "--d-ff" | "--n-heads" | "--layers" | "--max-len" | "--dropout" => {
                    let value = match inline_value {
                        Some(value) => value,
                        None => {
                            index += 1;
                            raw.get(index)
                                .cloned()
                                .ok_or_else(|| format!("{name} requires a value"))?
                        }
                    };
                    match name {
                        "--d-model" => capacity.d_model = parse_value(name, &value)?,
                        "--d-ff" => capacity.d_ff = parse_value(name, &value)?,
                        "--n-heads" => capacity.n_heads = parse_value(name, &value)?,
                        "--layers" => capacity.n_layers = parse_value(name, &value)?,
                        "--max-len" => capacity.max_len = parse_value(name, &value)?,
                        "--dropout" => capacity.dropout = parse_value(name, &value)?,
                        _ => unreachable!(),
                    }
                }
                "--lr" => {
                    let value = match inline_value {
                        Some(value) => value,
                        None => {
                            index += 1;
                            raw.get(index)
                                .cloned()
                                .ok_or_else(|| format!("{name} requires a value"))?
                        }
                    };
                    let learning_rate: f32 = parse_value(name, &value)?;
                    if !learning_rate.is_finite() || learning_rate <= 0.0 {
                        return Err("--lr must be a positive finite number".into());
                    }
                    args_learning_rate = Some(learning_rate);
                }
                "--batch-size" => {
                    let value = match inline_value {
                        Some(value) => value,
                        None => {
                            index += 1;
                            raw.get(index)
                                .cloned()
                                .ok_or_else(|| format!("{name} requires a value"))?
                        }
                    };
                    let batch: usize = parse_value(name, &value)?;
                    if batch == 0 {
                        return Err("--batch-size must be greater than zero".into());
                    }
                    args_batch_size = Some(batch);
                }
                "--seq-len" => {
                    if kind != ExampleKind::Reverse && kind != ExampleKind::Seq2Seq {
                        return Err("--seq-len is only used by --reverse and --seq2seq".into());
                    }
                    let value = match inline_value {
                        Some(value) => value,
                        None => {
                            index += 1;
                            raw.get(index)
                                .cloned()
                                .ok_or_else(|| format!("{name} requires a value"))?
                        }
                    };
                    let length: usize = parse_value(name, &value)?;
                    if length == 0 {
                        return Err("--seq-len must be greater than zero".into());
                    }
                    sequence_length = Some(length);
                }
                _ if argument.starts_with('-') => {
                    return Err(format!("unknown option `{argument}`").into());
                }
                _ => positional.push(argument.clone()),
            }
            index += 1;
        }

        capacity
            .validate()
            .map_err(Into::<Box<dyn StdError>>::into)?;

        let (data_path, steps) = match kind {
            ExampleKind::MaskedLanguageModel | ExampleKind::Spam => {
                if positional.len() > 2 {
                    return Err(
                        "expected at most two positional arguments: [DATA_TSV] [STEPS]".into(),
                    );
                }
                let data_path = positional.first().cloned().map(PathBuf::from);
                let steps = match positional.get(1) {
                    Some(value) => Some(parse_value("STEPS", value)?),
                    None => None,
                };
                (data_path, steps)
            }
            ExampleKind::Reverse | ExampleKind::Seq2Seq => {
                if positional.len() > 1 {
                    return Err("expected at most one positional argument: [STEPS]".into());
                }
                let steps = match positional.first() {
                    Some(value) => Some(parse_value("STEPS", value)?),
                    None => None,
                };
                (None, steps)
            }
        };

        Ok(Self {
            data_path,
            steps,
            learning_rate: args_learning_rate,
            batch_size: args_batch_size,
            capacity,
            sequence_length,
        })
    }
}

fn parse_value<T>(name: &str, value: &str) -> std::result::Result<T, Box<dyn StdError>>
where
    T: std::str::FromStr,
    T::Err: StdError + Send + Sync + 'static,
{
    value
        .parse::<T>()
        .map_err(|error| format!("invalid value for {name}: {error}").into())
}

/// Shuffles `items` deterministically and splits them into train, validation,
/// and test sets (roughly 80/10/10).
///
/// Callers pass a fixed-seed RNG so runs are reproducible. The validation set
/// is used for checkpoint selection and threshold tuning; the test set is only
/// scored after those decisions are made.
pub(crate) fn split_train_validation_test<T: Clone>(
    items: &[T],
    rng: &mut impl RngExt,
) -> (Vec<T>, Vec<T>, Vec<T>) {
    let mut shuffled = items.to_vec();
    for index in (1..shuffled.len()).rev() {
        let swap = rng.random_range(0..=index);
        shuffled.swap(index, swap);
    }

    let total = shuffled.len();
    let validation_count = if total >= 3 {
        (total / 10).max(1)
    } else if total >= 2 {
        1
    } else {
        0
    };
    let test_count = if total >= 3 { (total / 10).max(1) } else { 0 };
    let train_count = total.saturating_sub(validation_count + test_count);

    let validation = shuffled[train_count..train_count + validation_count].to_vec();
    let test = shuffled[train_count + validation_count..].to_vec();
    shuffled.truncate(train_count);
    (shuffled, validation, test)
}

/// Selects up to `limit` items uniformly at random without replacement.
///
/// Uses reservoir sampling so the input does not need to be shuffled or copied
/// in full.
pub(crate) fn reservoir_sample<T: Clone>(
    items: &[T],
    limit: usize,
    rng: &mut impl RngExt,
) -> Vec<T> {
    if items.len() <= limit {
        return items.to_vec();
    }

    let mut selected = items[..limit].to_vec();
    for (index, item) in items.iter().enumerate().skip(limit) {
        let slot = rng.random_range(0..=index);
        if slot < limit {
            selected[slot] = item.clone();
        }
    }
    selected
}

#[cfg(test)]
mod tests {
    use super::*;
    use numr::runtime::cpu::{CpuDevice, CpuRuntime};
    use rand::SeedableRng;
    use rand::rngs::StdRng;

    #[test]
    fn test_split_is_deterministic_and_disjoint() {
        let items: Vec<usize> = (0..100).collect();
        let mut first_rng = StdRng::seed_from_u64(7);
        let mut second_rng = StdRng::seed_from_u64(7);
        let (first_train, first_validation, first_test) =
            split_train_validation_test(&items, &mut first_rng);
        let (second_train, second_validation, second_test) =
            split_train_validation_test(&items, &mut second_rng);

        assert_eq!(first_train, second_train);
        assert_eq!(first_validation, second_validation);
        assert_eq!(first_test, second_test);
        assert_eq!(first_train.len(), 80);
        assert_eq!(first_validation.len(), 10);
        assert_eq!(first_test.len(), 10);

        let mut all = first_train;
        all.extend(first_validation);
        all.extend(first_test);
        all.sort_unstable();
        assert_eq!(all, items);
    }

    #[test]
    fn test_model_capacity_validation() {
        assert!(ModelCapacity::default().validate().is_ok());
        let invalid = ModelCapacity {
            n_heads: 5,
            ..Default::default()
        };
        assert!(invalid.validate().is_err());
        let invalid = ModelCapacity {
            n_heads: 4,
            dropout: 1.0,
            ..Default::default()
        };
        assert!(invalid.validate().is_err());
    }

    #[test]
    fn test_parse_value_reports_context() {
        let error = parse_value::<usize>("--d-model", "abc").unwrap_err();
        assert!(error.to_string().contains("--d-model"));
    }

    #[test]
    fn test_early_stopping_tracks_best_and_patience() {
        let mut stopping = EarlyStopping::new();
        assert_eq!(stopping.observe(2.0, 0.0, 2), (true, false));
        assert_eq!(stopping.observe(1.0, 0.0, 2), (true, false));
        assert_eq!(stopping.observe(1.5, 0.0, 2), (false, false));
        assert_eq!(stopping.observe(1.4, 0.0, 2), (false, true));
        assert_eq!(stopping.observe(0.5, 0.0, 0), (true, false));
    }

    #[test]
    fn test_checkpoint_restores_parameter_data() -> Result<()> {
        let device = CpuDevice::new();
        let mut graph = Graph::<CpuRuntime>::new();
        let parameter = graph.variable(Tensor::from_slice(&[1.0_f32], &[1], &device)?)?;
        let checkpoint = Checkpoint::capture(&graph, &[parameter], 7)?;
        graph.nodes[parameter].data = Tensor::from_slice(&[9.0_f32], &[1], &device)?;

        checkpoint.restore(&mut graph, &[parameter])?;

        assert_eq!(checkpoint.step(), 7);
        assert_eq!(graph.nodes[parameter].data.to_vec::<f32>(), vec![1.0]);
        Ok(())
    }
}
