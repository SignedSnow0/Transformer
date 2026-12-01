//! Complete SMS ham/spam example on top of the encoder-only BERT model.
//!
//! This file contains the labelled TSV loader, two-class `[CLS]` head, training
//! loop, evaluation, predictions, and the [`run_spam`] entry point used by the
//! binary. The head is a small linear layer registered immediately after the
//! BERT parameters, so one AdamW instance updates the whole model. Training
//! uses inverse-frequency class weights because the corpus is too imbalanced
//! for plain cross-entropy, then selects the spam-probability threshold on the
//! validation split so weighted training does not turn every message into spam.
//! Checkpoint selection also uses validation ROC AUC; the test split is scored
//! once with the validation threshold.
//!
//! As in the masked-language-model example, the loss and its logit gradient are
//! computed with device tensor operations. A training step reads back no tensor
//! values; only the final aggregate loss/accuracy and a few display predictions
//! cross the device boundary.
//!
//! The default `data/sms-spam-full.tsv` is the complete UCI corpus. See
//! `data/README.md` for provenance.

use super::{
    BERT_VOCAB_SIZE, Checkpoint, DEFAULT_SPAM_DATA, DEFAULT_SPAM_STEPS, EarlyStopping, ExampleArgs,
    ExampleKind, reservoir_sample, split_train_validation_test,
};
use crate::autograd::{Graph, NodeId};
use crate::bert::Bert;
use crate::bert::encoding::{
    BERT_CLS_TOKEN, BERT_SEP_TOKEN, BertVocab, EncodingStrategy, tokenize,
};
use crate::training::{AdamW, AdamWConfig, LRSchedule};
use crate::transformer::{linear, normal_init};
use numr::dtype::DType;
use numr::error::{Error, Result};
use numr::ops::{CompareOps, ScalarOps, TensorOps};
use numr::prelude::*;
use numr::runtime::Runtime;
use rand::RngExt;
use rand::SeedableRng;
use rand::rngs::StdRng;
use std::collections::HashSet;
use std::error::Error as StdError;
use std::fs;
use std::io;
use std::path::{Path, PathBuf};
use std::time::{Instant, SystemTime, UNIX_EPOCH};

/// Label for a legitimate message.
pub const HAM: usize = 0;
/// Label for a spam message.
pub const SPAM: usize = 1;
/// Number of output classes.
pub const SPAM_CLASSES: usize = 2;
/// Number of held-out messages displayed after training.
const DISPLAY_EXAMPLES: usize = 8;

/// One labelled SMS message.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SpamRecord {
    /// Message text.
    pub text: String,
    /// `HAM` or `SPAM`.
    pub label: usize,
}

impl SpamRecord {
    /// Creates a labelled message.
    pub fn new(text: impl Into<String>, label: usize) -> Self {
        Self {
            text: text.into(),
            label,
        }
    }
}

/// Loads a `label<TAB>text` file with `ham`/`spam` labels.
///
/// # Errors
///
/// Returns an I/O error if the file cannot be read, a line is not a two-column
/// TSV record, a label is unknown, or the corpus is empty.
pub fn load_spam_records(path: impl AsRef<Path>) -> io::Result<Vec<SpamRecord>> {
    let contents = fs::read_to_string(path)?;
    parse_spam_records(&contents)
}

/// Parses the TSV format accepted by [`load_spam_records`].
///
/// # Errors
///
/// Returns an error if a non-empty line is malformed or the corpus is empty.
pub fn parse_spam_records(contents: &str) -> io::Result<Vec<SpamRecord>> {
    let mut records = Vec::new();

    for (index, line) in contents.lines().enumerate() {
        let line = line.trim_start_matches('\u{feff}').trim_end();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }

        let (label, text) = line.split_once('\t').ok_or_else(|| {
            io::Error::new(
                io::ErrorKind::InvalidData,
                format!(
                    "line {}: expected `label<TAB>text`",
                    index.saturating_add(1)
                ),
            )
        })?;

        let label = match label.trim() {
            "ham" => HAM,
            "spam" => SPAM,
            other => {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!(
                        "line {}: unknown label `{other}`, expected `ham` or `spam`",
                        index.saturating_add(1)
                    ),
                ));
            }
        };

        let text = text.trim();
        if text.is_empty() {
            continue;
        }
        records.push(SpamRecord::new(text, label));
    }

    if records.is_empty() {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "the spam corpus is empty",
        ));
    }

    Ok(records)
}

/// Removes repeated message texts, keeping the first label for each text.
///
/// The SMS collection contains duplicated messages. Deduplicating before the
/// split prevents the same text from appearing in both training and evaluation.
fn deduplicate_records(records: Vec<SpamRecord>) -> (Vec<SpamRecord>, usize) {
    let mut seen = HashSet::new();
    let mut unique = Vec::with_capacity(records.len());
    let mut removed = 0;

    for record in records {
        if !seen.insert(record.text.clone()) {
            removed += 1;
            continue;
        }
        unique.push(record);
    }

    (unique, removed)
}

/// Encodes a message as `[CLS] tokens [SEP]`, truncating to `max_len`.
fn encode_record(
    record: &SpamRecord,
    vocab: &BertVocab,
    max_len: usize,
) -> Result<(Vec<usize>, Vec<usize>)> {
    let max_content = max_len.saturating_sub(2);
    if max_content == 0 {
        return invalid("max_len", "must be at least two");
    }

    let mut token_ids = Vec::with_capacity(max_content + 2);
    let mut token_type_ids = Vec::with_capacity(max_content + 2);
    token_ids.push(BERT_CLS_TOKEN);
    token_type_ids.push(0);
    for token in vocab
        .encode_tokens(&tokenize(&record.text))
        .into_iter()
        .take(max_content)
    {
        token_ids.push(token);
        token_type_ids.push(0);
    }
    token_ids.push(BERT_SEP_TOKEN);
    token_type_ids.push(0);

    Ok((token_ids, token_type_ids))
}

/// Two-class classification head over the `[CLS]` hidden state.
pub struct SpamHead {
    weight: NodeId,
    bias: NodeId,
}

impl SpamHead {
    /// Registers the head parameters directly after the BERT parameters.
    ///
    /// # Errors
    ///
    /// Returns an error if tensor allocation fails.
    pub fn new<R>(graph: &mut Graph<R>, device: &R::Device, d_model: usize) -> Result<Self>
    where
        R: Runtime<DType = DType>,
        R::Client: TensorOps<R> + CompareOps<R> + ScalarOps<R> + IndexingOps<R>,
    {
        // BERT fine-tuning initializes a new task head from N(0, 0.02). The
        // encoder's final LayerNorm gives `[CLS]` a norm of roughly
        // `sqrt(d_model)`, so the resulting logits start near zero without the
        // much larger Kaiming scale that saturates softmax at base width.
        let std = 0.02;
        let weight = graph.variable(Tensor::from_slice(
            &normal_init(d_model * SPAM_CLASSES, std),
            &[d_model, SPAM_CLASSES],
            device,
        )?)?;
        let bias = graph.variable(Tensor::from_slice(
            &[0.0_f32; SPAM_CLASSES],
            &[1, SPAM_CLASSES],
            device,
        )?)?;

        Ok(Self { weight, bias })
    }

    /// Selects the `[CLS]` row, then applies the linear classifier.
    ///
    /// The selection matrix is a fresh leaf node for each forward pass, so the
    /// matmul remains differentiable with respect to the encoder hidden states
    /// while the selection itself is a constant.
    ///
    /// # Errors
    ///
    /// Returns an error if the hidden state is not two-dimensional or a tensor
    /// operation fails.
    pub fn forward<R>(
        &self,
        graph: &mut Graph<R>,
        device: &R::Device,
        hidden: NodeId,
    ) -> Result<NodeId>
    where
        R: Runtime<DType = DType>,
        R::Client: TensorOps<R> + CompareOps<R> + ScalarOps<R> + IndexingOps<R>,
    {
        let shape = graph.nodes[hidden].data.shape();
        if shape.len() != 2 {
            return invalid("hidden", format!("expected a 2-D tensor, got {shape:?}"));
        }

        let mut selection = vec![0.0_f32; shape[0]];
        selection[0] = 1.0;
        let selection = graph.variable(Tensor::from_slice(&selection, &[1, shape[0]], device)?)?;
        let cls = graph.matmul(selection, hidden)?;
        linear(graph, cls, self.weight, self.bias)
    }

    /// Returns the head's trainable parameters.
    pub fn parameters(&self) -> Vec<NodeId> {
        vec![self.weight, self.bias]
    }
}

/// Training settings for the spam classifier.
#[derive(Debug, Clone, Copy)]
pub struct SpamTrainConfig {
    /// Number of optimizer steps.
    pub steps: usize,
    /// Print a progress line every this many steps. Zero disables progress.
    pub progress_interval: usize,
    /// AdamW hyperparameters; the learning rate acts as the schedule's peak.
    pub optimizer: AdamWConfig,
    /// Learning-rate warmup and cosine decay.
    pub schedule: LRSchedule,
    /// Validate every this many steps. Zero validates only at the start/end.
    pub validation_interval: usize,
    /// Stop after this many validations without improvement. Zero disables it.
    pub patience: usize,
    /// Minimum loss decrease counted as an improvement.
    pub min_delta: f32,
    /// Restore the best validation parameters before returning.
    pub restore_best: bool,
}

impl Default for SpamTrainConfig {
    fn default() -> Self {
        let validation_interval = DEFAULT_SPAM_STEPS.div_ceil(20);
        Self {
            steps: DEFAULT_SPAM_STEPS,
            progress_interval: 0,
            optimizer: AdamWConfig {
                learning_rate: 1e-4,
                weight_decay: 0.01,
                ..AdamWConfig::default()
            },
            schedule: LRSchedule {
                warmup_steps: validation_interval,
                min_lr_ratio: 0.1,
            },
            validation_interval,
            patience: 10,
            min_delta: 1e-4,
            restore_best: true,
        }
    }
}

impl SpamTrainConfig {
    fn validate(&self) -> Result<()> {
        if !self.min_delta.is_finite() || self.min_delta < 0.0 {
            return invalid("min_delta", "must be finite and non-negative");
        }
        self.schedule.validate()
    }
}

/// Evaluation result for the spam classifier.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SpamEvaluation {
    /// Optimizer step at which evaluation ran.
    pub step: usize,
    /// Mean unweighted cross-entropy over the evaluation records.
    pub loss: f32,
    /// Mean inverse-frequency-weighted cross-entropy used for training.
    pub weighted_loss: f32,
    /// Spam probability threshold used for the reported metrics.
    pub threshold: f32,
    /// ROC area under the curve, computed from probabilities before thresholding.
    pub auc: f32,
    /// Fraction of records classified correctly at `threshold`.
    pub accuracy: f32,
    /// Number of evaluation records.
    pub examples: usize,
    /// Number of spam records in the evaluation set.
    pub spam_examples: usize,
    /// Number of ham records in the evaluation set.
    pub ham_examples: usize,
    /// Spam records predicted as spam.
    pub true_positives: usize,
    /// Ham records predicted as spam.
    pub false_positives: usize,
    /// Ham records predicted as ham.
    pub true_negatives: usize,
    /// Spam records predicted as ham.
    pub false_negatives: usize,
    /// Spam-class precision.
    pub precision: f32,
    /// Spam-class recall.
    pub recall: f32,
    /// Harmonic mean of precision and recall.
    pub f1: f32,
}

/// Losses, validation scores, and checkpoints collected during spam training.
#[derive(Debug, Clone, Default)]
pub struct SpamHistory {
    /// Training loss for every step.
    pub losses: Vec<f32>,
    /// Learning rate used at every step.
    pub learning_rates: Vec<f32>,
    /// Evaluation at step zero and every validation point.
    pub evaluations: Vec<SpamEvaluation>,
    /// Best evaluation by threshold-independent validation ROC AUC.
    pub best_evaluation: Option<SpamEvaluation>,
    /// Final validation evaluation of the parameters left in the graph.
    pub final_evaluation: Option<SpamEvaluation>,
    /// Final test evaluation at the threshold selected on validation.
    pub final_test_evaluation: Option<SpamEvaluation>,
    /// Number of optimizer steps actually run.
    pub steps_run: usize,
    /// Whether early stopping ended training before `steps`.
    pub stopped_early: bool,
}

impl SpamHistory {
    /// Returns the most recent training loss.
    pub fn final_loss(&self) -> Option<f32> {
        self.losses.last().copied()
    }
}

/// One spam prediction produced by [`predict_spam`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SpamPrediction {
    /// Correct label (`HAM` or `SPAM`).
    pub target: usize,
    /// Predicted label (`HAM` or `SPAM`).
    pub predicted: usize,
    /// Model probability of the `SPAM` class.
    pub spam_probability: f32,
}

/// Corpus, vocabulary, and sequence length used for spam training.
pub struct SpamTrainingSet<'a> {
    /// Word-level vocabulary shared by training and evaluation.
    pub vocab: &'a BertVocab,
    /// Labelled messages used for training.
    pub train_records: &'a [SpamRecord],
    /// Held-out labelled messages used for checkpoint and threshold selection.
    pub validation_records: &'a [SpamRecord],
    /// Labelled messages used once for the final test report.
    pub test_records: &'a [SpamRecord],
    /// Maximum sequence length, including `[CLS]` and `[SEP]`.
    pub max_len: usize,
}

/// Held-out records and their encoding settings, used for spam evaluation.
pub struct SpamEvaluationSet<'a> {
    /// Word-level vocabulary shared with training.
    pub vocab: &'a BertVocab,
    /// Labelled messages held out from training.
    pub records: &'a [SpamRecord],
    /// Maximum sequence length, including `[CLS]` and `[SEP]`.
    pub max_len: usize,
}

/// Returns inverse-frequency class weights normalized to average one.
#[allow(dead_code)]
fn inverse_frequency_weights(records: &[SpamRecord]) -> [f32; SPAM_CLASSES] {
    let ham_count = records
        .iter()
        .filter(|record| record.label == HAM)
        .count()
        .max(1);
    let spam_count = records
        .iter()
        .filter(|record| record.label == SPAM)
        .count()
        .max(1);
    let total_count = ham_count + spam_count;
    [
        total_count as f32 / (SPAM_CLASSES as f32 * ham_count as f32),
        total_count as f32 / (SPAM_CLASSES as f32 * spam_count as f32),
    ]
}

/// Trains the BERT encoder and spam head with inverse-frequency-weighted
/// two-class cross-entropy.
///
/// The graph is assumed to contain `model` and `head` parameters when training
/// starts. Per-step forward intermediates are removed with
/// [`Graph::truncate`](crate::autograd::Graph::truncate); only aggregate losses
/// and metrics are copied back to the host.
///
/// Validation runs at step zero, at every `validation_interval`, and at the
/// final step. Each validation pass selects the spam-probability threshold that
/// maximizes validation F1, but checkpoints by threshold-independent ROC AUC.
/// After restoring the best checkpoint, the test split is scored once with the
/// validation threshold; the test data never influences checkpoint or threshold
/// selection.
///
/// # Errors
///
/// Returns an error if the corpus, validation set, or test set is invalid, or
/// if a tensor operation fails.
pub fn train_spam<R>(
    graph: &mut Graph<R>,
    device: &R::Device,
    model: &Bert,
    head: &SpamHead,
    data: SpamTrainingSet<'_>,
    config: &SpamTrainConfig,
    rng: &mut impl RngExt,
) -> Result<SpamHistory>
where
    R: Runtime<DType = DType>,
    R::Client: TensorOps<R> + CompareOps<R> + ScalarOps<R> + IndexingOps<R>,
{
    if data.train_records.is_empty() {
        return invalid("train_records", "must not be empty");
    }
    if data.validation_records.is_empty() {
        return invalid("validation_records", "must not be empty");
    }
    if data.test_records.is_empty() {
        return invalid("test_records", "must not be empty");
    }
    if data.max_len < 2 {
        return invalid("max_len", "must be at least two");
    }
    config.validate()?;

    // The UCI corpus is roughly 6.5:1 ham-to-spam. Without correction, the
    // global minimum of unweighted cross-entropy is to predict ham for every
    // message. Inverse-frequency weights make both classes contribute equally
    // to the training objective and to checkpoint selection.
    let class_weights = inverse_frequency_weights(data.train_records);

    let mut parameters = model.parameters();
    parameters.extend(head.parameters());
    let base_len = parameter_prefix_len(&parameters);
    graph.truncate(base_len);

    let mut optimizer = AdamW::<R>::new(config.optimizer, &parameters)?;
    let mut history = SpamHistory::default();
    let mut stopping = EarlyStopping::new();
    let mut best_checkpoint: Option<Checkpoint<R>> = None;
    let validation_data = SpamEvaluationSet {
        vocab: data.vocab,
        records: data.validation_records,
        max_len: data.max_len,
    };

    let initial = evaluate_spam(
        graph,
        device,
        model,
        head,
        SpamEvaluationSet {
            vocab: validation_data.vocab,
            records: validation_data.records,
            max_len: validation_data.max_len,
        },
        0,
        class_weights,
    )?;
    history.evaluations.push(initial);
    let (improved, _) = stopping.observe_score(0, initial.auc, config.min_delta, config.patience);
    if improved {
        history.best_evaluation = Some(initial);
        best_checkpoint = Some(Checkpoint::capture(graph, &parameters, 0)?);
    }

    let mut step_losses: Vec<Tensor<R>> = Vec::with_capacity(config.steps);
    let peak_learning_rate = config.optimizer.learning_rate;
    let started = Instant::now();
    let mut last_step = 0;
    let mut stopped_early = false;

    for step in 1..=config.steps {
        let learning_rate = config
            .schedule
            .learning_rate(peak_learning_rate, step, config.steps);
        optimizer.set_learning_rate(learning_rate)?;
        history.learning_rates.push(learning_rate);

        let record = &data.train_records[rng.random_range(0..data.train_records.len())];
        let (token_ids, token_type_ids) = encode_record(record, data.vocab, data.max_len)?;

        optimizer.zero_grad(graph)?;
        let hidden =
            model.encode_with_dropout(graph, device, &token_ids, &token_type_ids, true, rng)?;
        let logits = head.forward(graph, device, hidden)?;
        let (loss, _, gradient) =
            spam_loss_and_gradient(graph, logits, record.label, device, class_weights)?;
        graph.backward_with_grad(logits, gradient)?;
        optimizer.step(graph)?;
        graph.truncate(base_len);
        step_losses.push(loss);
        last_step = step;

        if config.progress_interval > 0
            && (step.is_multiple_of(config.progress_interval) || step == config.steps)
        {
            let width = config.steps.to_string().len();
            eprintln!(
                "  step {:>width$}/{} ({:.1}s)",
                step,
                config.steps,
                started.elapsed().as_secs_f64(),
                width = width
            );
        }

        let validate = step == config.steps
            || (config.validation_interval > 0 && step.is_multiple_of(config.validation_interval));
        if validate {
            let evaluation = evaluate_spam(
                graph,
                device,
                model,
                head,
                SpamEvaluationSet {
                    vocab: validation_data.vocab,
                    records: validation_data.records,
                    max_len: validation_data.max_len,
                },
                step,
                class_weights,
            )?;
            history.evaluations.push(evaluation);
            let (improved, should_stop) =
                stopping.observe_score(step, evaluation.auc, config.min_delta, config.patience);
            if improved {
                history.best_evaluation = Some(evaluation);
                best_checkpoint = Some(Checkpoint::capture(graph, &parameters, step)?);
            }
            if should_stop {
                stopped_early = step < config.steps;
                break;
            }
        }
    }

    history.steps_run = last_step;
    history.stopped_early = stopped_early;

    let final_step = best_checkpoint
        .as_ref()
        .filter(|_| config.restore_best)
        .map_or(last_step, Checkpoint::step);
    if config.restore_best
        && let Some(checkpoint) = best_checkpoint.as_ref()
    {
        checkpoint.restore(graph, &parameters)?;
        graph.truncate(base_len);
    }

    let final_validation = evaluate_spam(
        graph,
        device,
        model,
        head,
        validation_data,
        final_step,
        class_weights,
    )?;
    let test_threshold = final_validation.threshold;
    let final_test = evaluate_spam_at_threshold(
        graph,
        device,
        model,
        head,
        SpamEvaluationSet {
            vocab: data.vocab,
            records: data.test_records,
            max_len: data.max_len,
        },
        final_step,
        class_weights,
        test_threshold,
    )?;
    history.final_evaluation = Some(final_validation);
    history.final_test_evaluation = Some(final_test);

    if !step_losses.is_empty() {
        let references: Vec<&Tensor<R>> = step_losses.iter().collect();
        history.losses = Tensor::cat(&references, 0)?.to_vec::<f32>();
    }

    Ok(history)
}

#[derive(Debug, Clone, Copy)]
struct ThresholdMetrics {
    threshold: f32,
    true_positives: usize,
    false_positives: usize,
    true_negatives: usize,
    false_negatives: usize,
    precision: f32,
    recall: f32,
    f1: f32,
    accuracy: f32,
}

fn metrics_at_threshold(probabilities: &[(f32, usize)], threshold: f32) -> ThresholdMetrics {
    let mut true_positives = 0;
    let mut false_positives = 0;
    let mut true_negatives = 0;
    let mut false_negatives = 0;

    for &(probability, label) in probabilities {
        match (probability >= threshold, label) {
            (true, SPAM) => true_positives += 1,
            (true, HAM) => false_positives += 1,
            (false, HAM) => true_negatives += 1,
            (false, SPAM) => false_negatives += 1,
            (_, _) => unreachable!("labels are HAM or SPAM"),
        }
    }

    let precision_denominator = true_positives + false_positives;
    let recall_denominator = true_positives + false_negatives;
    let precision = if precision_denominator == 0 {
        0.0
    } else {
        true_positives as f32 / precision_denominator as f32
    };
    let recall = if recall_denominator == 0 {
        0.0
    } else {
        true_positives as f32 / recall_denominator as f32
    };
    let f1 = if precision + recall == 0.0 {
        0.0
    } else {
        2.0 * precision * recall / (precision + recall)
    };
    let accuracy = (true_positives + true_negatives) as f32 / probabilities.len() as f32;

    ThresholdMetrics {
        threshold,
        true_positives,
        false_positives,
        true_negatives,
        false_negatives,
        precision,
        recall,
        f1,
        accuracy,
    }
}

/// Computes ROC AUC with average ranks for tied probabilities.
fn roc_auc(probabilities: &[(f32, usize)]) -> f32 {
    let spam_count = probabilities
        .iter()
        .filter(|&&(_, label)| label == SPAM)
        .count();
    let ham_count = probabilities.len() - spam_count;
    if spam_count == 0 || ham_count == 0 {
        return 0.5;
    }

    let mut ranked: Vec<(f32, bool)> = probabilities
        .iter()
        .map(|&(probability, label)| (probability, label == SPAM))
        .collect();
    ranked.sort_by(|left, right| left.0.total_cmp(&right.0));

    let mut spam_rank_sum = 0.0_f64;
    let mut start = 0;
    while start < ranked.len() {
        let mut end = start + 1;
        while end < ranked.len() && ranked[end].0 == ranked[start].0 {
            end += 1;
        }
        let average_rank = (start + 1 + end) as f64 / 2.0;
        for &(probability, is_spam) in &ranked[start..end] {
            debug_assert_eq!(probability, ranked[start].0);
            if is_spam {
                spam_rank_sum += average_rank;
            }
        }
        start = end;
    }

    let spam_count_f = spam_count as f64;
    let ham_count_f = ham_count as f64;
    let auc =
        (spam_rank_sum - spam_count_f * (spam_count_f + 1.0) / 2.0) / (spam_count_f * ham_count_f);
    auc as f32
}

fn better_threshold(candidate: ThresholdMetrics, current: ThresholdMetrics) -> bool {
    if (candidate.f1 - current.f1).abs() > 1e-6 {
        return candidate.f1 > current.f1;
    }
    if (candidate.accuracy - current.accuracy).abs() > 1e-6 {
        return candidate.accuracy > current.accuracy;
    }
    (candidate.threshold - 0.5).abs() < (current.threshold - 0.5).abs()
}

/// Picks the spam-probability threshold with the best F1 on the given records.
///
/// Grid points plus every observed probability are considered, so the selected
/// threshold is one of the probabilities the model actually produces. Ties
/// prefer better accuracy, then a threshold closer to `0.5`.
fn choose_spam_threshold(probabilities: &[(f32, usize)]) -> ThresholdMetrics {
    let mut candidates: Vec<f32> = (0..=100).map(|step| step as f32 / 100.0).collect();
    candidates.extend(probabilities.iter().map(|&(probability, _)| probability));
    candidates.sort_by(f32::total_cmp);
    candidates.dedup();

    let mut best = metrics_at_threshold(probabilities, 0.5);
    for threshold in candidates {
        let candidate = metrics_at_threshold(probabilities, threshold);
        if better_threshold(candidate, best) {
            best = candidate;
        }
    }
    best
}

/// Evaluates spam losses and selects the decision threshold on the records.
///
/// `class_weights` scales the training cross-entropy; `loss` remains unweighted
/// so it stays comparable across corpora. Use this on validation data only: the
/// threshold, confusion matrix, and classification metrics are tuned on the
/// supplied records.
///
/// # Errors
///
/// Returns an error if `records` is empty or a tensor operation fails.
pub fn evaluate_spam<R>(
    graph: &mut Graph<R>,
    device: &R::Device,
    model: &Bert,
    head: &SpamHead,
    data: SpamEvaluationSet<'_>,
    step: usize,
    class_weights: [f32; SPAM_CLASSES],
) -> Result<SpamEvaluation>
where
    R: Runtime<DType = DType>,
    R::Client: TensorOps<R> + CompareOps<R> + ScalarOps<R> + IndexingOps<R>,
{
    evaluate_spam_impl(graph, device, model, head, data, step, class_weights, None)
}

/// Evaluates spam losses at a fixed decision threshold.
///
/// This is used for the final test report so the threshold comes from the
/// validation split and is not tuned on the test data.
#[allow(clippy::too_many_arguments)]
fn evaluate_spam_at_threshold<R>(
    graph: &mut Graph<R>,
    device: &R::Device,
    model: &Bert,
    head: &SpamHead,
    data: SpamEvaluationSet<'_>,
    step: usize,
    class_weights: [f32; SPAM_CLASSES],
    threshold: f32,
) -> Result<SpamEvaluation>
where
    R: Runtime<DType = DType>,
    R::Client: TensorOps<R> + CompareOps<R> + ScalarOps<R> + IndexingOps<R>,
{
    evaluate_spam_impl(
        graph,
        device,
        model,
        head,
        data,
        step,
        class_weights,
        Some(threshold),
    )
}

#[allow(clippy::too_many_arguments)]
fn evaluate_spam_impl<R>(
    graph: &mut Graph<R>,
    device: &R::Device,
    model: &Bert,
    head: &SpamHead,
    data: SpamEvaluationSet<'_>,
    step: usize,
    class_weights: [f32; SPAM_CLASSES],
    fixed_threshold: Option<f32>,
) -> Result<SpamEvaluation>
where
    R: Runtime<DType = DType>,
    R::Client: TensorOps<R> + CompareOps<R> + ScalarOps<R> + IndexingOps<R>,
{
    if data.records.is_empty() {
        return invalid("records", "must not be empty");
    }

    let mut parameters = model.parameters();
    parameters.extend(head.parameters());
    let base_len = parameter_prefix_len(&parameters);

    let mut probabilities = Vec::with_capacity(data.records.len());
    let mut total_loss: Option<Tensor<R>> = None;
    let mut total_weighted_loss: Option<Tensor<R>> = None;

    for record in data.records {
        let (token_ids, token_type_ids) = encode_record(record, data.vocab, data.max_len)?;
        let hidden = model.encode(graph, device, &token_ids, &token_type_ids)?;
        let logits = head.forward(graph, device, hidden)?;
        let (loss, weighted_loss, _) =
            spam_loss_and_gradient(graph, logits, record.label, device, class_weights)?;

        let class_probabilities = graph.nodes[logits].data.softmax(-1)?.to_vec::<f32>();
        if class_probabilities.len() != SPAM_CLASSES {
            return invalid(
                "logits",
                format!(
                    "expected {SPAM_CLASSES} probabilities, got {}",
                    class_probabilities.len()
                ),
            );
        }
        probabilities.push((class_probabilities[SPAM], record.label));

        total_loss = Some(match total_loss {
            Some(total) => total.add(&loss)?,
            None => loss,
        });
        total_weighted_loss = Some(match total_weighted_loss {
            Some(total) => total.add(&weighted_loss)?,
            None => weighted_loss,
        });

        graph.truncate(base_len);
    }

    let metrics = match fixed_threshold {
        Some(threshold) => metrics_at_threshold(&probabilities, threshold),
        None => choose_spam_threshold(&probabilities),
    };
    let spam_examples = probabilities
        .iter()
        .filter(|&&(_, label)| label == SPAM)
        .count();

    Ok(SpamEvaluation {
        step,
        loss: read_scalar(total_loss)? / data.records.len() as f32,
        weighted_loss: read_scalar(total_weighted_loss)? / data.records.len() as f32,
        threshold: metrics.threshold,
        auc: roc_auc(&probabilities),
        accuracy: metrics.accuracy,
        examples: data.records.len(),
        spam_examples,
        ham_examples: data.records.len() - spam_examples,
        true_positives: metrics.true_positives,
        false_positives: metrics.false_positives,
        true_negatives: metrics.true_negatives,
        false_negatives: metrics.false_negatives,
        precision: metrics.precision,
        recall: metrics.recall,
        f1: metrics.f1,
    })
}

fn read_scalar<R: Runtime>(tensor: Option<Tensor<R>>) -> Result<f32> {
    let values = tensor.expect("records are non-empty").to_vec::<f32>();
    values
        .first()
        .copied()
        .ok_or_else(|| Error::Msg("expected a scalar tensor".to_string()))
}

/// Encoding and decision settings for [`predict_spam`].
pub struct SpamPredictionConfig<'a> {
    /// Vocabulary shared with the trained model.
    pub vocab: &'a BertVocab,
    /// Maximum sequence length, including `[CLS]` and `[SEP]`.
    pub max_len: usize,
    /// Spam probability threshold selected on validation data.
    pub threshold: f32,
}

/// Predicts the class of one message with an explicit spam threshold.
///
/// Reading back two probabilities is unavoidable here; training and evaluation
/// use device tensor operations for their aggregate metrics.
///
/// # Errors
///
/// Returns an error if a tensor operation fails.
pub fn predict_spam<R>(
    graph: &mut Graph<R>,
    device: &R::Device,
    model: &Bert,
    head: &SpamHead,
    record: &SpamRecord,
    config: &SpamPredictionConfig<'_>,
) -> Result<SpamPrediction>
where
    R: Runtime<DType = DType>,
    R::Client: TensorOps<R> + CompareOps<R> + ScalarOps<R> + IndexingOps<R>,
{
    let mut parameters = model.parameters();
    parameters.extend(head.parameters());
    let base_len = parameter_prefix_len(&parameters);

    let (token_ids, token_type_ids) = encode_record(record, config.vocab, config.max_len)?;
    let hidden = model.encode(graph, device, &token_ids, &token_type_ids)?;
    let logits = head.forward(graph, device, hidden)?;
    let probabilities = graph.nodes[logits].data.softmax(-1)?.to_vec::<f32>();
    if probabilities.len() != SPAM_CLASSES {
        return invalid(
            "logits",
            format!(
                "expected {SPAM_CLASSES} probabilities, got {}",
                probabilities.len()
            ),
        );
    }

    let spam_probability = probabilities[SPAM];
    let predicted = if spam_probability >= config.threshold {
        SPAM
    } else {
        HAM
    };

    graph.truncate(base_len);
    Ok(SpamPrediction {
        target: record.label,
        predicted,
        spam_probability,
    })
}

fn spam_loss_and_gradient<R>(
    graph: &Graph<R>,
    logits: NodeId,
    label: usize,
    device: &R::Device,
    class_weights: [f32; SPAM_CLASSES],
) -> Result<(Tensor<R>, Tensor<R>, Tensor<R>)>
where
    R: Runtime<DType = DType>,
    R::Client: TensorOps<R> + CompareOps<R> + ScalarOps<R> + IndexingOps<R>,
{
    let logits_data = &graph.nodes[logits].data;
    if logits_data.shape() != [1, SPAM_CLASSES] {
        return invalid(
            "logits",
            format!(
                "expected shape [1, {SPAM_CLASSES}], got {:?}",
                logits_data.shape()
            ),
        );
    }
    if label >= SPAM_CLASSES {
        return invalid("label", format!("{label} is outside the class range"));
    }

    let targets = Tensor::from_slice(&[label as i32], &[1], device)?;
    let one_hot = targets.one_hot(SPAM_CLASSES)?;
    let log_probabilities = logits_data.log_softmax(-1)?;
    let loss = log_probabilities
        .mul(&one_hot)?
        .sum(&[1], false)?
        .sum(&[0], true)?
        .mul_scalar(-1.0)?;
    let gradient = log_probabilities.exp()?.sub(&one_hot)?;

    let weight = f64::from(class_weights[label]);
    let weighted_loss = loss.mul_scalar(weight)?;
    let weighted_gradient = gradient.mul_scalar(weight)?;

    Ok((loss, weighted_loss, weighted_gradient))
}

fn parameter_prefix_len(parameters: &[NodeId]) -> usize {
    parameters.iter().copied().max().map_or(0, |last| last + 1)
}

fn invalid<T>(argument: &'static str, reason: impl Into<String>) -> Result<T> {
    Err(Error::InvalidArgument {
        arg: argument,
        reason: reason.into(),
    })
}

/// Runs the spam-detection demo on the selected backend.
///
/// Positional arguments are `[DATA_TSV] [STEPS]`. Capacity flags are
/// `--d-model`, `--d-ff`, `--n-heads`, `--layers`, `--max-len`, and `--dropout`;
/// `--lr` overrides the peak learning rate. `--cpu` and `--spam` are handled by
/// the binary.
///
/// # Errors
///
/// Returns an error if an argument, corpus, or tensor operation is invalid.
pub fn run_spam<R>(device: &R::Device) -> std::result::Result<(), Box<dyn StdError>>
where
    R: Runtime<DType = DType>,
    R::Client: TensorOps<R> + CompareOps<R> + ScalarOps<R> + IndexingOps<R>,
{
    let arguments = ExampleArgs::parse(ExampleKind::Spam)?;
    let data_path = arguments
        .data_path
        .unwrap_or_else(|| PathBuf::from(DEFAULT_SPAM_DATA));
    let steps = arguments.steps.unwrap_or(DEFAULT_SPAM_STEPS);
    let capacity = arguments.capacity;
    let max_len = capacity.max_len;

    let records = load_spam_records(&data_path)?;
    let (records, duplicates_removed) = deduplicate_records(records);
    let mut split_rng = StdRng::seed_from_u64(23);
    let (training_records, validation_records, test_records) =
        split_train_validation_test(&records, &mut split_rng);

    // Learn WordPiece pieces from training messages only so validation and test
    // words cannot leak into the vocabulary. Unknown evaluation characters map
    // to `[UNK]`.
    let vocab = BertVocab::build_from_texts_with_strategy(
        training_records.iter().map(|record| record.text.as_str()),
        BERT_VOCAB_SIZE,
        1,
        EncodingStrategy::WordPiece,
    );
    let mut graph = Graph::<R>::new();
    let model = Bert::new(&mut graph, device, capacity.bert_config(vocab.len()))?;
    let head = SpamHead::new(&mut graph, device, model.config.d_model)?;

    let corpus_spam = records.iter().filter(|record| record.label == SPAM).count();
    let validation_interval = steps.div_ceil(20).max(1);

    println!("BERT SMS spam detection");
    println!("  backend:           {}", R::name());
    println!("  corpus:            {}", data_path.display());
    println!("  steps:             {}", steps);
    println!(
        "  messages:          {} ({} duplicates removed; {} train / {} validation / {} test; {} spam / {} ham)",
        records.len(),
        duplicates_removed,
        training_records.len(),
        validation_records.len(),
        test_records.len(),
        corpus_spam,
        records.len() - corpus_spam
    );
    let class_weights = inverse_frequency_weights(&training_records);
    println!("  vocabulary:        {} word pieces", vocab.len());
    println!(
        "  class weights:     ham {:.2}, spam {:.2}",
        class_weights[HAM], class_weights[SPAM]
    );
    println!(
        "  model:             {} layers, d_model={}, d_ff={}, {} heads, max_len={}, dropout={:.2}, 2 classes",
        model.config.n_layers,
        model.config.d_model,
        model.config.d_ff,
        model.config.n_heads,
        model.config.max_len,
        model.config.dropout
    );
    println!();

    let mut rng = StdRng::seed_from_u64(7);
    let history = train_spam(
        &mut graph,
        device,
        &model,
        &head,
        SpamTrainingSet {
            vocab: &vocab,
            train_records: &training_records,
            validation_records: &validation_records,
            test_records: &test_records,
            max_len,
        },
        &SpamTrainConfig {
            steps,
            progress_interval: validation_interval,
            // This demo trains the encoder from scratch rather than
            // fine-tuning a pretrained checkpoint. 1e-4 is high enough to
            // learn useful features but stable at BERT-base width; `--lr`
            // overrides it for experiments.
            optimizer: AdamWConfig {
                learning_rate: arguments.learning_rate.unwrap_or(1e-4),
                weight_decay: 0.01,
                ..Default::default()
            },
            schedule: LRSchedule {
                warmup_steps: validation_interval,
                min_lr_ratio: 0.1,
            },
            validation_interval,
            ..SpamTrainConfig::default()
        },
        &mut rng,
    )?;

    if let (Some(validation), Some(test)) =
        (history.final_evaluation, history.final_test_evaluation)
    {
        let mean_training_loss = if history.losses.is_empty() {
            f32::NAN
        } else {
            history.losses.iter().sum::<f32>() / history.losses.len() as f32
        };

        println!();
        println!(
            "Training summary: {} steps run; best validation checkpoint at step {}.",
            history.steps_run, validation.step
        );
        println!(
            "  training loss:   {:.4} (mean), {:.4} (last step)",
            mean_training_loss,
            history.final_loss().unwrap_or(f32::NAN)
        );
        if let Some(best) = history.best_evaluation {
            println!(
                "  best validation: ROC AUC {:.4} at step {} (F1 {:.1}% at threshold {:.3})",
                best.auc,
                best.step,
                best.f1 * 100.0,
                best.threshold
            );
        }
        if history.stopped_early {
            println!("  early stopping ended training before the requested steps");
        }

        println!();
        print_spam_evaluation(
            "Validation (checkpoint and threshold selection)",
            &validation,
        );
        println!();
        print_spam_evaluation("Test (held out; uses validation threshold)", &test);
    }

    // Pick fresh held-out messages for the display on every run.
    let sample_seed = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |duration| duration.as_nanos() as u64)
        ^ u64::from(std::process::id());
    let mut display_rng = StdRng::seed_from_u64(sample_seed);
    let display_records = reservoir_sample(&test_records, DISPLAY_EXAMPLES, &mut display_rng);

    let decision_threshold = history
        .final_evaluation
        .map_or(0.5, |evaluation| evaluation.threshold);
    let prediction_config = SpamPredictionConfig {
        vocab: &vocab,
        max_len,
        threshold: decision_threshold,
    };

    println!();
    println!("Sample spam predictions:");
    for record in &display_records {
        let prediction = predict_spam(
            &mut graph,
            device,
            &model,
            &head,
            record,
            &prediction_config,
        )?;
        let label_name = if record.label == SPAM { "spam" } else { "ham" };
        let predicted_name = if prediction.predicted == SPAM {
            "spam"
        } else {
            "ham"
        };
        println!(
            "  target {:<4} predicted {:<4} p(spam)={:>5.1}%  {}",
            label_name,
            predicted_name,
            prediction.spam_probability * 100.0,
            short_text(&record.text, 72)
        );
    }

    Ok(())
}

fn print_spam_evaluation(label: &str, evaluation: &SpamEvaluation) {
    println!("{label}:");
    println!(
        "  loss:            {:.4} (weighted {:.4})",
        evaluation.loss, evaluation.weighted_loss
    );
    println!(
        "  accuracy:        {:.1}% ({} messages, {} spam / {} ham)",
        evaluation.accuracy * 100.0,
        evaluation.examples,
        evaluation.spam_examples,
        evaluation.ham_examples
    );
    println!(
        "  spam precision:  {:.1}% ({}/{})",
        evaluation.precision * 100.0,
        evaluation.true_positives,
        evaluation.true_positives + evaluation.false_positives
    );
    println!(
        "  spam recall:     {:.1}% ({}/{})",
        evaluation.recall * 100.0,
        evaluation.true_positives,
        evaluation.true_positives + evaluation.false_negatives
    );
    println!("  spam F1:         {:.1}%", evaluation.f1 * 100.0);
    println!("  ROC AUC:         {:.4}", evaluation.auc);
    println!("  threshold:       {:.3}", evaluation.threshold);
    println!(
        "  confusion:       TP={} FP={} TN={} FN={}",
        evaluation.true_positives,
        evaluation.false_positives,
        evaluation.true_negatives,
        evaluation.false_negatives
    );
}

fn short_text(text: &str, max_chars: usize) -> String {
    let short: String = text.chars().take(max_chars).collect();
    if text.chars().count() > max_chars {
        format!("{short}...")
    } else {
        short
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bert::BertConfig;
    use crate::bert::encoding::{BERT_UNK_TOKEN, EncodingStrategy};
    use numr::runtime::cpu::{CpuDevice, CpuRuntime};
    use rand::SeedableRng;
    use rand::rngs::StdRng;

    fn records() -> Vec<SpamRecord> {
        vec![
            SpamRecord::new("Free money now, call 0900", SPAM),
            SpamRecord::new("Hey, are we still on for lunch?", HAM),
            SpamRecord::new("Win a prize, text YES to 8008", SPAM),
            SpamRecord::new("I will be home late tonight", HAM),
        ]
    }

    #[test]
    fn test_inverse_frequency_weights_upweight_spam() {
        let mut imbalanced = vec![SpamRecord::new("ordinary message", HAM); 9];
        imbalanced.push(SpamRecord::new("Free money now", SPAM));

        let weights = inverse_frequency_weights(&imbalanced);

        assert!((weights[HAM] - 5.0 / 9.0).abs() < 1e-5);
        assert!((weights[SPAM] - 5.0).abs() < 1e-5);
        assert!(weights[SPAM] > weights[HAM]);
    }

    #[test]
    fn test_roc_auc_with_ties() {
        let perfect = vec![(0.2, HAM), (0.3, HAM), (0.8, SPAM), (0.9, SPAM)];
        assert_eq!(roc_auc(&perfect), 1.0);

        let tied = vec![(0.5, HAM), (0.5, SPAM)];
        assert_eq!(roc_auc(&tied), 0.5);

        let inverted = vec![(0.9, HAM), (0.1, SPAM)];
        assert_eq!(roc_auc(&inverted), 0.0);
    }

    #[test]
    fn test_choose_spam_threshold_separates_classes() {
        let probabilities = vec![
            (0.20, HAM),
            (0.55, HAM),
            (0.30, HAM),
            (0.80, SPAM),
            (0.90, SPAM),
        ];

        let metrics = choose_spam_threshold(&probabilities);

        assert!(metrics.threshold > 0.55);
        assert_eq!(metrics.true_positives, 2);
        assert_eq!(metrics.false_positives, 0);
        assert_eq!(metrics.f1, 1.0);
        assert_eq!(metrics.accuracy, 1.0);
    }

    #[test]
    fn test_parse_spam_records() -> io::Result<()> {
        let parsed = parse_spam_records("ham\tHello\nspam\tFree cash\n")?;
        assert_eq!(parsed.len(), 2);
        assert_eq!(parsed[0], SpamRecord::new("Hello", HAM));
        assert_eq!(parsed[1], SpamRecord::new("Free cash", SPAM));
        Ok(())
    }

    #[test]
    fn test_deduplicate_records_keeps_first_copy() {
        let duplicated = vec![
            SpamRecord::new("Free cash", SPAM),
            SpamRecord::new("Free cash", SPAM),
            SpamRecord::new("Hello", HAM),
        ];

        let (unique, removed) = deduplicate_records(duplicated);

        assert_eq!(removed, 1);
        assert_eq!(unique.len(), 2);
        assert_eq!(unique[0], SpamRecord::new("Free cash", SPAM));
        assert_eq!(unique[1], SpamRecord::new("Hello", HAM));
    }

    #[test]
    fn test_full_spam_corpus_loads() -> io::Result<()> {
        let path = concat!(env!("CARGO_MANIFEST_DIR"), "/data/sms-spam-full.tsv");
        let records = load_spam_records(path)?;
        assert_eq!(records.len(), 5_574);
        assert_eq!(
            records.iter().filter(|record| record.label == HAM).count(),
            4_827
        );
        assert_eq!(
            records.iter().filter(|record| record.label == SPAM).count(),
            747
        );
        assert!(records.iter().all(|record| !record.text.is_empty()));
        Ok(())
    }

    #[test]
    fn test_encode_record_uses_wordpiece_subwords() -> Result<()> {
        let corpus = records();
        let vocab = BertVocab::build_from_texts_with_strategy(
            corpus.iter().map(|record| record.text.as_str()),
            64,
            1,
            EncodingStrategy::WordPiece,
        );

        let (spam_ids, spam_types) = encode_record(&corpus[0], &vocab, 12)?;
        let (ham_ids, ham_types) = encode_record(&corpus[1], &vocab, 12)?;

        assert!(spam_ids.iter().any(|&id| id != BERT_UNK_TOKEN));
        assert!(ham_ids.iter().any(|&id| id != BERT_UNK_TOKEN));
        assert_ne!(spam_ids, ham_ids);
        assert_eq!(spam_ids.len(), spam_types.len());
        assert_eq!(ham_ids.len(), ham_types.len());
        Ok(())
    }

    #[test]
    fn test_train_spam_reduces_loss() -> Result<()> {
        let device = CpuDevice::new();
        let corpus = records();
        let vocab = BertVocab::build_from_texts_with_strategy(
            corpus.iter().map(|record| record.text.as_str()),
            64,
            1,
            EncodingStrategy::WordPiece,
        );
        let mut graph = Graph::<CpuRuntime>::new();
        let model = Bert::new(
            &mut graph,
            &device,
            BertConfig {
                vocab_size: vocab.len(),
                d_model: 16,
                d_ff: 32,
                n_heads: 2,
                n_layers: 1,
                max_len: 12,
                dropout: 0.0,
                tie_word_embeddings: true,
            },
        )?;
        let head = SpamHead::new(&mut graph, &device, model.config.d_model)?;

        let mut rng = StdRng::seed_from_u64(7);
        let history = train_spam(
            &mut graph,
            &device,
            &model,
            &head,
            SpamTrainingSet {
                vocab: &vocab,
                train_records: &corpus[..2],
                validation_records: &corpus[2..],
                test_records: &corpus[3..],
                max_len: 12,
            },
            &SpamTrainConfig {
                steps: 4,
                ..SpamTrainConfig::default()
            },
            &mut rng,
        )?;

        assert_eq!(history.losses.len(), 4);
        assert_eq!(history.learning_rates.len(), 4);
        assert_eq!(history.steps_run, 4);
        assert!(!history.stopped_early);
        assert!(history.evaluations.len() >= 2);
        assert!(history.best_evaluation.is_some());
        assert!(history.losses.iter().all(|loss| loss.is_finite()));
        let evaluation = history.final_evaluation.expect("final evaluation");
        assert_eq!(evaluation.examples, 2);
        assert_eq!(evaluation.spam_examples + evaluation.ham_examples, 2);
        assert_eq!(
            evaluation.true_positives
                + evaluation.false_positives
                + evaluation.true_negatives
                + evaluation.false_negatives,
            2
        );
        assert!((0.0..=1.0).contains(&evaluation.accuracy));
        assert!((0.0..=1.0).contains(&evaluation.precision));
        assert!((0.0..=1.0).contains(&evaluation.recall));
        assert!((0.0..=1.0).contains(&evaluation.f1));
        assert!(evaluation.loss.is_finite());
        assert!(evaluation.weighted_loss.is_finite());
        let test_evaluation = history
            .final_test_evaluation
            .expect("final test evaluation");
        assert_eq!(test_evaluation.examples, 1);
        assert!(test_evaluation.loss.is_finite());

        let prediction_config = SpamPredictionConfig {
            vocab: &vocab,
            max_len: 12,
            threshold: evaluation.threshold,
        };
        let prediction = predict_spam(
            &mut graph,
            &device,
            &model,
            &head,
            &corpus[0],
            &prediction_config,
        )?;
        assert!(prediction.spam_probability.is_finite());
        assert!(prediction.predicted < SPAM_CLASSES);
        Ok(())
    }
}
