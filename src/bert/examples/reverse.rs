//! Toy fixed-length sequence-reversal example on top of encoder-only BERT.
//!
//! BERT has no decoder, so this demo treats reversal as per-position token
//! classification rather than autoregressive generation. The encoder reads
//! `[CLS] d1 d2 ... dL [SEP]`; a linear head predicts one vocabulary token at
//! every content position, and the targets are `dL ... d1`. The head is
//! registered immediately after the BERT parameters so one AdamW instance
//! updates the whole model.
//!
//! Sequences contain distinct digits sampled without replacement from ten
//! digit tokens. A fixed synthetic pool is split deterministically into train,
//! validation, and test sets. Validation selects the checkpoint, and the test
//! split is scored once at the end.
//!
//! This is supervised token classification, not masked-language modeling. The
//! model does not generate a reversed sequence one token at a time, and it does
//! not support variable-length inputs.

use super::{
    Checkpoint, DEFAULT_REVERSE_SEQ_LEN, DEFAULT_REVERSE_STEPS, EarlyStopping, ExampleArgs,
    ExampleKind, split_train_validation_test,
};
use crate::autograd::{Graph, NodeId};
use crate::bert::Bert;
use crate::bert::encoding::{
    BERT_CLS_TOKEN, BERT_SEP_TOKEN, BERT_UNK_TOKEN, BertVocab, EncodingStrategy,
};
use crate::training::{AdamW, AdamWConfig, LRSchedule};
use crate::transformer::{linear, normal_init};
use numr::dtype::DType;
use numr::error::{Error, Result};
use numr::ops::{CompareOps, GemmEpilogueOps, ScalarOps, TensorOps};
use numr::prelude::*;
use numr::runtime::Runtime;
use rand::RngExt;
use rand::SeedableRng;
use rand::rngs::StdRng;
use std::collections::HashSet;
use std::error::Error as StdError;

/// Number of digit tokens available to the reversal task.
pub const REVERSE_DIGITS: usize = 10;
/// Number of unique synthetic sequences generated before splitting.
const REVERSE_POOL_EXAMPLES: usize = 1_024;
/// Number of held-out sequences displayed after training.
const DISPLAY_EXAMPLES: usize = 5;

/// One reversal example: the content tokens in input order.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ReverseExample {
    /// Digit token IDs, sampled without replacement.
    pub tokens: Vec<usize>,
}

impl ReverseExample {
    /// Returns the encoder input `[CLS] tokens [SEP]`.
    pub fn input_ids(&self) -> Vec<usize> {
        let mut input = Vec::with_capacity(self.tokens.len() + 2);
        input.push(BERT_CLS_TOKEN);
        input.extend_from_slice(&self.tokens);
        input.push(BERT_SEP_TOKEN);
        input
    }

    /// Returns all-zero segment IDs for the single input segment.
    pub fn token_type_ids(&self) -> Vec<usize> {
        vec![0; self.tokens.len() + 2]
    }

    /// Returns the expected output: the content tokens in reverse order.
    pub fn targets(&self) -> Vec<usize> {
        self.tokens.iter().rev().copied().collect()
    }
}

/// Builds a word-level vocabulary containing the ten digits.
pub fn reverse_vocab() -> BertVocab {
    BertVocab::build_from_texts_with_strategy(
        ["0 1 2 3 4 5 6 7 8 9"],
        32,
        1,
        EncodingStrategy::Word,
    )
}

/// Looks up the token ID for each digit in `vocab`.
///
/// # Errors
///
/// Returns an error if a digit is missing from the vocabulary or maps to
/// `[UNK]`.
pub fn digit_token_ids(vocab: &BertVocab) -> Result<Vec<usize>> {
    let ids: Vec<usize> = (0..REVERSE_DIGITS)
        .map(|digit| vocab.id(&digit.to_string()))
        .collect();

    if ids.contains(&BERT_UNK_TOKEN) {
        return invalid("vocab", "does not contain every digit token");
    }
    let unique: HashSet<usize> = ids.iter().copied().collect();
    if unique.len() != ids.len() {
        return invalid("vocab", "maps multiple digits to the same token");
    }
    Ok(ids)
}

/// Samples one reversal input with distinct digits.
///
/// # Errors
///
/// Returns an error if `seq_len` is zero or longer than `digit_ids`.
pub fn sample_reversal(
    digit_ids: &[usize],
    seq_len: usize,
    rng: &mut impl RngExt,
) -> Result<ReverseExample> {
    if seq_len == 0 || seq_len > digit_ids.len() {
        return invalid(
            "seq_len",
            format!(
                "must be between 1 and {} for the reversal task",
                digit_ids.len()
            ),
        );
    }

    // Partial Fisher-Yates shuffle: the first `seq_len` entries are a uniform
    // sample without replacement.
    let mut digits = digit_ids.to_vec();
    for index in 0..seq_len {
        let swap_with = index + rng.random_range(0..digits.len() - index);
        digits.swap(index, swap_with);
    }
    digits.truncate(seq_len);

    Ok(ReverseExample { tokens: digits })
}

/// Returns the number of length-`length` sequences over `alphabet` symbols.
fn permutation_count(alphabet: usize, length: usize) -> usize {
    if length > alphabet {
        return 0;
    }
    (0..length)
        .try_fold(1_usize, |count, index| count.checked_mul(alphabet - index))
        .unwrap_or(usize::MAX)
}

/// Generates up to `count` distinct synthetic sequences.
///
/// The pool is capped at the number of distinct sequences that exist for the
/// chosen alphabet and length, so short sequences still produce a valid demo.
fn generate_unique_examples(
    count: usize,
    digit_ids: &[usize],
    seq_len: usize,
    rng: &mut impl RngExt,
) -> Result<Vec<ReverseExample>> {
    let total = permutation_count(digit_ids.len(), seq_len);
    if total == 0 {
        return invalid(
            "seq_len",
            format!(
                "must be between 1 and {} for the reversal task",
                digit_ids.len()
            ),
        );
    }

    let target = count.min(total);
    let max_attempts = target.saturating_mul(128).saturating_add(1_024);
    let mut seen = HashSet::with_capacity(target);
    let mut examples = Vec::with_capacity(target);
    let mut attempts = 0;

    while examples.len() < target && attempts < max_attempts {
        attempts += 1;
        let example = sample_reversal(digit_ids, seq_len, rng)?;
        if seen.insert(example.tokens.clone()) {
            examples.push(example);
        }
    }

    if examples.len() < target {
        return invalid(
            "examples",
            format!(
                "could only generate {} of {target} distinct reversal sequences",
                examples.len()
            ),
        );
    }
    Ok(examples)
}

/// Per-position vocabulary classification head.
///
/// The head maps every encoder hidden state `[seq_len, d_model]` to vocabulary
/// logits `[seq_len, vocab_size]`. It is initialized from `N(0, 0.02)`, the
/// usual scale for a newly added BERT fine-tuning head.
pub struct ReverseHead {
    weight: NodeId,
    bias: NodeId,
}

impl ReverseHead {
    /// Registers the head parameters after the BERT parameters.
    ///
    /// # Errors
    ///
    /// Returns an error if a dimension is zero or tensor allocation fails.
    pub fn new<R>(
        graph: &mut Graph<R>,
        device: &R::Device,
        d_model: usize,
        vocab_size: usize,
    ) -> Result<Self>
    where
        R: Runtime<DType = DType>,
        R::Client: TensorOps<R> + CompareOps<R> + ScalarOps<R> + IndexingOps<R> + GemmEpilogueOps<R>,
    {
        if d_model == 0 || vocab_size == 0 {
            return invalid("head dimensions", "must be greater than zero");
        }

        let std = 0.02;
        let weight = graph.variable(Tensor::from_slice(
            &normal_init(d_model * vocab_size, std),
            &[d_model, vocab_size],
            device,
        )?)?;
        let bias = graph.variable(Tensor::zeros(&[1, vocab_size], DType::F32, device)?)?;

        Ok(Self { weight, bias })
    }

    /// Applies the linear projection to every position.
    ///
    /// # Errors
    ///
    /// Returns an error if a tensor operation fails.
    pub fn forward<R>(&self, graph: &mut Graph<R>, hidden: NodeId) -> Result<NodeId>
    where
        R: Runtime<DType = DType>,
        R::Client: TensorOps<R> + CompareOps<R> + ScalarOps<R> + IndexingOps<R> + GemmEpilogueOps<R>,
    {
        linear(graph, hidden, self.weight, self.bias)
    }

    /// Returns the head's trainable parameters.
    pub fn parameters(&self) -> Vec<NodeId> {
        vec![self.weight, self.bias]
    }
}

/// Training settings for sequence reversal.
#[derive(Debug, Clone, Copy)]
pub struct ReverseTrainConfig {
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

impl Default for ReverseTrainConfig {
    fn default() -> Self {
        let validation_interval = DEFAULT_REVERSE_STEPS.div_ceil(20);
        Self {
            steps: DEFAULT_REVERSE_STEPS,
            progress_interval: 0,
            optimizer: AdamWConfig {
                learning_rate: 3e-3,
                weight_decay: 0.01,
                ..AdamWConfig::default()
            },
            schedule: LRSchedule {
                warmup_steps: 100.min(validation_interval),
                min_lr_ratio: 0.1,
            },
            validation_interval,
            patience: 10,
            min_delta: 1e-4,
            restore_best: true,
        }
    }
}

impl ReverseTrainConfig {
    fn validate(&self) -> Result<()> {
        if !self.min_delta.is_finite() || self.min_delta < 0.0 {
            return invalid("min_delta", "must be finite and non-negative");
        }
        self.schedule.validate()
    }
}

/// Evaluation result for a fixed set of reversal examples.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ReverseEvaluation {
    /// Optimizer step at which evaluation ran.
    pub step: usize,
    /// Mean per-position cross-entropy.
    pub loss: f32,
    /// Fraction of content positions predicted correctly.
    pub token_accuracy: f32,
    /// Fraction of sequences whose every position is correct.
    pub exact_match: f32,
    /// Number of sequences evaluated.
    pub examples: usize,
    /// Number of content positions evaluated across all sequences.
    pub tokens: usize,
}

/// Losses, validation scores, and checkpoints collected during training.
#[derive(Debug, Clone, Default)]
pub struct ReverseHistory {
    /// Training loss for every step.
    pub losses: Vec<f32>,
    /// Learning rate used at every step.
    pub learning_rates: Vec<f32>,
    /// Evaluation at step zero and every validation point.
    pub evaluations: Vec<ReverseEvaluation>,
    /// Best evaluation by validation loss.
    pub best_evaluation: Option<ReverseEvaluation>,
    /// Final validation evaluation of the parameters left in the graph.
    pub final_evaluation: Option<ReverseEvaluation>,
    /// Final evaluation on the untouched test split.
    pub final_test_evaluation: Option<ReverseEvaluation>,
    /// Number of optimizer steps actually run.
    pub steps_run: usize,
    /// Whether early stopping ended training before `steps`.
    pub stopped_early: bool,
}

impl ReverseHistory {
    /// Returns the most recent training loss.
    pub fn final_loss(&self) -> Option<f32> {
        self.losses.last().copied()
    }
}

/// One per-position reversal prediction.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ReversePrediction {
    /// Token that should appear at this output position.
    pub target: usize,
    /// Token with the largest logit.
    pub predicted: usize,
    /// Softmax probability assigned to the predicted token.
    pub confidence: f32,
}

/// Corpus split used for reversal training and evaluation.
pub struct ReverseTrainingSet<'a> {
    /// Synthetic sequences sampled during training.
    pub train_examples: &'a [ReverseExample],
    /// Fixed sequences used for checkpoint selection.
    pub validation_examples: &'a [ReverseExample],
    /// Fixed sequences used once for the final test report.
    pub test_examples: &'a [ReverseExample],
}

/// Trains the BERT encoder and per-position reversal head.
///
/// The graph is assumed to contain `model` and `head` parameters when training
/// starts. Per-step forward intermediates are removed with
/// [`Graph::truncate`](crate::autograd::Graph::truncate); the training loss and
/// its logit gradient are computed on the device.
///
/// Validation runs at step zero, at every `validation_interval`, and at the
/// final step. Checkpoint selection uses validation loss; after restoring the
/// best checkpoint, the test split is scored once.
///
/// # Errors
///
/// Returns an error if a dataset is empty, an example does not fit the model,
/// the configuration is invalid, or a tensor operation fails.
pub fn train_reverse<R>(
    graph: &mut Graph<R>,
    device: &R::Device,
    model: &Bert,
    head: &ReverseHead,
    data: ReverseTrainingSet<'_>,
    config: &ReverseTrainConfig,
    rng: &mut impl RngExt,
) -> Result<ReverseHistory>
where
    R: Runtime<DType = DType>,
    R::Client: TensorOps<R> + CompareOps<R> + ScalarOps<R> + IndexingOps<R> + GemmEpilogueOps<R>,
{
    validate_examples(data.train_examples, "train_examples", model)?;
    validate_examples(data.validation_examples, "validation_examples", model)?;
    validate_examples(data.test_examples, "test_examples", model)?;
    config.validate()?;

    let mut parameters = model.parameters();
    parameters.extend(head.parameters());
    let base_len = parameter_prefix_len(&parameters);
    graph.truncate(base_len);

    let mut optimizer = AdamW::<R>::new(config.optimizer, &parameters)?;
    let mut history = ReverseHistory::default();
    let mut stopping = EarlyStopping::new();
    let mut best_checkpoint: Option<Checkpoint<R>> = None;

    let initial = evaluate_reverse(graph, device, model, head, data.validation_examples, 0)?;
    history.evaluations.push(initial);
    let (improved, _) = stopping.observe(initial.loss, config.min_delta, config.patience);
    if improved {
        history.best_evaluation = Some(initial);
        best_checkpoint = Some(Checkpoint::capture(graph, &parameters, 0)?);
    }

    let mut step_losses: Vec<Tensor<R>> = Vec::with_capacity(config.steps);
    let peak_learning_rate = config.optimizer.learning_rate;
    let started = std::time::Instant::now();
    let mut last_step = 0;
    let mut stopped_early = false;

    for step in 1..=config.steps {
        let learning_rate = config
            .schedule
            .learning_rate(peak_learning_rate, step, config.steps);
        optimizer.set_learning_rate(learning_rate)?;
        history.learning_rates.push(learning_rate);

        let example = &data.train_examples[rng.random_range(0..data.train_examples.len())];
        let token_ids = example.input_ids();
        let token_type_ids = example.token_type_ids();

        optimizer.zero_grad(graph)?;
        let hidden =
            model.encode_with_dropout(graph, device, &token_ids, &token_type_ids, true, rng)?;
        let content_hidden = graph.narrow(hidden, 0, 1, example.tokens.len())?;
        let logits = head.forward(graph, content_hidden)?;
        let (loss, gradient) =
            reverse_loss_and_gradient(graph, logits, example, model.vocab_size(), device)?;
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
            let evaluation =
                evaluate_reverse(graph, device, model, head, data.validation_examples, step)?;
            history.evaluations.push(evaluation);
            let (improved, should_stop) =
                stopping.observe(evaluation.loss, config.min_delta, config.patience);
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

    let restored_best = if config.restore_best
        && let Some(checkpoint) = best_checkpoint.as_ref()
    {
        checkpoint.restore(graph, &parameters)?;
        graph.truncate(base_len);
        true
    } else {
        false
    };

    let final_evaluation = if restored_best
        && let Some(best) = history.best_evaluation
    {
        best
    } else if let Some(&last_eval) = history.evaluations.last()
        && last_eval.step == last_step
    {
        last_eval
    } else {
        evaluate_reverse(
            graph,
            device,
            model,
            head,
            data.validation_examples,
            last_step,
        )?
    };
    let final_step = final_evaluation.step;
    history.final_evaluation = Some(final_evaluation);
    history.final_test_evaluation = Some(evaluate_reverse(
        graph,
        device,
        model,
        head,
        data.test_examples,
        final_step,
    )?);

    if !step_losses.is_empty() {
        let references: Vec<&Tensor<R>> = step_losses.iter().collect();
        history.losses = Tensor::cat(&references, 0)?.to_vec::<f32>();
    }

    Ok(history)
}

fn validate_examples(examples: &[ReverseExample], name: &'static str, model: &Bert) -> Result<()> {
    if examples.is_empty() {
        return invalid(name, "must not be empty");
    }
    for example in examples {
        if example.tokens.is_empty() {
            return invalid(name, "contains an empty sequence");
        }
        if example.tokens.len() + 2 > model.config.max_len {
            return invalid(
                name,
                format!(
                    "a sequence of length {} exceeds max_len {}",
                    example.tokens.len() + 2,
                    model.config.max_len
                ),
            );
        }
        if example
            .tokens
            .iter()
            .any(|&token| token >= model.vocab_size())
        {
            return invalid(name, "contains a token outside the vocabulary");
        }
    }
    Ok(())
}

/// Evaluates per-position loss and exact-match reversal accuracy.
///
/// The forward intermediates created during evaluation are removed before the
/// function returns. Loss and correctness are accumulated on the device; only
/// the final scalars and one short row of match flags per example are copied
/// back to the host.
///
/// # Errors
///
/// Returns an error if `examples` is empty or a model operation fails.
pub fn evaluate_reverse<R>(
    graph: &mut Graph<R>,
    device: &R::Device,
    model: &Bert,
    head: &ReverseHead,
    examples: &[ReverseExample],
    step: usize,
) -> Result<ReverseEvaluation>
where
    R: Runtime<DType = DType>,
    R::Client: TensorOps<R> + CompareOps<R> + ScalarOps<R> + IndexingOps<R> + GemmEpilogueOps<R>,
{
    if examples.is_empty() {
        return invalid("examples", "must not be empty");
    }

    let mut parameters = model.parameters();
    parameters.extend(head.parameters());
    let base_len = parameter_prefix_len(&parameters);
    let vocab_size = model.vocab_size();
    let mut total_loss: Option<Tensor<R>> = None;
    let mut total_correct: Option<Tensor<R>> = None;
    let mut per_example_correct: Vec<Tensor<R>> = Vec::with_capacity(examples.len());
    let mut per_example_counts: Vec<usize> = Vec::with_capacity(examples.len());
    let mut tokens = 0_usize;

    for example in examples {
        let token_ids = example.input_ids();
        let token_type_ids = example.token_type_ids();
        let count = example.tokens.len();
        let logits = graph.no_grad(|g| {
            let hidden = model.encode(g, device, &token_ids, &token_type_ids)?;
            let content_hidden = g.narrow(hidden, 0, 1, count)?;
            head.forward(g, content_hidden)
        })?;
        let selected = graph.nodes[logits].data.clone();
        let one_hot = reverse_targets_one_hot(example, vocab_size, device)?;
        let (loss, _) = cross_entropy(&selected, &one_hot, count)?;

        let weighted_loss = loss.mul_scalar(count as f64)?;
        total_loss = Some(match total_loss {
            Some(total) => total.add(&weighted_loss)?,
            None => weighted_loss,
        });

        let predictions = selected.argmax(1, false)?;
        let matches = predictions
            .one_hot(vocab_size)?
            .mul(&one_hot)?
            .sum(&[1], false)?;
        let correct = matches.sum(&[0], true)?;
        total_correct = Some(match total_correct {
            Some(total) => total.add(&correct)?,
            None => correct.clone(),
        });
        per_example_correct.push(correct);
        per_example_counts.push(count);

        tokens += count;
        graph.truncate(base_len);
    }

    let correct_refs: Vec<&Tensor<R>> = per_example_correct.iter().collect();
    let per_example_scores = Tensor::cat(&correct_refs, 0)?.to_vec::<f32>();
    let exact_matches = per_example_scores
        .iter()
        .zip(&per_example_counts)
        .filter(|&(score, &count)| (*score - count as f32).abs() < 0.5)
        .count();

    let total_loss = total_loss.expect("examples are non-empty").to_vec::<f32>()[0];
    let total_correct = total_correct
        .expect("examples are non-empty")
        .to_vec::<f32>()[0];

    Ok(ReverseEvaluation {
        step,
        loss: total_loss / tokens as f32,
        token_accuracy: total_correct / tokens as f32,
        exact_match: exact_matches as f32 / examples.len() as f32,
        examples: examples.len(),
        tokens,
    })
}

/// Predicts every content position for one example.
///
/// This is intended for displaying model output after training. It reads back
/// the small `[content_len, vocab_size]` probability block; training and
/// evaluation keep their aggregate metrics on the device. The forward
/// intermediates are removed before it returns.
///
/// # Errors
///
/// Returns an error if the example is empty or a tensor operation fails.
pub fn predict_reverse<R>(
    graph: &mut Graph<R>,
    device: &R::Device,
    model: &Bert,
    head: &ReverseHead,
    example: &ReverseExample,
) -> Result<Vec<ReversePrediction>>
where
    R: Runtime<DType = DType>,
    R::Client: TensorOps<R> + CompareOps<R> + ScalarOps<R> + IndexingOps<R> + GemmEpilogueOps<R>,
{
    if example.tokens.is_empty() {
        return invalid("tokens", "must not be empty");
    }

    let mut parameters = model.parameters();
    parameters.extend(head.parameters());
    let base_len = parameter_prefix_len(&parameters);
    let vocab_size = model.vocab_size();

    let token_ids = example.input_ids();
    let token_type_ids = example.token_type_ids();
    let logits = graph.no_grad(|g| {
        let hidden = model.encode(g, device, &token_ids, &token_type_ids)?;
        let content_hidden = g.narrow(hidden, 0, 1, example.tokens.len())?;
        head.forward(g, content_hidden)
    })?;
    let probabilities = graph.nodes[logits].data.softmax(-1)?.to_vec::<f32>();
    let targets = example.targets();

    let predictions = targets
        .into_iter()
        .enumerate()
        .map(|(row, target)| {
            let start = row * vocab_size;
            let (predicted, confidence) = probabilities[start..start + vocab_size]
                .iter()
                .copied()
                .enumerate()
                .max_by(|left, right| left.1.total_cmp(&right.1))
                .expect("the vocabulary is non-empty");
            ReversePrediction {
                target,
                predicted,
                confidence,
            }
        })
        .collect();

    graph.truncate(base_len);
    Ok(predictions)
}

fn reverse_targets_one_hot<R>(
    example: &ReverseExample,
    vocab_size: usize,
    device: &R::Device,
) -> Result<Tensor<R>>
where
    R: Runtime<DType = DType>,
    R::Client: TensorOps<R> + CompareOps<R> + ScalarOps<R> + IndexingOps<R> + GemmEpilogueOps<R>,
{
    if example.tokens.is_empty() {
        return invalid("tokens", "must not be empty");
    }

    let count = example.tokens.len();
    let mut targets = Vec::with_capacity(count);
    for row in 0..count {
        let target = example.tokens[count - 1 - row];
        if target >= vocab_size {
            return invalid("target", "is outside the vocabulary");
        }
        targets.push(target as i32);
    }

    let targets = Tensor::from_slice(&targets, &[count], device)?;
    targets.one_hot(vocab_size)
}

/// Computes mean cross-entropy and its gradient with respect to selected logits.
fn cross_entropy<R>(
    selected_logits: &Tensor<R>,
    one_hot: &Tensor<R>,
    count: usize,
) -> Result<(Tensor<R>, Tensor<R>)>
where
    R: Runtime<DType = DType>,
    R::Client: TensorOps<R> + CompareOps<R> + ScalarOps<R> + IndexingOps<R> + GemmEpilogueOps<R>,
{
    if count == 0 {
        return invalid("count", "must be greater than zero");
    }

    let log_probabilities = selected_logits.log_softmax(-1)?;
    let target_log_probabilities = log_probabilities.mul(one_hot)?.sum(&[1], false)?;
    let loss = target_log_probabilities
        .sum(&[0], true)?
        .mul_scalar(-1.0 / count as f64)?;

    let probabilities = log_probabilities.exp()?;
    let gradient = probabilities.sub(one_hot)?.mul_scalar(1.0 / count as f64)?;

    Ok((loss, gradient))
}

fn reverse_loss_and_gradient<R>(
    graph: &Graph<R>,
    logits: NodeId,
    example: &ReverseExample,
    vocab_size: usize,
    device: &R::Device,
) -> Result<(Tensor<R>, Tensor<R>)>
where
    R: Runtime<DType = DType>,
    R::Client: TensorOps<R> + CompareOps<R> + ScalarOps<R> + IndexingOps<R> + GemmEpilogueOps<R>,
{
    let logits_data = &graph.nodes[logits].data;
    let count = example.tokens.len();
    if logits_data.shape() != [count, vocab_size] {
        return invalid(
            "logits",
            format!(
                "expected shape [{count}, {vocab_size}], got {:?}",
                logits_data.shape()
            ),
        );
    }
    let one_hot = reverse_targets_one_hot(example, vocab_size, device)?;
    cross_entropy(logits_data, &one_hot, count)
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

/// Runs the sequence-reversal demo on the selected backend.
///
/// Positional arguments are `[STEPS]`; area flags are `--d-model`, `--d-ff`,
/// `--n-heads`, `--layers`, `--max-len`, `--dropout`, `--lr`, and `--seq-len`.
/// `--cpu` and `--reverse` are handled by the binary.
///
/// # Errors
///
/// Returns an error if an argument, sequence length, or tensor operation is
/// invalid.
pub fn run_reverse<R>(device: &R::Device) -> std::result::Result<(), Box<dyn StdError>>
where
    R: Runtime<DType = DType>,
    R::Client: TensorOps<R> + CompareOps<R> + ScalarOps<R> + IndexingOps<R> + GemmEpilogueOps<R>,
{
    let arguments = ExampleArgs::parse(ExampleKind::Reverse)?;
    let steps = arguments.steps.unwrap_or(DEFAULT_REVERSE_STEPS);
    let sequence_length = arguments.sequence_length.unwrap_or(DEFAULT_REVERSE_SEQ_LEN);
    let capacity = arguments.capacity;

    if sequence_length > REVERSE_DIGITS {
        return Err(format!(
            "--seq-len must be at most {REVERSE_DIGITS} because each sequence uses distinct digits"
        )
        .into());
    }
    if capacity.max_len < sequence_length + 2 {
        return Err(format!(
            "--max-len must be at least --seq-len + 2 ({}); got {}",
            sequence_length + 2,
            capacity.max_len
        )
        .into());
    }

    let vocab = reverse_vocab();
    let digit_ids = digit_token_ids(&vocab).map_err(Box::<dyn StdError>::from)?;
    let mut data_rng = StdRng::seed_from_u64(17);
    let pool = generate_unique_examples(
        REVERSE_POOL_EXAMPLES,
        &digit_ids,
        sequence_length,
        &mut data_rng,
    )
    .map_err(Box::<dyn StdError>::from)?;
    let (training_examples, validation_examples, test_examples) =
        split_train_validation_test(&pool, &mut data_rng);

    let mut graph = Graph::<R>::new();
    let model = Bert::new(&mut graph, device, capacity.bert_config(vocab.len()))?;
    let head = ReverseHead::new(&mut graph, device, model.config.d_model, model.vocab_size())?;

    let validation_interval = steps.div_ceil(20).max(1);

    println!("BERT sequence reversal (fixed-length, per-position classification)");
    println!("  backend:           {}", R::name());
    println!("  task:              [CLS] d1 ... dL [SEP] -> dL ... d1");
    println!("  steps:             {steps}");
    println!(
        "  sequences:         {} unique ({} train / {} validation / {} test)",
        pool.len(),
        training_examples.len(),
        validation_examples.len(),
        test_examples.len()
    );
    println!(
        "  sequence length:   {} content tokens ({} input positions with specials)",
        sequence_length,
        sequence_length + 2
    );
    println!(
        "  vocabulary:        {} tokens ({} digits + special tokens)",
        vocab.len(),
        REVERSE_DIGITS
    );
    println!(
        "  model:             {} layers, d_model={}, d_ff={}, {} heads, max_len={}, dropout={:.2}",
        model.config.n_layers,
        model.config.d_model,
        model.config.d_ff,
        model.config.n_heads,
        model.config.max_len,
        model.config.dropout
    );
    println!();

    let mut rng = StdRng::seed_from_u64(7);
    let history = train_reverse(
        &mut graph,
        device,
        &model,
        &head,
        ReverseTrainingSet {
            train_examples: &training_examples,
            validation_examples: &validation_examples,
            test_examples: &test_examples,
        },
        &ReverseTrainConfig {
            steps,
            progress_interval: validation_interval,
            optimizer: AdamWConfig {
                learning_rate: arguments.learning_rate.unwrap_or(3e-3),
                weight_decay: 0.01,
                ..AdamWConfig::default()
            },
            schedule: LRSchedule {
                warmup_steps: validation_interval.min(100),
                min_lr_ratio: 0.1,
            },
            validation_interval,
            ..ReverseTrainConfig::default()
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
                "  best validation: loss {:.4}, exact match {:.1}% at step {}",
                best.loss,
                best.exact_match * 100.0,
                best.step
            );
        }
        if history.stopped_early {
            println!("  early stopping ended training before the requested steps");
        }

        println!();
        print_reverse_evaluation("Validation (checkpoint selection)", &validation);
        println!();
        print_reverse_evaluation("Test (held out; evaluated once)", &test);
    }

    println!();
    println!("Sample reversal predictions:");
    for example in test_examples.iter().take(DISPLAY_EXAMPLES) {
        let predictions = predict_reverse(&mut graph, device, &model, &head, example)?;
        let target = example.targets();
        let predicted: Vec<usize> = predictions
            .iter()
            .map(|prediction| prediction.predicted)
            .collect();
        let correct = predictions
            .iter()
            .filter(|prediction| prediction.target == prediction.predicted)
            .count();
        let confidence = predictions
            .iter()
            .map(|prediction| prediction.confidence)
            .sum::<f32>()
            / predictions.len() as f32;

        println!("  input:     {}", format_tokens(&vocab, &example.tokens));
        println!("  target:    {}", format_tokens(&vocab, &target));
        println!(
            "  predicted: {} ({}/{} positions, mean confidence {:.1}%)",
            format_tokens(&vocab, &predicted),
            correct,
            target.len(),
            confidence * 100.0
        );
    }

    Ok(())
}

fn print_reverse_evaluation(label: &str, evaluation: &ReverseEvaluation) {
    println!("{label}:");
    println!("  loss:            {:.4}", evaluation.loss);
    println!(
        "  token accuracy:  {:.1}% ({} positions)",
        evaluation.token_accuracy * 100.0,
        evaluation.tokens
    );
    println!(
        "  exact match:     {:.1}% ({} sequences)",
        evaluation.exact_match * 100.0,
        evaluation.examples
    );
}

fn format_tokens(vocab: &BertVocab, ids: &[usize]) -> String {
    ids.iter()
        .map(|&id| vocab.token(id).unwrap_or("[UNK]"))
        .collect::<Vec<_>>()
        .join(" ")
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bert::BertConfig;
    use numr::runtime::cpu::{CpuDevice, CpuRuntime};

    fn test_vocab_and_digits() -> (BertVocab, Vec<usize>) {
        let vocab = reverse_vocab();
        let digits = digit_token_ids(&vocab).expect("digits are present");
        (vocab, digits)
    }

    fn test_model<R: Runtime<DType = DType>>(
        graph: &mut Graph<R>,
        device: &R::Device,
        vocab_size: usize,
        max_len: usize,
    ) -> Result<(Bert, ReverseHead)>
    where
        R::Client: TensorOps<R> + CompareOps<R> + ScalarOps<R> + IndexingOps<R> + GemmEpilogueOps<R>,
    {
        let model = Bert::new(
            graph,
            device,
            BertConfig {
                vocab_size,
                d_model: 16,
                d_ff: 32,
                n_heads: 2,
                n_layers: 1,
                max_len,
                dropout: 0.0,
                tie_word_embeddings: true,
            },
        )?;
        let head = ReverseHead::new(graph, device, model.config.d_model, vocab_size)?;
        Ok((model, head))
    }

    #[test]
    fn test_reverse_vocab_maps_each_digit() {
        let (vocab, digits) = test_vocab_and_digits();

        assert_eq!(digits.len(), REVERSE_DIGITS);
        for (digit, &id) in digits.iter().enumerate() {
            assert_ne!(id, BERT_UNK_TOKEN);
            assert_eq!(vocab.token(id), Some(digit.to_string().as_str()));
        }
    }

    #[test]
    fn test_sample_reversal_layout() {
        let (_vocab, digits) = test_vocab_and_digits();
        let mut rng = StdRng::seed_from_u64(7);
        let example = sample_reversal(&digits, 4, &mut rng).expect("valid example");

        assert_eq!(example.tokens.len(), 4);
        let unique: HashSet<usize> = example.tokens.iter().copied().collect();
        assert_eq!(unique.len(), 4);

        let input = example.input_ids();
        assert_eq!(input[0], BERT_CLS_TOKEN);
        assert_eq!(input[input.len() - 1], BERT_SEP_TOKEN);
        assert_eq!(&input[1..input.len() - 1], example.tokens.as_slice());
        assert_eq!(example.token_type_ids(), vec![0; 6]);
        assert_eq!(
            example.targets(),
            example.tokens.iter().rev().copied().collect::<Vec<_>>()
        );
    }

    #[test]
    fn test_generate_unique_examples_is_deduplicated() {
        let (_vocab, digits) = test_vocab_and_digits();
        let mut rng = StdRng::seed_from_u64(11);
        let examples = generate_unique_examples(64, &digits, 3, &mut rng).expect("pool");

        let unique: HashSet<Vec<usize>> = examples
            .iter()
            .map(|example| example.tokens.clone())
            .collect();
        assert_eq!(examples.len(), 64);
        assert_eq!(unique.len(), examples.len());
    }

    #[test]
    fn test_reverse_head_shape() -> Result<()> {
        let device = CpuDevice::new();
        let mut graph = Graph::<CpuRuntime>::new();
        let (vocab, _digits) = test_vocab_and_digits();
        let (_model, head) = test_model(&mut graph, &device, vocab.len(), 8)?;
        let hidden = graph.variable(Tensor::zeros(&[6, 16], DType::F32, &device)?)?;

        let logits = head.forward(&mut graph, hidden)?;

        assert_eq!(graph.nodes[logits].data.shape(), &[6, vocab.len()]);
        Ok(())
    }

    #[test]
    fn test_train_reverse_runs_and_updates_parameters() -> Result<()> {
        let device = CpuDevice::new();
        let (vocab, digits) = test_vocab_and_digits();
        let mut data_rng = StdRng::seed_from_u64(17);
        let pool = generate_unique_examples(90, &digits, 2, &mut data_rng)?;
        let (training, validation, test) = split_train_validation_test(&pool, &mut data_rng);
        let mut graph = Graph::<CpuRuntime>::new();
        let (model, head) = test_model(&mut graph, &device, vocab.len(), 4)?;

        let mut parameters = model.parameters();
        parameters.extend(head.parameters());
        let base_len = parameter_prefix_len(&parameters);
        let before: Vec<Vec<f32>> = parameters
            .iter()
            .map(|&parameter| graph.nodes[parameter].data.to_vec::<f32>())
            .collect();

        let mut rng = StdRng::seed_from_u64(7);
        let history = train_reverse(
            &mut graph,
            &device,
            &model,
            &head,
            ReverseTrainingSet {
                train_examples: &training,
                validation_examples: &validation,
                test_examples: &test,
            },
            &ReverseTrainConfig {
                steps: 3,
                validation_interval: 2,
                restore_best: false,
                ..ReverseTrainConfig::default()
            },
            &mut rng,
        )?;

        assert_eq!(history.losses.len(), 3);
        assert_eq!(history.learning_rates.len(), 3);
        assert_eq!(history.steps_run, 3);
        assert!(history.evaluations.len() >= 3);
        assert!(history.best_evaluation.is_some());
        assert!(history.losses.iter().all(|loss| loss.is_finite()));
        let final_evaluation = history.final_evaluation.expect("final validation");
        assert_eq!(final_evaluation.examples, validation.len());
        assert!(final_evaluation.loss.is_finite());
        assert!((0.0..=1.0).contains(&final_evaluation.token_accuracy));
        assert!((0.0..=1.0).contains(&final_evaluation.exact_match));
        let test_evaluation = history
            .final_test_evaluation
            .expect("final test evaluation");
        assert_eq!(test_evaluation.examples, test.len());

        let after: Vec<Vec<f32>> = parameters
            .iter()
            .map(|&parameter| graph.nodes[parameter].data.to_vec::<f32>())
            .collect();
        assert!(
            before
                .iter()
                .flatten()
                .zip(after.iter().flatten())
                .any(|(old, new)| (old - new).abs() > 1e-9),
            "training did not change any parameter"
        );
        assert_eq!(
            graph.nodes.len(),
            base_len,
            "training should leave only the parameter nodes in the graph"
        );

        let predictions = predict_reverse(&mut graph, &device, &model, &head, &test[0])?;
        assert_eq!(predictions.len(), test[0].tokens.len());
        assert!(predictions.iter().all(|prediction| {
            prediction.predicted < vocab.len() && (0.0..=1.0).contains(&prediction.confidence)
        }));
        Ok(())
    }

    #[test]
    fn test_gradcheck_reverse_loss() -> Result<()> {
        use crate::autograd::gradcheck::assert_close_slice;

        let device = CpuDevice::new();
        let vocab_size = 6;
        let example = ReverseExample { tokens: vec![1, 3, 5] };
        let mut logits_vals: Vec<f32> = (0..3 * vocab_size)
            .map(|i| ((i * 5 + 1) % 9) as f32 * 0.2 - 0.8)
            .collect();
        let mut g = Graph::<CpuRuntime>::new();
        let node = g.variable(Tensor::from_slice(&logits_vals, &[3, vocab_size], &device)?)?;
        let (_, grad) = reverse_loss_and_gradient(&g, node, &example, vocab_size, &device)?;
        let analytic = grad.to_vec::<f32>();

        let eps = 2e-3_f32;
        let mut numeric = Vec::with_capacity(logits_vals.len());
        for idx in 0..logits_vals.len() {
            let orig = logits_vals[idx];
            logits_vals[idx] = orig + eps;
            g.nodes[node].data = Tensor::from_slice(&logits_vals, &[3, vocab_size], &device)?;
            let loss_plus = reverse_loss_and_gradient(&g, node, &example, vocab_size, &device)?
                .0
                .to_vec::<f32>()[0];

            logits_vals[idx] = orig - eps;
            g.nodes[node].data = Tensor::from_slice(&logits_vals, &[3, vocab_size], &device)?;
            let loss_minus = reverse_loss_and_gradient(&g, node, &example, vocab_size, &device)?
                .0
                .to_vec::<f32>()[0];

            logits_vals[idx] = orig;
            numeric.push((loss_plus - loss_minus) / (2.0 * eps));
        }

        assert_close_slice(&analytic, &numeric, 2e-3, 2e-2, "reverse_ce");
        Ok(())
    }
}
