//! Variable-length sequence reversal with a full encoder-decoder Transformer.
//!
//! The encoder reads `d1 ... dL [SEP]`. The decoder is trained with teacher
//! forcing to produce `[CLS] dL ... d1 [SEP]`, where `[CLS]` acts as the
//! start-of-sequence token and `[SEP]` as end-of-sequence. At evaluation time
//! the decoder runs greedily, feeding its own previous prediction back in.
//!
//! Unlike the encoder-only fixed-length demo in `bert::examples::reverse`, this
//! example supports variable-length sequences and performs real autoregressive
//! generation.

use super::{Seq2SeqConfig, Seq2SeqTransformer};
use crate::autograd::{Graph, NodeId};
use crate::bert::encoding::{
    BERT_CLS_TOKEN, BERT_SEP_TOKEN, BERT_UNK_TOKEN, BertVocab, EncodingStrategy,
};
use crate::bert::examples::{
    Checkpoint, EarlyStopping, ExampleArgs, ExampleKind, split_train_validation_test,
};
use crate::training::{AdamW, AdamWConfig, LRSchedule};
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
pub const SEQ2SEQ_DIGITS: usize = 10;
/// Number of unique variable-length sequences generated before splitting.
const SEQ2SEQ_POOL_EXAMPLES: usize = 1_024;
/// Number of held-out sequences displayed after training.
const DISPLAY_EXAMPLES: usize = 5;
/// Default optimizer steps for the encoder-decoder reversal demo.
pub const DEFAULT_SEQ2SEQ_STEPS: usize = 500;
/// Default mini-batch size for the encoder-decoder reversal demo.
pub const DEFAULT_SEQ2SEQ_BATCH_SIZE: usize = 64;
/// Default maximum number of content tokens in a source sequence.
pub const DEFAULT_SEQ2SEQ_SEQ_LEN: usize = 8;

/// One reversal example: the content tokens in their original order.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ReverseExample {
    /// Digit token IDs, sampled without replacement.
    pub tokens: Vec<usize>,
}

impl ReverseExample {
    /// Returns the encoder input `tokens [SEP]`.
    pub fn source_ids(&self) -> Vec<usize> {
        let mut input = Vec::with_capacity(self.tokens.len() + 1);
        input.extend_from_slice(&self.tokens);
        input.push(BERT_SEP_TOKEN);
        input
    }

    /// Returns the shifted-right decoder input `[CLS] reversed_tokens`.
    pub fn decoder_input_ids(&self) -> Vec<usize> {
        let mut input = Vec::with_capacity(self.tokens.len() + 1);
        input.push(BERT_CLS_TOKEN);
        input.extend(self.target_tokens());
        input
    }

    /// Returns the expected output `reversed_tokens [SEP]`.
    pub fn target_ids(&self) -> Vec<usize> {
        let mut target = Vec::with_capacity(self.tokens.len() + 1);
        target.extend(self.target_tokens());
        target.push(BERT_SEP_TOKEN);
        target
    }

    /// Returns the content tokens in reverse order, without `[SEP]`.
    pub fn target_tokens(&self) -> Vec<usize> {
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
    let ids: Vec<usize> = (0..SEQ2SEQ_DIGITS)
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

/// Samples one reversal input with a random length in `1..=max_len`.
///
/// # Errors
///
/// Returns an error if `max_len` is zero or longer than `digit_ids`.
pub fn sample_reversal(
    digit_ids: &[usize],
    max_len: usize,
    rng: &mut impl RngExt,
) -> Result<ReverseExample> {
    if max_len == 0 || max_len > digit_ids.len() {
        return invalid(
            "max_len",
            format!(
                "must be between 1 and {} for the reversal task",
                digit_ids.len()
            ),
        );
    }

    let seq_len = rng.random_range(1..=max_len);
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

/// Returns the number of distinct non-empty sequences up to `max_len`.
fn variable_permutation_count(alphabet: usize, max_len: usize) -> usize {
    (1..=max_len).fold(0_usize, |total, length| {
        total.saturating_add(permutation_count(alphabet, length))
    })
}

/// Generates up to `count` distinct variable-length synthetic sequences.
fn generate_unique_examples(
    count: usize,
    digit_ids: &[usize],
    max_len: usize,
    rng: &mut impl RngExt,
) -> Result<Vec<ReverseExample>> {
    let total = variable_permutation_count(digit_ids.len(), max_len);
    if total == 0 {
        return invalid(
            "max_len",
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
        let example = sample_reversal(digit_ids, max_len, rng)?;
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

/// Training settings for the encoder-decoder reversal demo.
#[derive(Debug, Clone, Copy)]
pub struct Seq2SeqTrainConfig {
    /// Number of optimizer steps.
    pub steps: usize,
    /// Number of sequences processed per optimizer step.
    pub batch_size: usize,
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

impl Default for Seq2SeqTrainConfig {
    fn default() -> Self {
        let validation_interval = DEFAULT_SEQ2SEQ_STEPS.div_ceil(20);
        Self {
            steps: DEFAULT_SEQ2SEQ_STEPS,
            batch_size: DEFAULT_SEQ2SEQ_BATCH_SIZE,
            progress_interval: 0,
            optimizer: AdamWConfig {
                learning_rate: 3e-3,
                weight_decay: 0.01,
                ..AdamWConfig::default()
            },
            schedule: LRSchedule {
                warmup_steps: 50.min(validation_interval),
                min_lr_ratio: 0.1,
            },
            validation_interval,
            patience: 10,
            min_delta: 1e-4,
            restore_best: true,
        }
    }
}

impl Seq2SeqTrainConfig {
    fn validate(&self) -> Result<()> {
        if self.batch_size == 0 {
            return invalid("batch_size", "must be greater than zero");
        }
        if !self.min_delta.is_finite() || self.min_delta < 0.0 {
            return invalid("min_delta", "must be finite and non-negative");
        }
        self.schedule.validate()
    }
}

/// Evaluation result for a fixed set of reversal examples.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Seq2SeqEvaluation {
    /// Optimizer step at which evaluation ran.
    pub step: usize,
    /// Mean teacher-forced cross-entropy, including the end token.
    pub loss: f32,
    /// Fraction of teacher-forced target tokens predicted correctly.
    pub token_accuracy: f32,
    /// Fraction of sequences produced exactly by greedy decoding.
    pub exact_match: f32,
    /// Number of sequences evaluated.
    pub examples: usize,
    /// Number of target tokens scored, including the end token.
    pub tokens: usize,
}

/// Losses, validation scores, and checkpoints collected during training.
#[derive(Debug, Clone, Default)]
pub struct Seq2SeqHistory {
    /// Training loss for every step.
    pub losses: Vec<f32>,
    /// Learning rate used at every step.
    pub learning_rates: Vec<f32>,
    /// Evaluation at step zero and every validation point.
    pub evaluations: Vec<Seq2SeqEvaluation>,
    /// Best evaluation by validation loss.
    pub best_evaluation: Option<Seq2SeqEvaluation>,
    /// Final validation evaluation of the parameters left in the graph.
    pub final_evaluation: Option<Seq2SeqEvaluation>,
    /// Final evaluation on the untouched test split.
    pub final_test_evaluation: Option<Seq2SeqEvaluation>,
    /// Number of optimizer steps actually run.
    pub steps_run: usize,
    /// Whether early stopping ended training before `steps`.
    pub stopped_early: bool,
}

impl Seq2SeqHistory {
    /// Returns the most recent training loss.
    pub fn final_loss(&self) -> Option<f32> {
        self.losses.last().copied()
    }
}

/// Corpus split used for encoder-decoder reversal training and evaluation.
pub struct Seq2SeqTrainingSet<'a> {
    /// Synthetic sequences sampled during training.
    pub train_examples: &'a [ReverseExample],
    /// Fixed sequences used for checkpoint selection.
    pub validation_examples: &'a [ReverseExample],
    /// Fixed sequences used once for the final test report.
    pub test_examples: &'a [ReverseExample],
}

/// Trains the encoder-decoder Transformer on reversal with teacher forcing.
///
/// # Errors
///
/// Returns an error if a dataset is empty, an example does not fit the model,
/// the configuration is invalid, or a tensor operation fails.
pub fn train_seq2seq<R>(
    graph: &mut Graph<R>,
    device: &R::Device,
    model: &Seq2SeqTransformer,
    data: Seq2SeqTrainingSet<'_>,
    config: &Seq2SeqTrainConfig,
    rng: &mut impl RngExt,
) -> Result<Seq2SeqHistory>
where
    R: Runtime<DType = DType>,
    R::Client: TensorOps<R> + CompareOps<R> + ScalarOps<R> + IndexingOps<R> + GemmEpilogueOps<R>,
{
    validate_examples(data.train_examples, "train_examples", model)?;
    validate_examples(data.validation_examples, "validation_examples", model)?;
    validate_examples(data.test_examples, "test_examples", model)?;
    config.validate()?;

    let parameters = model.parameters();
    let base_len = parameter_prefix_len(&parameters);
    graph.truncate(base_len);

    let mut optimizer = AdamW::<R>::new(config.optimizer, &parameters)?;
    let mut history = Seq2SeqHistory::default();
    let mut stopping = EarlyStopping::new();
    let mut best_checkpoint: Option<Checkpoint<R>> = None;

    let initial = evaluate_seq2seq(graph, device, model, data.validation_examples, 0)?;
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

    let mut batch_buf: Vec<&ReverseExample> = Vec::with_capacity(config.batch_size);

    for step in 1..=config.steps {
        let learning_rate = config
            .schedule
            .learning_rate(peak_learning_rate, step, config.steps);
        optimizer.set_learning_rate(learning_rate)?;
        history.learning_rates.push(learning_rate);

        optimizer.zero_grad(graph)?;
        let (logits, loss, gradient) = if config.batch_size == 1 {
            let example = &data.train_examples[rng.random_range(0..data.train_examples.len())];
            let source_ids = example.source_ids();
            let decoder_input_ids = example.decoder_input_ids();
            let target_ids = example.target_ids();
            let logits = model.forward_with_dropout(
                graph,
                device,
                &source_ids,
                &decoder_input_ids,
                true,
                rng,
            )?;
            let (loss, gradient) =
                cross_entropy_and_gradient(graph, logits, &target_ids, model.vocab_size(), device)?;
            (logits, loss, gradient)
        } else {
            batch_buf.clear();
            for _ in 0..config.batch_size {
                batch_buf
                    .push(&data.train_examples[rng.random_range(0..data.train_examples.len())]);
            }
            let packed = pack_batch(&batch_buf, device)?;
            let memory = model.encode_batch_with_dropout(
                graph,
                device,
                &packed.source_ids,
                packed.batch_size,
                packed.seq_len,
                Some(&packed.source_mask),
                true,
                rng,
            )?;
            let logits = model.decode_batch_with_dropout(
                graph,
                device,
                &packed.decoder_input_ids,
                packed.batch_size,
                packed.seq_len,
                memory,
                Some(&packed.source_mask),
                true,
                rng,
            )?;
            let (loss, gradient) = batched_cross_entropy_and_gradient(
                graph,
                logits,
                &packed,
                model.vocab_size(),
                device,
            )?;
            (logits, loss, gradient)
        };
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
                evaluate_seq2seq(graph, device, model, data.validation_examples, step)?;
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
        evaluate_seq2seq(graph, device, model, data.validation_examples, last_step)?
    };
    let final_step = final_evaluation.step;
    history.final_evaluation = Some(final_evaluation);
    history.final_test_evaluation = Some(evaluate_seq2seq(
        graph,
        device,
        model,
        data.test_examples,
        final_step,
    )?);

    if !step_losses.is_empty() {
        let references: Vec<&Tensor<R>> = step_losses.iter().collect();
        history.losses = Tensor::cat(&references, 0)?.to_vec::<f32>();
    }

    Ok(history)
}

fn validate_examples(
    examples: &[ReverseExample],
    name: &'static str,
    model: &Seq2SeqTransformer,
) -> Result<()> {
    if examples.is_empty() {
        return invalid(name, "must not be empty");
    }
    for example in examples {
        if example.tokens.is_empty() {
            return invalid(name, "contains an empty sequence");
        }
        if example.tokens.len() + 1 > model.config.max_len {
            return invalid(
                name,
                format!(
                    "a sequence of length {} exceeds max_len {} with special tokens",
                    example.tokens.len(),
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

/// Padded mini-batch for batched encoder-decoder forward/backward and evaluation.
struct PackedBatch<R: Runtime> {
    batch_size: usize,
    seq_len: usize,
    source_ids: Vec<i64>,
    decoder_input_ids: Vec<i64>,
    target_ids: Vec<i32>,
    valid_mask: Tensor<R>,
    valid_tokens: usize,
    source_mask: Tensor<R>,
}

fn pack_batch<R>(examples: &[&ReverseExample], device: &R::Device) -> Result<PackedBatch<R>>
where
    R: Runtime<DType = DType>,
    R::Client: TensorOps<R> + CompareOps<R> + ScalarOps<R> + IndexingOps<R> + GemmEpilogueOps<R>,
{
    let batch_size = examples.len();
    let max_content_len = examples
        .iter()
        .map(|example| example.tokens.len())
        .max()
        .unwrap_or(0);
    let seq_len = max_content_len + 1;

    let mut source_ids = vec![0_i64; batch_size * seq_len];
    let mut decoder_input_ids = vec![0_i64; batch_size * seq_len];
    let mut target_ids = vec![0_i32; batch_size * seq_len];
    let mut source_mask = vec![-1e9_f32; batch_size * seq_len];
    let mut valid_mask = vec![0.0_f32; batch_size * seq_len];
    let mut valid_tokens = 0_usize;

    for (row, example) in examples.iter().enumerate() {
        let len = example.tokens.len() + 1;
        let base = row * seq_len;
        for (col, &tok) in example.tokens.iter().enumerate() {
            source_ids[base + col] = tok as i64;
        }
        source_ids[base + example.tokens.len()] = BERT_SEP_TOKEN as i64;

        decoder_input_ids[base] = BERT_CLS_TOKEN as i64;
        for (col, &tok) in example.tokens.iter().rev().enumerate() {
            decoder_input_ids[base + 1 + col] = tok as i64;
            target_ids[base + col] = tok as i32;
        }
        target_ids[base + example.tokens.len()] = BERT_SEP_TOKEN as i32;

        for col in 0..len {
            source_mask[base + col] = 0.0;
            valid_mask[base + col] = 1.0;
        }
        valid_tokens += len;
    }

    let source_mask = Tensor::from_slice(&source_mask, &[batch_size, 1, 1, seq_len], device)?;
    let valid_mask = Tensor::from_slice(&valid_mask, &[batch_size * seq_len], device)?;

    Ok(PackedBatch {
        batch_size,
        seq_len,
        source_ids,
        decoder_input_ids,
        target_ids,
        valid_mask,
        valid_tokens,
        source_mask,
    })
}

fn batched_cross_entropy_and_gradient<R>(
    graph: &Graph<R>,
    logits: NodeId,
    packed: &PackedBatch<R>,
    vocab_size: usize,
    device: &R::Device,
) -> Result<(Tensor<R>, Tensor<R>)>
where
    R: Runtime<DType = DType>,
    R::Client: TensorOps<R> + CompareOps<R> + ScalarOps<R> + IndexingOps<R> + GemmEpilogueOps<R>,
{
    let total_slots = packed.batch_size * packed.seq_len;
    let flat_logits = graph.nodes[logits]
        .data
        .contiguous()?
        .reshape(&[total_slots, vocab_size])?;
    let targets = Tensor::from_slice(&packed.target_ids, &[total_slots], device)?;
    let one_hot = targets.one_hot(vocab_size)?;
    let log_probabilities = flat_logits.log_softmax(-1)?;
    let target_log_probs = log_probabilities
        .mul(&one_hot)?
        .sum(&[1], false)?
        .mul(&packed.valid_mask)?;
    let count = packed.valid_tokens as f64;
    let loss = target_log_probs
        .sum(&[0], true)?
        .mul_scalar(-1.0 / count)?;

    let valid_col = packed.valid_mask.reshape(&[total_slots, 1])?;
    let gradient = log_probabilities
        .exp()?
        .sub(&one_hot)?
        .mul(&valid_col)?
        .mul_scalar(1.0 / count)?
        .reshape(&[packed.batch_size, packed.seq_len, vocab_size])?;

    Ok((loss, gradient))
}

/// Evaluates teacher-forced loss, token accuracy, and greedy exact match in
/// padded mini-batches so validation uses a small, constant number of GPU
/// dispatches and syncs instead of one round-trip per token.
pub fn evaluate_seq2seq<R>(
    graph: &mut Graph<R>,
    device: &R::Device,
    model: &Seq2SeqTransformer,
    examples: &[ReverseExample],
    step: usize,
) -> Result<Seq2SeqEvaluation>
where
    R: Runtime<DType = DType>,
    R::Client: TensorOps<R> + CompareOps<R> + ScalarOps<R> + IndexingOps<R> + GemmEpilogueOps<R>,
{
    if examples.is_empty() {
        return invalid("examples", "must not be empty");
    }

    const EVAL_CHUNK: usize = 128;
    let base_len = parameter_prefix_len(&model.parameters());
    let vocab_size = model.vocab_size();
    let mut total_loss: Option<Tensor<R>> = None;
    let mut total_correct: Option<Tensor<R>> = None;
    let mut tokens = 0_usize;
    let mut exact_matches = 0_usize;
    let mut unused_rng = StdRng::seed_from_u64(0);

    for chunk in examples.chunks(EVAL_CHUNK) {
        let refs: Vec<&ReverseExample> = chunk.iter().collect();
        let packed = pack_batch(&refs, device)?;
        let (memory, logits) = graph.no_grad(|g| {
            let memory = model.encode_batch_with_dropout(
                g,
                device,
                &packed.source_ids,
                packed.batch_size,
                packed.seq_len,
                Some(&packed.source_mask),
                false,
                &mut unused_rng,
            )?;
            let logits = model.decode_batch_with_dropout(
                g,
                device,
                &packed.decoder_input_ids,
                packed.batch_size,
                packed.seq_len,
                memory,
                Some(&packed.source_mask),
                false,
                &mut unused_rng,
            )?;
            Ok((memory, logits))
        })?;

        let total_slots = packed.batch_size * packed.seq_len;
        let flat_logits = graph.nodes[logits]
            .data
            .contiguous()?
            .reshape(&[total_slots, vocab_size])?;
        let targets = Tensor::from_slice(&packed.target_ids, &[total_slots], device)?;
        let one_hot = targets.one_hot(vocab_size)?;
        let log_probs = flat_logits.log_softmax(-1)?;
        let nll = log_probs
            .mul(&one_hot)?
            .sum(&[1], false)?
            .mul(&packed.valid_mask)?
            .sum(&[0], true)?
            .mul_scalar(-1.0)?;
        total_loss = Some(match total_loss {
            Some(total) => total.add(&nll)?,
            None => nll,
        });

        let predictions = flat_logits.argmax(1, false)?;
        let correct = predictions
            .one_hot(vocab_size)?
            .mul(&one_hot)?
            .sum(&[1], false)?
            .mul(&packed.valid_mask)?
            .sum(&[0], true)?;
        total_correct = Some(match total_correct {
            Some(total) => total.add(&correct)?,
            None => correct,
        });
        tokens += packed.valid_tokens;

        let max_content_lens: Vec<usize> = chunk.iter().map(|ex| ex.tokens.len()).collect();
        let greedy_batch = greedy_decode_batch(
            graph,
            device,
            model,
            memory,
            packed.source_mask,
            &max_content_lens,
        )?;
        for (predicted, example) in greedy_batch.iter().zip(chunk) {
            if *predicted == example.target_tokens() {
                exact_matches += 1;
            }
        }

        graph.truncate(base_len);
    }

    let total_loss = total_loss.expect("examples are non-empty").to_vec::<f32>()[0];
    let total_correct = total_correct
        .expect("examples are non-empty")
        .to_vec::<f32>()[0];

    Ok(Seq2SeqEvaluation {
        step,
        loss: total_loss / tokens as f32,
        token_accuracy: total_correct / tokens as f32,
        exact_match: exact_matches as f32 / examples.len() as f32,
        examples: examples.len(),
        tokens,
    })
}

/// Greedily decodes a batch of sequences simultaneously from batched encoder
/// `memory` using a KV cache, honoring each sequence's own maximum length.
fn greedy_decode_batch<R>(
    graph: &Graph<R>,
    device: &R::Device,
    model: &Seq2SeqTransformer,
    memory: NodeId,
    source_mask: Tensor<R>,
    max_content_lens: &[usize],
) -> Result<Vec<Vec<usize>>>
where
    R: Runtime<DType = DType>,
    R::Client: TensorOps<R> + CompareOps<R> + ScalarOps<R> + IndexingOps<R> + GemmEpilogueOps<R>,
{
    let batch_size = max_content_lens.len();
    let max_content_len = max_content_lens.iter().copied().max().unwrap_or(0);
    let vocab_size = model.vocab_size();
    let mut cache = model.init_kv_cache(graph, memory, Some(source_mask))?;
    let mut current_tokens = vec![BERT_CLS_TOKEN as i64; batch_size];
    let mut finished = vec![false; batch_size];
    let mut outputs: Vec<Vec<usize>> = max_content_lens
        .iter()
        .map(|&len| Vec::with_capacity(len))
        .collect();

    for step in 0..=max_content_len {
        let logits = model.decode_step_cached_batch(graph, device, &current_tokens, &mut cache)?;
        let rows = logits.to_vec::<f32>();

        let mut any_active = false;
        for row in 0..batch_size {
            if finished[row] {
                continue;
            }
            if step > max_content_lens[row] {
                finished[row] = true;
                current_tokens[row] = 0;
                continue;
            }
            let start = row * vocab_size;
            let next = rows[start..start + vocab_size]
                .iter()
                .enumerate()
                .max_by(|left, right| left.1.total_cmp(right.1))
                .map(|(index, _)| index)
                .expect("the vocabulary is non-empty");
            if next == BERT_SEP_TOKEN {
                finished[row] = true;
                current_tokens[row] = 0;
            } else {
                outputs[row].push(next);
                current_tokens[row] = next as i64;
                if step < max_content_lens[row] {
                    any_active = true;
                } else {
                    finished[row] = true;
                }
            }
        }
        if !any_active {
            break;
        }
    }

    Ok(outputs)
}

/// Greedily decodes one reversed sequence from encoder `memory` using a KV cache.
pub fn greedy_decode<R>(
    graph: &mut Graph<R>,
    device: &R::Device,
    model: &Seq2SeqTransformer,
    memory: NodeId,
    max_content_len: usize,
) -> Result<Vec<usize>>
where
    R: Runtime<DType = DType>,
    R::Client: TensorOps<R> + CompareOps<R> + ScalarOps<R> + IndexingOps<R> + GemmEpilogueOps<R>,
{
    let mut cache = model.init_kv_cache(graph, memory, None)?;
    let mut current_token = BERT_CLS_TOKEN;
    let mut output = Vec::with_capacity(max_content_len);

    for _ in 0..=max_content_len {
        let logits = model.decode_step_cached(graph, device, current_token, &mut cache)?;
        let last_row = logits.to_vec::<f32>();
        let next = last_row
            .iter()
            .enumerate()
            .max_by(|left, right| left.1.total_cmp(right.1))
            .map(|(index, _)| index)
            .expect("the vocabulary is non-empty");

        if next == BERT_SEP_TOKEN {
            break;
        }
        output.push(next);
        current_token = next;
    }

    Ok(output)
}

/// Runs greedy decoding for one example.
///
/// # Errors
///
/// Returns an error if the example is empty or a model operation fails.
pub fn predict_reverse<R>(
    graph: &mut Graph<R>,
    device: &R::Device,
    model: &Seq2SeqTransformer,
    example: &ReverseExample,
) -> Result<Vec<usize>>
where
    R: Runtime<DType = DType>,
    R::Client: TensorOps<R> + CompareOps<R> + ScalarOps<R> + IndexingOps<R> + GemmEpilogueOps<R>,
{
    if example.tokens.is_empty() {
        return invalid("tokens", "must not be empty");
    }

    let base_len = parameter_prefix_len(&model.parameters());
    let memory = graph.no_grad(|g| model.encode(g, device, &example.source_ids()))?;
    let prediction = greedy_decode(graph, device, model, memory, example.tokens.len())?;
    graph.truncate(base_len);
    Ok(prediction)
}

fn targets_one_hot<R>(
    target_ids: &[usize],
    vocab_size: usize,
    device: &R::Device,
) -> Result<Tensor<R>>
where
    R: Runtime<DType = DType>,
    R::Client: TensorOps<R> + CompareOps<R> + ScalarOps<R> + IndexingOps<R> + GemmEpilogueOps<R>,
{
    if target_ids.is_empty() {
        return invalid("target_ids", "must not be empty");
    }
    if target_ids.iter().any(|&target| target >= vocab_size) {
        return invalid("target_ids", "contains an ID outside the vocabulary");
    }
    let targets: Vec<i32> = target_ids.iter().map(|&target| target as i32).collect();
    Tensor::from_slice(&targets, &[targets.len()], device)?.one_hot(vocab_size)
}

fn cross_entropy_with_one_hot<R>(
    logits: &Tensor<R>,
    one_hot: &Tensor<R>,
    count: usize,
) -> Result<(Tensor<R>, Tensor<R>)>
where
    R: Runtime<DType = DType>,
    R::Client: TensorOps<R> + CompareOps<R> + ScalarOps<R> + IndexingOps<R> + GemmEpilogueOps<R>,
{
    let log_probabilities = logits.log_softmax(-1)?;
    let target_log_probabilities = log_probabilities.mul(one_hot)?.sum(&[1], false)?;
    let count = count as f64;
    let loss = target_log_probabilities
        .sum(&[0], true)?
        .mul_scalar(-1.0 / count)?;

    let probabilities = log_probabilities.exp()?;
    let gradient = probabilities.sub(one_hot)?.mul_scalar(1.0 / count)?;

    Ok((loss, gradient))
}

/// Computes mean token cross-entropy and its gradient with respect to logits.
fn cross_entropy_and_gradient<R>(
    graph: &Graph<R>,
    logits: NodeId,
    target_ids: &[usize],
    vocab_size: usize,
    device: &R::Device,
) -> Result<(Tensor<R>, Tensor<R>)>
where
    R: Runtime<DType = DType>,
    R::Client: TensorOps<R> + CompareOps<R> + ScalarOps<R> + IndexingOps<R> + GemmEpilogueOps<R>,
{
    let one_hot = targets_one_hot(target_ids, vocab_size, device)?;
    let shape = graph.nodes[logits].data.shape();
    if shape != [target_ids.len(), vocab_size] {
        return invalid(
            "logits",
            format!(
                "expected shape [{}, {vocab_size}], got {shape:?}",
                target_ids.len()
            ),
        );
    }
    cross_entropy_with_one_hot(&graph.nodes[logits].data, &one_hot, target_ids.len())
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

/// Runs the full encoder-decoder reversal demo on the selected backend.
///
/// Positional arguments are `[STEPS]`; capacity flags are `--d-model`,
/// `--d-ff`, `--n-heads`, `--layers`, `--max-len`, `--dropout`, `--lr`, and
/// `--seq-len`. Here `--seq-len` is the maximum content length; training samples
/// every length from one to that value. `--cpu` and `--seq2seq` are handled by
/// the binary.
///
/// # Errors
///
/// Returns an error if an argument, sequence length, or tensor operation is
/// invalid.
pub fn run_seq2seq_reverse<R>(device: &R::Device) -> std::result::Result<(), Box<dyn StdError>>
where
    R: Runtime<DType = DType>,
    R::Client: TensorOps<R> + CompareOps<R> + ScalarOps<R> + IndexingOps<R> + GemmEpilogueOps<R>,
{
    let arguments = ExampleArgs::parse(ExampleKind::Seq2Seq)?;
    let steps = arguments.steps.unwrap_or(DEFAULT_SEQ2SEQ_STEPS);
    let batch_size = arguments.batch_size.unwrap_or(DEFAULT_SEQ2SEQ_BATCH_SIZE);
    let max_sequence_length = arguments.sequence_length.unwrap_or(DEFAULT_SEQ2SEQ_SEQ_LEN);
    let capacity = arguments.capacity;

    if max_sequence_length > SEQ2SEQ_DIGITS {
        return Err(format!(
            "--seq-len must be at most {SEQ2SEQ_DIGITS} because each sequence uses distinct digits"
        )
        .into());
    }
    if capacity.max_len < max_sequence_length + 1 {
        return Err(format!(
            "--max-len must be at least --seq-len + 1 ({}); got {}",
            max_sequence_length + 1,
            capacity.max_len
        )
        .into());
    }

    let vocab = reverse_vocab();
    let digit_ids = digit_token_ids(&vocab).map_err(Box::<dyn StdError>::from)?;
    let mut data_rng = StdRng::seed_from_u64(17);
    let pool = generate_unique_examples(
        SEQ2SEQ_POOL_EXAMPLES,
        &digit_ids,
        max_sequence_length,
        &mut data_rng,
    )
    .map_err(Box::<dyn StdError>::from)?;
    let (training_examples, validation_examples, test_examples) =
        split_train_validation_test(&pool, &mut data_rng);

    let mut graph = Graph::<R>::new();
    let model = Seq2SeqTransformer::new(
        &mut graph,
        device,
        Seq2SeqConfig {
            vocab_size: vocab.len(),
            d_model: capacity.d_model,
            d_ff: capacity.d_ff,
            n_heads: capacity.n_heads,
            n_encoder_layers: capacity.n_layers,
            n_decoder_layers: capacity.n_layers,
            max_len: capacity.max_len,
            dropout: capacity.dropout,
        },
    )?;

    let validation_interval = steps.div_ceil(20).max(1);

    println!("Transformer encoder-decoder sequence reversal (variable length)");
    println!("  backend:           {}", R::name());
    println!("  task:              d1 ... dL [SEP] -> [CLS] dL ... d1 [SEP]");
    println!("  steps:             {steps} (batch_size={batch_size})");
    println!(
        "  sequences:         {} unique ({} train / {} validation / {} test)",
        pool.len(),
        training_examples.len(),
        validation_examples.len(),
        test_examples.len()
    );
    println!(
        "  sequence length:   1..={} content tokens",
        max_sequence_length
    );
    println!(
        "  vocabulary:        {} tokens ({} digits + special tokens)",
        vocab.len(),
        SEQ2SEQ_DIGITS
    );
    println!(
        "  model:             {} encoder + {} decoder layers, d_model={}, d_ff={}, {} heads, max_len={}, dropout={:.2}",
        model.config.n_encoder_layers,
        model.config.n_decoder_layers,
        model.config.d_model,
        model.config.d_ff,
        model.config.n_heads,
        model.config.max_len,
        model.config.dropout
    );
    println!();

    let mut rng = StdRng::seed_from_u64(7);
    let history = train_seq2seq(
        &mut graph,
        device,
        &model,
        Seq2SeqTrainingSet {
            train_examples: &training_examples,
            validation_examples: &validation_examples,
            test_examples: &test_examples,
        },
        &Seq2SeqTrainConfig {
            steps,
            batch_size,
            progress_interval: validation_interval,
            optimizer: AdamWConfig {
                learning_rate: arguments.learning_rate.unwrap_or(3e-3),
                weight_decay: 0.01,
                ..AdamWConfig::default()
            },
            schedule: LRSchedule {
                warmup_steps: validation_interval.min(50),
                min_lr_ratio: 0.1,
            },
            validation_interval,
            ..Seq2SeqTrainConfig::default()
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
        print_seq2seq_evaluation("Validation (checkpoint selection)", &validation);
        println!();
        print_seq2seq_evaluation("Test (held out; evaluated once)", &test);
    }

    println!();
    println!("Sample greedy predictions:");
    for example in test_examples.iter().take(DISPLAY_EXAMPLES) {
        let predicted = predict_reverse(&mut graph, device, &model, example)?;
        println!("  input:     {}", format_tokens(&vocab, &example.tokens));
        println!(
            "  target:    {}",
            format_tokens(&vocab, &example.target_tokens())
        );
        println!(
            "  predicted: {} ({})",
            format_tokens(&vocab, &predicted),
            if predicted == example.target_tokens() {
                "exact"
            } else {
                "mismatch"
            }
        );
    }

    Ok(())
}

fn print_seq2seq_evaluation(label: &str, evaluation: &Seq2SeqEvaluation) {
    println!("{label}:");
    println!("  loss:            {:.4}", evaluation.loss);
    println!(
        "  token accuracy:  {:.1}% ({} target tokens)",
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
    ) -> Result<Seq2SeqTransformer>
    where
        R::Client: TensorOps<R> + CompareOps<R> + ScalarOps<R> + IndexingOps<R> + GemmEpilogueOps<R>,
    {
        Seq2SeqTransformer::new(
            graph,
            device,
            Seq2SeqConfig {
                vocab_size,
                d_model: 16,
                d_ff: 32,
                n_heads: 2,
                n_encoder_layers: 1,
                n_decoder_layers: 1,
                max_len,
                dropout: 0.0,
            },
        )
    }

    #[test]
    fn test_reverse_vocab_maps_each_digit() {
        let (vocab, digits) = test_vocab_and_digits();

        assert_eq!(digits.len(), SEQ2SEQ_DIGITS);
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

        assert!(!example.tokens.is_empty());
        assert!(example.tokens.len() <= 4);
        let unique: HashSet<usize> = example.tokens.iter().copied().collect();
        assert_eq!(unique.len(), example.tokens.len());

        let source = example.source_ids();
        assert_eq!(&source[..source.len() - 1], example.tokens.as_slice());
        assert_eq!(source[source.len() - 1], BERT_SEP_TOKEN);

        let decoder_input = example.decoder_input_ids();
        assert_eq!(decoder_input[0], BERT_CLS_TOKEN);
        assert_eq!(&decoder_input[1..], example.target_tokens().as_slice());

        let target = example.target_ids();
        assert_eq!(
            &target[..target.len() - 1],
            example.target_tokens().as_slice()
        );
        assert_eq!(target[target.len() - 1], BERT_SEP_TOKEN);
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
        assert!(
            examples
                .iter()
                .all(|example| { (1..=3).contains(&example.tokens.len()) })
        );
    }

    #[test]
    fn test_train_seq2seq_runs_and_updates_parameters() -> Result<()> {
        let device = CpuDevice::new();
        let (vocab, digits) = test_vocab_and_digits();
        let mut data_rng = StdRng::seed_from_u64(17);
        let pool = generate_unique_examples(90, &digits, 2, &mut data_rng)?;
        let (training, validation, test) = split_train_validation_test(&pool, &mut data_rng);
        let mut graph = Graph::<CpuRuntime>::new();
        let model = test_model(&mut graph, &device, vocab.len(), 4)?;

        let parameters = model.parameters();
        let base_len = parameter_prefix_len(&parameters);
        let before: Vec<Vec<f32>> = parameters
            .iter()
            .map(|&parameter| graph.nodes[parameter].data.to_vec::<f32>())
            .collect();

        let mut rng = StdRng::seed_from_u64(7);
        let history = train_seq2seq(
            &mut graph,
            &device,
            &model,
            Seq2SeqTrainingSet {
                train_examples: &training,
                validation_examples: &validation,
                test_examples: &test,
            },
            &Seq2SeqTrainConfig {
                steps: 3,
                batch_size: 4,
                validation_interval: 2,
                restore_best: false,
                ..Seq2SeqTrainConfig::default()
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

        let predicted = predict_reverse(&mut graph, &device, &model, &test[0])?;
        assert!(predicted.len() <= test[0].tokens.len() + 1);
        assert!(
            predicted
                .iter()
                .all(|&token| token < vocab.len() && token != BERT_CLS_TOKEN)
        );
        assert_eq!(graph.nodes.len(), base_len);
        Ok(())
    }

    #[test]
    fn test_gradcheck_batched_padded_cross_entropy() -> Result<()> {
        use crate::autograd::gradcheck::assert_close_slice;

        let device = CpuDevice::new();
        let vocab_size = 8;
        let examples = [
            ReverseExample { tokens: vec![5] },       // length 1 + SEP = 2 valid slots, 2 padded
            ReverseExample { tokens: vec![5, 6, 7] }, // length 3 + SEP = 4 valid slots
        ];
        let refs: Vec<&ReverseExample> = examples.iter().collect();
        let packed = pack_batch(&refs, &device)?;

        let mut logits_vals: Vec<f32> = (0..packed.batch_size * packed.seq_len * vocab_size)
            .map(|i| ((i * 7 + 2) % 11) as f32 * 0.15 - 0.75)
            .collect();
        let mut g = Graph::<CpuRuntime>::new();
        let node = g.variable(Tensor::from_slice(
            &logits_vals,
            &[packed.batch_size, packed.seq_len, vocab_size],
            &device,
        )?)?;
        let (_, grad) =
            batched_cross_entropy_and_gradient(&g, node, &packed, vocab_size, &device)?;
        let analytic = grad.to_vec::<f32>();

        // Padded slots in sequence 0 (positions 2 and 3) must receive exact zero gradient.
        for &padded_grad in &analytic[2 * vocab_size..4 * vocab_size] {
            assert_eq!(padded_grad, 0.0, "padded slot received non-zero gradient");
        }

        let eps = 2e-3_f32;
        let mut numeric = Vec::with_capacity(logits_vals.len());
        for idx in 0..logits_vals.len() {
            let orig = logits_vals[idx];
            logits_vals[idx] = orig + eps;
            g.nodes[node].data = Tensor::from_slice(
                &logits_vals,
                &[packed.batch_size, packed.seq_len, vocab_size],
                &device,
            )?;
            let loss_plus =
                batched_cross_entropy_and_gradient(&g, node, &packed, vocab_size, &device)?
                    .0
                    .to_vec::<f32>()[0];

            logits_vals[idx] = orig - eps;
            g.nodes[node].data = Tensor::from_slice(
                &logits_vals,
                &[packed.batch_size, packed.seq_len, vocab_size],
                &device,
            )?;
            let loss_minus =
                batched_cross_entropy_and_gradient(&g, node, &packed, vocab_size, &device)?
                    .0
                    .to_vec::<f32>()[0];

            logits_vals[idx] = orig;
            numeric.push((loss_plus - loss_minus) / (2.0 * eps));
        }

        assert_close_slice(&analytic, &numeric, 2e-3, 2e-2, "seq2seq_batched_ce");
        Ok(())
    }

    #[test]
    fn test_batched_greedy_decode_matches_single_greedy_decode() -> Result<()> {
        let device = CpuDevice::new();
        let (vocab, digits) = test_vocab_and_digits();
        let mut graph = Graph::<CpuRuntime>::new();
        let model = test_model(&mut graph, &device, vocab.len(), 6)?;
        let examples = vec![
            ReverseExample {
                tokens: vec![digits[1]],
            },
            ReverseExample {
                tokens: vec![digits[2], digits[3], digits[4]],
            },
            ReverseExample {
                tokens: vec![digits[5], digits[6]],
            },
        ];

        let mut single_preds = Vec::new();
        for ex in &examples {
            single_preds.push(predict_reverse(&mut graph, &device, &model, ex)?);
        }

        let refs: Vec<&ReverseExample> = examples.iter().collect();
        let packed = pack_batch(&refs, &device)?;
        let mut rng = StdRng::seed_from_u64(0);
        let mem = model.encode_batch_with_dropout(
            &mut graph,
            &device,
            &packed.source_ids,
            packed.batch_size,
            packed.seq_len,
            Some(&packed.source_mask),
            false,
            &mut rng,
        )?;
        let max_content_lens: Vec<usize> = examples.iter().map(|ex| ex.tokens.len()).collect();
        let batched_preds = greedy_decode_batch(
            &graph,
            &device,
            &model,
            mem,
            packed.source_mask,
            &max_content_lens,
        )?;
        assert_eq!(batched_preds, single_preds);
        Ok(())
    }

    #[test]
    fn test_wgpu_seq2seq_train_and_eval_runs() -> Result<()> {
        use numr::runtime::wgpu::{WgpuDevice, WgpuRuntime, is_wgpu_available};
        if !is_wgpu_available() {
            return Ok(());
        }

        let device = WgpuDevice::new(0);
        let (vocab, digits) = test_vocab_and_digits();
        let mut data_rng = StdRng::seed_from_u64(17);
        let pool = generate_unique_examples(30, &digits, 3, &mut data_rng)?;
        let (training, validation, test) = split_train_validation_test(&pool, &mut data_rng);
        let mut graph = Graph::<WgpuRuntime>::new();
        let model = test_model(&mut graph, &device, vocab.len(), 6)?;

        let mut rng = StdRng::seed_from_u64(7);
        let history = train_seq2seq(
            &mut graph,
            &device,
            &model,
            Seq2SeqTrainingSet {
                train_examples: &training,
                validation_examples: &validation,
                test_examples: &test,
            },
            &Seq2SeqTrainConfig {
                steps: 2,
                batch_size: 4,
                validation_interval: 2,
                restore_best: false,
                ..Seq2SeqTrainConfig::default()
            },
            &mut rng,
        )?;

        assert_eq!(history.steps_run, 2);
        assert!(history.losses.iter().all(|l| l.is_finite()));
        assert!(history.final_evaluation.unwrap().loss.is_finite());
        assert!(history.final_test_evaluation.unwrap().loss.is_finite());
        Ok(())
    }
}
