//! A small encoder-decoder Transformer.
//!
//! The encoder is the same bidirectional stack used by BERT. The decoder adds
//! causal self-attention, encoder-decoder cross-attention, and an autoregressive
//! output projection. Source and target embeddings are learned separately, and
//! both use learned absolute position embeddings.
//!
//! The model is intentionally task-agnostic. The sequence-reversal demo in
//! [`reverse`] owns the synthetic data, training loop, and greedy decoder.

pub mod reverse;

use crate::autograd::{self, Graph};
use crate::transformer::{Decoder, Encoder, TokenEmbedding, linear, normal_init};
use numr::prelude::*;
use rand::RngExt;
use rand::SeedableRng;

/// LayerNorm epsilon used by the encoder-decoder model.
pub const SEQ2SEQ_LAYER_NORM_EPS: f32 = 1e-5;

/// Hyperparameters for [`Seq2SeqTransformer`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Seq2SeqConfig {
    /// Number of tokens in the shared source/target vocabulary.
    pub vocab_size: usize,
    /// Hidden/model dimension.
    pub d_model: usize,
    /// Feed-forward hidden dimension.
    pub d_ff: usize,
    /// Number of attention heads; must divide `d_model`.
    pub n_heads: usize,
    /// Number of encoder layers.
    pub n_encoder_layers: usize,
    /// Number of decoder layers.
    pub n_decoder_layers: usize,
    /// Maximum source or target length supported by position embeddings.
    pub max_len: usize,
    /// Inverted dropout probability applied during training.
    pub dropout: f32,
}

impl Seq2SeqConfig {
    fn validate(&self) -> Result<()> {
        if self.vocab_size == 0 {
            return invalid("vocab_size", "must be greater than zero");
        }
        if self.d_model == 0 || self.d_ff == 0 {
            return invalid("model dimensions", "must be greater than zero");
        }
        if self.n_heads == 0 || !self.d_model.is_multiple_of(self.n_heads) {
            return invalid(
                "n_heads",
                format!(
                    "must be greater than zero and divide d_model ({})",
                    self.d_model
                ),
            );
        }
        if self.n_encoder_layers == 0 || self.n_decoder_layers == 0 {
            return invalid("n_layers", "encoder and decoder need at least one layer");
        }
        if self.max_len < 2 {
            return invalid("max_len", "must be at least two");
        }
        if !(0.0..1.0).contains(&self.dropout) {
            return invalid("dropout", "must be in [0, 1)");
        }
        Ok(())
    }
}

/// Token and position embeddings shared by one side of the model.
///
/// Unlike BERT, the encoder-decoder model has no segment embeddings: the source
/// and target use separate embedding blocks, and position is the only other
/// input feature.
pub struct Seq2SeqEmbeddings {
    /// Learned token embedding table.
    pub token: TokenEmbedding,
    /// Learned absolute position embedding table.
    pub position: TokenEmbedding,
    /// LayerNorm scale.
    pub gamma: autograd::NodeId,
    /// LayerNorm shift.
    pub beta: autograd::NodeId,
}

impl Seq2SeqEmbeddings {
    /// Creates randomly initialized token and position embeddings.
    ///
    /// # Errors
    ///
    /// Returns an error if a dimension is zero or tensor allocation fails.
    pub fn new<R>(
        graph: &mut Graph<R>,
        device: &R::Device,
        vocab_size: usize,
        d_model: usize,
        max_len: usize,
    ) -> Result<Self>
    where
        R: Runtime<DType = DType>,
        R::Client: TensorOps<R> + CompareOps<R> + ScalarOps<R> + IndexingOps<R>,
    {
        if vocab_size == 0 || d_model == 0 || max_len == 0 {
            return invalid("embedding dimensions", "must all be greater than zero");
        }

        let token = TokenEmbedding::new(graph, device, vocab_size, d_model)?;
        let position = TokenEmbedding::new(graph, device, max_len, d_model)?;
        let gamma = graph.variable(Tensor::ones(&[1, d_model], DType::F32, device)?)?;
        let beta = graph.variable(Tensor::zeros(&[1, d_model], DType::F32, device)?)?;

        Ok(Self {
            token,
            position,
            gamma,
            beta,
        })
    }

    /// Applies token and position embeddings followed by LayerNorm.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_with_dropout<R>(
        &self,
        graph: &mut Graph<R>,
        device: &R::Device,
        token_ids: &[usize],
        dropout_probability: f32,
        training: bool,
        rng: &mut impl RngExt,
    ) -> Result<autograd::NodeId>
    where
        R: Runtime<DType = DType>,
        R::Client: TensorOps<R> + CompareOps<R> + ScalarOps<R> + IndexingOps<R>,
    {
        if token_ids.is_empty() {
            return invalid("token_ids", "must not be empty");
        }
        if token_ids.len() > self.position.vocab_size {
            return invalid(
                "token_ids",
                format!(
                    "sequence length {} exceeds max_len {}",
                    token_ids.len(),
                    self.position.vocab_size
                ),
            );
        }
        if token_ids.iter().any(|&id| id >= self.token.vocab_size) {
            return invalid("token_ids", "contains an ID outside the vocabulary");
        }

        let positions: Vec<usize> = (0..token_ids.len()).collect();
        let token = self.token.forward(graph, device, token_ids)?;
        let position = self.position.forward(graph, device, &positions)?;
        let combined = graph.sum(token, position)?;
        let normalized =
            graph.layer_norm(combined, self.gamma, self.beta, SEQ2SEQ_LAYER_NORM_EPS)?;

        if training {
            graph.dropout(normalized, dropout_probability, rng)
        } else {
            Ok(normalized)
        }
    }

    /// Returns the trainable embedding parameters.
    pub fn parameters(&self) -> Vec<autograd::NodeId> {
        vec![self.token.table, self.position.table, self.gamma, self.beta]
    }
}

/// Full encoder-decoder Transformer.
pub struct Seq2SeqTransformer {
    /// Model hyperparameters.
    pub config: Seq2SeqConfig,
    /// Source-side embeddings.
    pub source_embeddings: Seq2SeqEmbeddings,
    /// Target-side embeddings.
    pub target_embeddings: Seq2SeqEmbeddings,
    /// Bidirectional encoder layers.
    pub encoder_layers: Vec<Encoder>,
    /// Causal decoder layers with cross-attention.
    pub decoder_layers: Vec<Decoder>,
    /// Output projection weight with shape `[d_model, vocab_size]`.
    pub output_w: autograd::NodeId,
    /// Output projection bias with shape `[1, vocab_size]`.
    pub output_b: autograd::NodeId,
}

impl Seq2SeqTransformer {
    /// Builds a randomly initialized encoder-decoder Transformer.
    ///
    /// # Errors
    ///
    /// Returns an error if the configuration is invalid or tensor allocation
    /// fails.
    pub fn new<R>(graph: &mut Graph<R>, device: &R::Device, config: Seq2SeqConfig) -> Result<Self>
    where
        R: Runtime<DType = DType>,
        R::Client: TensorOps<R> + CompareOps<R> + ScalarOps<R> + IndexingOps<R>,
    {
        config.validate()?;

        let source_embeddings = Seq2SeqEmbeddings::new(
            graph,
            device,
            config.vocab_size,
            config.d_model,
            config.max_len,
        )?;
        let target_embeddings = Seq2SeqEmbeddings::new(
            graph,
            device,
            config.vocab_size,
            config.d_model,
            config.max_len,
        )?;

        let mut encoder_layers = Vec::with_capacity(config.n_encoder_layers);
        for _ in 0..config.n_encoder_layers {
            encoder_layers.push(Encoder::new(
                graph,
                device,
                config.d_model,
                config.d_ff,
                config.n_heads,
            )?);
        }

        let mut decoder_layers = Vec::with_capacity(config.n_decoder_layers);
        for _ in 0..config.n_decoder_layers {
            decoder_layers.push(Decoder::new(
                graph,
                device,
                config.d_model,
                config.d_ff,
                config.n_heads,
            )?);
        }

        let output_w = graph.variable(Tensor::from_slice(
            &normal_init(config.d_model * config.vocab_size, 0.02),
            &[config.d_model, config.vocab_size],
            device,
        )?)?;
        let output_b =
            graph.variable(Tensor::zeros(&[1, config.vocab_size], DType::F32, device)?)?;

        Ok(Self {
            config,
            source_embeddings,
            target_embeddings,
            encoder_layers,
            decoder_layers,
            output_w,
            output_b,
        })
    }

    /// Encodes source token IDs.
    ///
    /// # Errors
    ///
    /// Returns an error if the input is invalid or a tensor operation fails.
    pub fn encode<R>(
        &self,
        graph: &mut Graph<R>,
        device: &R::Device,
        source_ids: &[usize],
    ) -> Result<autograd::NodeId>
    where
        R: Runtime<DType = DType>,
        R::Client: TensorOps<R> + CompareOps<R> + ScalarOps<R> + IndexingOps<R>,
    {
        let mut unused_rng = rand::rngs::StdRng::seed_from_u64(0);
        self.encode_with_dropout(graph, device, source_ids, false, &mut unused_rng)
    }

    /// Encodes source token IDs with optional dropout.
    pub fn encode_with_dropout<R>(
        &self,
        graph: &mut Graph<R>,
        device: &R::Device,
        source_ids: &[usize],
        training: bool,
        rng: &mut impl RngExt,
    ) -> Result<autograd::NodeId>
    where
        R: Runtime<DType = DType>,
        R::Client: TensorOps<R> + CompareOps<R> + ScalarOps<R> + IndexingOps<R>,
    {
        let mut hidden = self.source_embeddings.forward_with_dropout(
            graph,
            device,
            source_ids,
            self.config.dropout,
            training,
            rng,
        )?;

        for layer in &self.encoder_layers {
            hidden = layer.forward_with_dropout(
                graph,
                device,
                hidden,
                self.config.dropout,
                training,
                rng,
            )?;
        }

        Ok(hidden)
    }

    /// Decodes target token IDs against encoder `memory`.
    ///
    /// # Errors
    ///
    /// Returns an error if the input is invalid or a tensor operation fails.
    pub fn decode<R>(
        &self,
        graph: &mut Graph<R>,
        device: &R::Device,
        target_ids: &[usize],
        memory: autograd::NodeId,
    ) -> Result<autograd::NodeId>
    where
        R: Runtime<DType = DType>,
        R::Client: TensorOps<R> + CompareOps<R> + ScalarOps<R> + IndexingOps<R>,
    {
        let mut unused_rng = rand::rngs::StdRng::seed_from_u64(0);
        self.decode_with_dropout(graph, device, target_ids, memory, false, &mut unused_rng)
    }

    /// Decodes target token IDs with optional dropout.
    pub fn decode_with_dropout<R>(
        &self,
        graph: &mut Graph<R>,
        device: &R::Device,
        target_ids: &[usize],
        memory: autograd::NodeId,
        training: bool,
        rng: &mut impl RngExt,
    ) -> Result<autograd::NodeId>
    where
        R: Runtime<DType = DType>,
        R::Client: TensorOps<R> + CompareOps<R> + ScalarOps<R> + IndexingOps<R>,
    {
        let mut hidden = self.target_embeddings.forward_with_dropout(
            graph,
            device,
            target_ids,
            self.config.dropout,
            training,
            rng,
        )?;

        for layer in &self.decoder_layers {
            hidden = layer.forward_with_dropout(
                graph,
                device,
                hidden,
                memory,
                self.config.dropout,
                training,
                rng,
            )?;
        }

        let logits = linear(graph, hidden, self.output_w, self.output_b)?;
        Ok(logits)
    }

    /// Runs the full encoder-decoder forward pass.
    ///
    /// `target_input_ids` must already be shifted right: it starts with the
    /// start token and ends before the final target token.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_with_dropout<R>(
        &self,
        graph: &mut Graph<R>,
        device: &R::Device,
        source_ids: &[usize],
        target_input_ids: &[usize],
        training: bool,
        rng: &mut impl RngExt,
    ) -> Result<autograd::NodeId>
    where
        R: Runtime<DType = DType>,
        R::Client: TensorOps<R> + CompareOps<R> + ScalarOps<R> + IndexingOps<R>,
    {
        let memory = self.encode_with_dropout(graph, device, source_ids, training, rng)?;
        self.decode_with_dropout(graph, device, target_input_ids, memory, training, rng)
    }

    /// Runs the full forward pass without dropout.
    ///
    /// # Errors
    ///
    /// Returns an error if the input is invalid or a tensor operation fails.
    #[allow(dead_code)]
    pub fn forward<R>(
        &self,
        graph: &mut Graph<R>,
        device: &R::Device,
        source_ids: &[usize],
        target_input_ids: &[usize],
    ) -> Result<autograd::NodeId>
    where
        R: Runtime<DType = DType>,
        R::Client: TensorOps<R> + CompareOps<R> + ScalarOps<R> + IndexingOps<R>,
    {
        let mut unused_rng = rand::rngs::StdRng::seed_from_u64(0);
        self.forward_with_dropout(
            graph,
            device,
            source_ids,
            target_input_ids,
            false,
            &mut unused_rng,
        )
    }

    /// Returns every trainable parameter in deterministic order.
    pub fn parameters(&self) -> Vec<autograd::NodeId> {
        let mut parameters = self.source_embeddings.parameters();
        parameters.extend(self.target_embeddings.parameters());
        for layer in &self.encoder_layers {
            parameters.extend(layer.parameters());
        }
        for layer in &self.decoder_layers {
            parameters.extend(layer.parameters());
        }
        parameters.push(self.output_w);
        parameters.push(self.output_b);
        parameters
    }

    /// Returns the number of tokens in the vocabulary.
    pub fn vocab_size(&self) -> usize {
        self.config.vocab_size
    }
}

fn invalid<T>(argument: &'static str, reason: impl Into<String>) -> Result<T> {
    Err(Error::InvalidArgument {
        arg: argument,
        reason: reason.into(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use numr::runtime::cpu::{CpuDevice, CpuRuntime};

    fn config() -> Seq2SeqConfig {
        Seq2SeqConfig {
            vocab_size: 16,
            d_model: 16,
            d_ff: 32,
            n_heads: 2,
            n_encoder_layers: 2,
            n_decoder_layers: 2,
            max_len: 12,
            dropout: 0.0,
        }
    }

    fn build() -> Result<(CpuDevice, Graph<CpuRuntime>, Seq2SeqTransformer)> {
        let device = CpuDevice::new();
        let mut graph = Graph::<CpuRuntime>::new();
        let model = Seq2SeqTransformer::new(&mut graph, &device, config())?;
        Ok((device, graph, model))
    }

    #[test]
    fn test_forward_shapes() -> Result<()> {
        let (device, mut graph, model) = build()?;
        let source = [5, 6, 7, 3];
        let target_input = [2, 7, 6, 5];

        let logits = model.forward(&mut graph, &device, &source, &target_input)?;

        assert_eq!(graph.nodes[logits].data.shape(), &[4, 16]);
        Ok(())
    }

    #[test]
    fn test_decoder_is_causal() -> Result<()> {
        let (device, mut graph, model) = build()?;
        let source = [5, 6, 7, 3];

        // Changing a future target token must not change earlier decoder
        // logits. Both prefixes above position 1 are identical.
        let first = model.forward(&mut graph, &device, &source, &[2, 7, 6, 5])?;
        let second = model.forward(&mut graph, &device, &source, &[2, 7, 3, 3])?;

        let first = &graph.nodes[first].data.to_vec::<f32>()[..2 * 16];
        let second = &graph.nodes[second].data.to_vec::<f32>()[..2 * 16];
        for (left, right) in first.iter().zip(second) {
            assert!((left - right).abs() < 1e-5, "future token leaked backwards");
        }
        Ok(())
    }

    #[test]
    fn test_backward_reaches_all_sections() -> Result<()> {
        let (device, mut graph, model) = build()?;
        let logits = model.forward(&mut graph, &device, &[5, 6, 7, 3], &[2, 7, 6, 5])?;
        graph.backward_with_grad(logits, Tensor::ones(&[4, 16], DType::F32, &device)?)?;

        let parameters = [
            ("source token", model.source_embeddings.token.table),
            ("target token", model.target_embeddings.token.table),
            ("encoder attention", model.encoder_layers[0].attn.w_q[0]),
            (
                "decoder self-attention",
                model.decoder_layers[0].self_attn.w_q[0],
            ),
            (
                "decoder cross-attention",
                model.decoder_layers[0].cross_attn.w_q[0],
            ),
            ("output", model.output_w),
        ];
        for (name, parameter) in parameters {
            assert!(
                graph.nodes[parameter]
                    .grad
                    .to_vec::<f32>()
                    .iter()
                    .any(|value| value.abs() > 1e-8),
                "{name} received no gradient"
            );
        }
        Ok(())
    }

    #[test]
    fn test_rejects_invalid_config() {
        let device = CpuDevice::new();
        let mut graph = Graph::<CpuRuntime>::new();
        let mut bad = config();
        bad.n_heads = 3;

        assert!(Seq2SeqTransformer::new(&mut graph, &device, bad).is_err());
    }

    #[test]
    fn test_sequence_longer_than_max_len_is_rejected() -> Result<()> {
        let (device, mut graph, model) = build()?;
        let source: Vec<usize> = std::iter::repeat_n(5, 13).collect();
        let target: Vec<usize> = std::iter::repeat_n(6, 13).collect();

        assert!(
            model
                .forward(&mut graph, &device, &source, &target)
                .is_err()
        );
        Ok(())
    }
}
