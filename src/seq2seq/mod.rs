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
use crate::transformer::{
    Decoder, DecoderKvCache, Encoder, TokenEmbedding, fused_add_layer_norm_tensor, linear,
    linear_tensor, normal_init,
};
use numr::ops::GemmEpilogueOps;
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
        R::Client: TensorOps<R> + CompareOps<R> + ScalarOps<R> + IndexingOps<R> + GemmEpilogueOps<R>,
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
        R::Client: TensorOps<R> + CompareOps<R> + ScalarOps<R> + IndexingOps<R> + GemmEpilogueOps<R>,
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

        let positions = graph.positions_tensor(device, token_ids.len())?;
        let token = self.token.forward(graph, device, token_ids)?;
        let position = self.position.forward_tensor(graph, positions)?;
        let normalized = graph.fused_add_layer_norm(
            token,
            position,
            self.gamma,
            self.beta,
            SEQ2SEQ_LAYER_NORM_EPS,
        )?;

        if training {
            graph.dropout(normalized, dropout_probability, rng)
        } else {
            Ok(normalized)
        }
    }

    /// Applies batched token `[batch, seq_len]` and position embeddings followed
    /// by fused LayerNorm and optional dropout.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_batch_with_dropout<R>(
        &self,
        graph: &mut Graph<R>,
        device: &R::Device,
        token_ids: &[i64],
        batch_size: usize,
        seq_len: usize,
        dropout_probability: f32,
        training: bool,
        rng: &mut impl RngExt,
    ) -> Result<autograd::NodeId>
    where
        R: Runtime<DType = DType>,
        R::Client: TensorOps<R> + CompareOps<R> + ScalarOps<R> + IndexingOps<R> + GemmEpilogueOps<R>,
    {
        if batch_size == 0 || seq_len == 0 {
            return invalid("token_ids", "batch_size and seq_len must be non-zero");
        }
        if seq_len > self.position.vocab_size {
            return invalid(
                "token_ids",
                format!(
                    "sequence length {seq_len} exceeds max_len {}",
                    self.position.vocab_size
                ),
            );
        }
        let token_indices = Tensor::from_slice(token_ids, &[batch_size, seq_len], device)?;
        let token = self.token.forward_tensor(graph, token_indices)?;
        let positions = graph.positions_tensor(device, seq_len)?;
        let position = self.position.forward_tensor(graph, positions)?;
        let d_model = graph.nodes[self.token.table].data.shape()[1];
        let pos_broadcast = graph.reshape(position, &[1, seq_len, d_model])?;
        let combined = graph.sum(token, pos_broadcast)?;
        let normalized =
            graph.layer_norm(combined, self.gamma, self.beta, SEQ2SEQ_LAYER_NORM_EPS)?;
        if training {
            graph.dropout(normalized, dropout_probability, rng)
        } else {
            Ok(normalized)
        }
    }

    /// Looks up a single token (or batch of single tokens) at `position`
    /// without adding graph nodes.
    pub fn forward_step_tensor<R>(
        &self,
        graph: &Graph<R>,
        device: &R::Device,
        token_ids: &[i64],
        position: usize,
        batched: bool,
    ) -> Result<Tensor<R>>
    where
        R: Runtime<DType = DType>,
        R::Client: TensorOps<R> + CompareOps<R> + ScalarOps<R> + IndexingOps<R> + GemmEpilogueOps<R>,
    {
        if position >= self.position.vocab_size {
            return invalid(
                "position",
                format!(
                    "position {position} exceeds max_len {}",
                    self.position.vocab_size
                ),
            );
        }

        let batch = token_ids.len();
        let client = R::default_client(device);
        let token_idx = Tensor::from_slice(token_ids, &[batch], device)?;
        let pos_idx = Tensor::from_slice(&[position as i64], &[1], device)?;
        let token = client.embedding_lookup(&graph.nodes[self.token.table].data, &token_idx)?;
        let pos = client.embedding_lookup(&graph.nodes[self.position.table].data, &pos_idx)?;
        let d_model = graph.nodes[self.token.table].data.shape()[1];
        let (token, pos) = if batched {
            let token = token.reshape(&[batch, 1, d_model])?;
            let pos = pos.reshape(&[1, 1, d_model])?.broadcast_to(&[batch, 1, d_model])?.contiguous()?;
            (token, pos)
        } else {
            (token, pos)
        };
        fused_add_layer_norm_tensor(
            &token,
            &pos,
            &graph.nodes[self.gamma].data,
            &graph.nodes[self.beta].data,
            SEQ2SEQ_LAYER_NORM_EPS,
        )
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

/// Per-sequence or batched KV cache holding precomputed encoder cross-attention
/// K/V and growing decoder self-attention K/V across all decoder layers.
pub struct Seq2SeqKvCache<R: Runtime> {
    layers: Vec<DecoderKvCache<R>>,
    memory_mask: Option<Tensor<R>>,
    batched: bool,
    step: usize,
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
        R::Client: TensorOps<R> + CompareOps<R> + ScalarOps<R> + IndexingOps<R> + GemmEpilogueOps<R>,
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
        R::Client: TensorOps<R> + CompareOps<R> + ScalarOps<R> + IndexingOps<R> + GemmEpilogueOps<R>,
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
        R::Client: TensorOps<R> + CompareOps<R> + ScalarOps<R> + IndexingOps<R> + GemmEpilogueOps<R>,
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
    #[allow(dead_code)]
    pub fn decode<R>(
        &self,
        graph: &mut Graph<R>,
        device: &R::Device,
        target_ids: &[usize],
        memory: autograd::NodeId,
    ) -> Result<autograd::NodeId>
    where
        R: Runtime<DType = DType>,
        R::Client: TensorOps<R> + CompareOps<R> + ScalarOps<R> + IndexingOps<R> + GemmEpilogueOps<R>,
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
        R::Client: TensorOps<R> + CompareOps<R> + ScalarOps<R> + IndexingOps<R> + GemmEpilogueOps<R>,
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
        R::Client: TensorOps<R> + CompareOps<R> + ScalarOps<R> + IndexingOps<R> + GemmEpilogueOps<R>,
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
        R::Client: TensorOps<R> + CompareOps<R> + ScalarOps<R> + IndexingOps<R> + GemmEpilogueOps<R>,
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

    /// Encodes a batch of padded source sequences `[batch, src_len]` with an
    /// optional `[batch, 1, 1, src_len]` additive padding mask.
    #[allow(clippy::too_many_arguments)]
    pub fn encode_batch_with_dropout<R>(
        &self,
        graph: &mut Graph<R>,
        device: &R::Device,
        source_ids: &[i64],
        batch_size: usize,
        src_len: usize,
        source_mask: Option<&Tensor<R>>,
        training: bool,
        rng: &mut impl RngExt,
    ) -> Result<autograd::NodeId>
    where
        R: Runtime<DType = DType>,
        R::Client: TensorOps<R> + CompareOps<R> + ScalarOps<R> + IndexingOps<R> + GemmEpilogueOps<R>,
    {
        let mut hidden = self.source_embeddings.forward_batch_with_dropout(
            graph,
            device,
            source_ids,
            batch_size,
            src_len,
            self.config.dropout,
            training,
            rng,
        )?;
        for layer in &self.encoder_layers {
            hidden = layer.forward_masked_with_dropout(
                graph,
                device,
                hidden,
                source_mask,
                self.config.dropout,
                training,
                rng,
            )?;
        }
        Ok(hidden)
    }

    /// Decodes a batch of padded target inputs `[batch, tgt_len]` against
    /// batched encoder `memory` `[batch, src_len, d_model]`.
    #[allow(clippy::too_many_arguments)]
    pub fn decode_batch_with_dropout<R>(
        &self,
        graph: &mut Graph<R>,
        device: &R::Device,
        target_ids: &[i64],
        batch_size: usize,
        tgt_len: usize,
        memory: autograd::NodeId,
        source_mask: Option<&Tensor<R>>,
        training: bool,
        rng: &mut impl RngExt,
    ) -> Result<autograd::NodeId>
    where
        R: Runtime<DType = DType>,
        R::Client: TensorOps<R> + CompareOps<R> + ScalarOps<R> + IndexingOps<R> + GemmEpilogueOps<R>,
    {
        let mut hidden = self.target_embeddings.forward_batch_with_dropout(
            graph,
            device,
            target_ids,
            batch_size,
            tgt_len,
            self.config.dropout,
            training,
            rng,
        )?;
        for layer in &self.decoder_layers {
            hidden = layer.forward_masked_with_dropout(
                graph,
                device,
                hidden,
                memory,
                source_mask,
                self.config.dropout,
                training,
                rng,
            )?;
        }
        linear(graph, hidden, self.output_w, self.output_b)
    }

    /// Initializes an autoregressive KV cache from encoder `memory` (either
    /// 2-D `[src_len, d_model]` or 3-D `[batch, src_len, d_model]`).
    pub fn init_kv_cache<R>(
        &self,
        graph: &Graph<R>,
        memory: autograd::NodeId,
        memory_mask: Option<Tensor<R>>,
    ) -> Result<Seq2SeqKvCache<R>>
    where
        R: Runtime<DType = DType>,
        R::Client: TensorOps<R> + CompareOps<R> + ScalarOps<R> + IndexingOps<R> + GemmEpilogueOps<R>,
    {
        let memory_data = &graph.nodes[memory].data;
        let batched = memory_data.shape().len() == 3;
        let mut layers = Vec::with_capacity(self.decoder_layers.len());
        for layer in &self.decoder_layers {
            layers.push(layer.init_kv_cache(graph, memory_data)?);
        }
        Ok(Seq2SeqKvCache {
            layers,
            memory_mask,
            batched,
            step: 0,
        })
    }

    /// Runs a single autoregressive decoding step for `token_id` using `cache`,
    /// returning `[1, vocab_size]` logits without allocating autograd nodes.
    pub fn decode_step_cached<R>(
        &self,
        graph: &Graph<R>,
        device: &R::Device,
        token_id: usize,
        cache: &mut Seq2SeqKvCache<R>,
    ) -> Result<Tensor<R>>
    where
        R: Runtime<DType = DType>,
        R::Client: TensorOps<R> + CompareOps<R> + ScalarOps<R> + IndexingOps<R> + GemmEpilogueOps<R>,
    {
        self.decode_step_cached_batch(graph, device, &[token_id as i64], cache)
    }

    /// Runs a single batched autoregressive decoding step for `token_ids`
    /// (`[batch]`) using `cache`, returning `[batch, 1, vocab_size]` (when
    /// batched) or `[1, vocab_size]` (when unbatched) logits without allocating
    /// autograd nodes.
    pub fn decode_step_cached_batch<R>(
        &self,
        graph: &Graph<R>,
        device: &R::Device,
        token_ids: &[i64],
        cache: &mut Seq2SeqKvCache<R>,
    ) -> Result<Tensor<R>>
    where
        R: Runtime<DType = DType>,
        R::Client: TensorOps<R> + CompareOps<R> + ScalarOps<R> + IndexingOps<R> + GemmEpilogueOps<R>,
    {
        let mut hidden = self.target_embeddings.forward_step_tensor(
            graph,
            device,
            token_ids,
            cache.step,
            cache.batched,
        )?;

        let mask = cache.memory_mask.as_ref();
        for (layer, layer_cache) in self.decoder_layers.iter().zip(&mut cache.layers) {
            hidden = layer.forward_step_cached(graph, &hidden, layer_cache, mask)?;
        }
        cache.step += 1;

        linear_tensor(
            &hidden,
            &graph.nodes[self.output_w].data,
            &graph.nodes[self.output_b].data,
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
            ("encoder attention", model.encoder_layers[0].attn.w_q),
            (
                "decoder self-attention",
                model.decoder_layers[0].self_attn.w_q,
            ),
            (
                "decoder cross-attention",
                model.decoder_layers[0].cross_attn.w_q,
            ),
            ("output", model.output_w),
        ];
        for (name, parameter) in parameters {
            assert!(
                graph.nodes[parameter]
                    .grad
                    .as_ref()
                    .expect("parameter should have a gradient")
                    .to_vec::<f32>()
                    .iter()
                    .any(|value| value.abs() > 1e-8),
                "{name} received no gradient"
            );
        }
        Ok(())
    }

    #[test]
    fn test_kv_cached_decode_matches_full_decode() -> Result<()> {
        let (device, mut graph, model) = build()?;
        let source = [5, 6, 7, 3];
        let target_input = [2, 7, 6, 5];

        let memory = model.encode(&mut graph, &device, &source)?;
        let full_logits = model.decode(&mut graph, &device, &target_input, memory)?;
        let full = graph.nodes[full_logits].data.to_vec::<f32>();

        let mut cache = model.init_kv_cache(&graph, memory, None)?;
        for (step, &token) in target_input.iter().enumerate() {
            let step_logits = model.decode_step_cached(&graph, &device, token, &mut cache)?;
            let step_vec = step_logits.to_vec::<f32>();
            let expected = &full[step * 16..(step + 1) * 16];
            for (actual, expected) in step_vec.iter().zip(expected) {
                assert!(
                    (actual - expected).abs() < 1e-4,
                    "step {step} mismatch: cached {actual} vs full {expected}"
                );
            }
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

    #[test]
    fn test_batched_seq2seq_matches_unbatched() -> Result<()> {
        let (device, mut graph, model) = build()?;
        let base_len = graph.nodes.len();
        let mut rng = rand::rngs::StdRng::seed_from_u64(0);

        // Two variable-length sequences: length 2+1=3 and length 4+1=5.
        let src_a = [5_usize, 6, 3];
        let tgt_a = [2_usize, 6, 5];
        let src_b = [7_usize, 8, 9, 10, 3];
        let tgt_b = [2_usize, 10, 9, 8, 7];

        let logits_a = model.forward(&mut graph, &device, &src_a, &tgt_a)?;
        let expected_a = graph.nodes[logits_a].data.to_vec::<f32>();
        graph.truncate(base_len);

        let logits_b = model.forward(&mut graph, &device, &src_b, &tgt_b)?;
        let expected_b = graph.nodes[logits_b].data.to_vec::<f32>();
        graph.truncate(base_len);

        let padded_src = [5_i64, 6, 3, 0, 0, 7, 8, 9, 10, 3];
        let padded_tgt = [2_i64, 6, 5, 0, 0, 2, 10, 9, 8, 7];
        let src_mask = Tensor::from_slice(
            &[0.0_f32, 0.0, 0.0, -1e9, -1e9, 0.0, 0.0, 0.0, 0.0, 0.0],
            &[2, 1, 1, 5],
            &device,
        )?;
        let mem = model.encode_batch_with_dropout(
            &mut graph,
            &device,
            &padded_src,
            2,
            5,
            Some(&src_mask),
            false,
            &mut rng,
        )?;
        let batched_logits = model.decode_batch_with_dropout(
            &mut graph,
            &device,
            &padded_tgt,
            2,
            5,
            mem,
            Some(&src_mask),
            false,
            &mut rng,
        )?;
        let batched = graph.nodes[batched_logits].data.to_vec::<f32>();
        let v = model.vocab_size();

        // Sequence A occupies rows 0..3 of batch item 0.
        for (actual, expected) in batched[..3 * v].iter().zip(&expected_a) {
            assert!(
                (actual - expected).abs() < 1e-4,
                "seq A mismatch: batched={actual} vs unbatched={expected}"
            );
        }
        // Sequence B occupies all 5 rows of batch item 1.
        for (actual, expected) in batched[5 * v..10 * v].iter().zip(&expected_b) {
            assert!(
                (actual - expected).abs() < 1e-4,
                "seq B mismatch: batched={actual} vs unbatched={expected}"
            );
        }
        Ok(())
    }

    #[test]
    fn test_gradcheck_seq2seq_batched() -> Result<()> {
        use crate::autograd::gradcheck::{check_directional_grads, upstream_weights};

        let (device, mut graph, model) = build()?;
        let parameters = model.parameters();
        let base_len = graph.nodes.len();
        let padded_src = [5_i64, 6, 3, 0, 7, 8, 9, 3];
        let padded_tgt = [2_i64, 6, 5, 0, 2, 9, 8, 7];
        let src_mask = Tensor::from_slice(
            &[0.0_f32, 0.0, 0.0, -1e9, 0.0, 0.0, 0.0, 0.0],
            &[2, 1, 1, 4],
            &device,
        )?;
        let v = model.vocab_size();
        // Zero out padded target slot (batch 0, pos 3) in upstream weights.
        let mut weights = upstream_weights(2 * 4 * v);
        for w in &mut weights[3 * v..4 * v] {
            *w = 0.0;
        }
        let seed = Tensor::from_slice(&weights, &[2, 4, v], &device)?;

        let mut rng = rand::rngs::StdRng::seed_from_u64(0);
        let mem = model.encode_batch_with_dropout(
            &mut graph,
            &device,
            &padded_src,
            2,
            4,
            Some(&src_mask),
            false,
            &mut rng,
        )?;
        let logits = model.decode_batch_with_dropout(
            &mut graph,
            &device,
            &padded_tgt,
            2,
            4,
            mem,
            Some(&src_mask),
            false,
            &mut rng,
        )?;
        graph.backward_with_grad(logits, seed)?;
        graph.truncate(base_len);

        check_directional_grads(
            &mut graph,
            &device,
            &parameters,
            |g| {
                let mut r = rand::rngs::StdRng::seed_from_u64(0);
                let y = g.no_grad(|g| {
                    let m = model.encode_batch_with_dropout(
                        g,
                        &device,
                        &padded_src,
                        2,
                        4,
                        Some(&src_mask),
                        false,
                        &mut r,
                    )?;
                    model.decode_batch_with_dropout(
                        g,
                        &device,
                        &padded_tgt,
                        2,
                        4,
                        m,
                        Some(&src_mask),
                        false,
                        &mut r,
                    )
                })?;
                let vals = g.nodes[y].data.to_vec::<f32>();
                g.truncate(base_len);
                Ok(vals
                    .iter()
                    .zip(&weights)
                    .map(|(&val, &w)| f64::from(val) * f64::from(w))
                    .sum())
            },
            53,
            5,
            2e-3,
            5e-3,
            3e-2,
            "seq2seq_batched",
        )?;

        Ok(())
    }
}
