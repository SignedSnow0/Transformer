//! Transformer building blocks backed by the local autograd graph.
//!
//! This module implements the reusable components used by the BERT and
//! encoder-decoder examples, operating on sequence-major tensors with shape
//! `[sequence_length, model_dimension]`. The implementation features:
//!
//! - Learned token embeddings
//! - Multi-head self-attention with a configurable number of heads
//! - Causal self-attention and encoder-decoder cross-attention
//! - Encoder and decoder blocks with feed-forward networks
//! - Post-LayerNorm residual blocks, as in BERT and Vaswani et al. (2017)
//! - Training-only dropout on residual branches and attention weights
mod embedding;

pub use embedding::TokenEmbedding;

use crate::autograd;
use numr::prelude::*;
use rand::rngs::StdRng;
use rand::{RngExt, SeedableRng};
use std::sync::Mutex;

const LAYER_NORM_EPS: f32 = 1e-5;

/// Seed used when parameter initialization is not explicitly seeded.
const DEFAULT_INIT_SEED: u64 = 0x5EED_5EED;

/// Process-wide random source for parameter initialization.
static INIT_RNG: Mutex<Option<StdRng>> = Mutex::new(None);

/// Multi-head attention over sequence-major tensors `[seq_len, d_model]`.
///
/// Each of the `n_heads` heads projects into a `d_head = d_model / n_heads`
/// subspace, computes scaled dot-product attention independently, and the
/// head outputs are concatenated along the feature dimension and projected by
/// `w_o`. Attention is bidirectional, as required by BERT.
///
/// # Parameters
///
/// - Per-head query/key/value projections: `w_q`, `b_q`, `w_k`, `b_k`, `w_v`, `b_v`
/// - Output projection: `w_o`, `b_o`
pub struct MultiHeadAttention {
    pub n_heads: usize,
    pub d_head: usize,
    pub w_q: Vec<autograd::NodeId>,
    pub b_q: Vec<autograd::NodeId>,
    pub w_k: Vec<autograd::NodeId>,
    pub b_k: Vec<autograd::NodeId>,
    pub w_v: Vec<autograd::NodeId>,
    pub b_v: Vec<autograd::NodeId>,
    pub w_o: autograd::NodeId,
    pub b_o: autograd::NodeId,
}

impl MultiHeadAttention {
    /// Creates a multi-head attention layer with initialized parameters.
    ///
    /// # Arguments
    ///
    /// * `graph` - Autograd graph to register parameters in
    /// * `device` - Device for tensor allocation
    /// * `d_model` - Model dimension (embedding size)
    /// * `n_heads` - Number of attention heads; must divide `d_model`
    ///
    /// # Errors
    ///
    /// Returns an error if `n_heads` is zero, does not divide `d_model`, or
    /// tensor allocation fails.
    pub fn new<R>(
        graph: &mut autograd::Graph<R>,
        device: &R::Device,
        d_model: usize,
        n_heads: usize,
    ) -> Result<Self>
    where
        R: Runtime<DType = DType>,
        R::Client: TensorOps<R> + CompareOps<R> + ScalarOps<R> + IndexingOps<R>,
    {
        if n_heads == 0 || !d_model.is_multiple_of(n_heads) {
            return Err(Error::InvalidArgument {
                arg: "n_heads",
                reason: format!("must be greater than zero and divide d_model ({d_model})"),
            });
        }
        let d_head = d_model / n_heads;
        let mut w_q = Vec::with_capacity(n_heads);
        let mut b_q = Vec::with_capacity(n_heads);
        let mut w_k = Vec::with_capacity(n_heads);
        let mut b_k = Vec::with_capacity(n_heads);
        let mut w_v = Vec::with_capacity(n_heads);
        let mut b_v = Vec::with_capacity(n_heads);

        for _ in 0..n_heads {
            w_q.push(graph.variable(Tensor::from_slice(
                &kaiming_init(d_model * d_head, d_model),
                &[d_model, d_head],
                device,
            )?)?);
            b_q.push(graph.variable(Tensor::zeros(&[1, d_head], DType::F32, device)?)?);

            w_k.push(graph.variable(Tensor::from_slice(
                &kaiming_init(d_model * d_head, d_model),
                &[d_model, d_head],
                device,
            )?)?);
            b_k.push(graph.variable(Tensor::zeros(&[1, d_head], DType::F32, device)?)?);

            w_v.push(graph.variable(Tensor::from_slice(
                &kaiming_init(d_model * d_head, d_model),
                &[d_model, d_head],
                device,
            )?)?);
            b_v.push(graph.variable(Tensor::zeros(&[1, d_head], DType::F32, device)?)?);
        }

        let w_o = graph.variable(Tensor::from_slice(
            &kaiming_init(d_model * d_model, d_model),
            &[d_model, d_model],
            device,
        )?)?;
        let b_o = graph.variable(Tensor::zeros(&[1, d_model], DType::F32, device)?)?;

        Ok(Self {
            n_heads,
            d_head,
            w_q,
            b_q,
            w_k,
            b_k,
            w_v,
            b_v,
            w_o,
            b_o,
        })
    }

    /// Applies multi-head attention without dropout.
    ///
    /// Training code should call [`Self::forward_with_dropout`].
    #[cfg(test)]
    pub fn forward<R>(
        &self,
        graph: &mut autograd::Graph<R>,
        device: &R::Device,
        query: autograd::NodeId,
    ) -> Result<autograd::NodeId>
    where
        R: Runtime<DType = DType>,
        R::Client: TensorOps<R> + CompareOps<R> + ScalarOps<R> + IndexingOps<R>,
    {
        let mut unused_rng = StdRng::seed_from_u64(0);
        self.forward_with_dropout(graph, device, query, 0.0, false, &mut unused_rng)
    }

    /// Applies bidirectional multi-head self-attention with optional dropout on
    /// the attention probabilities.
    ///
    /// `rng` is only sampled when `training` is true, so evaluation is
    /// deterministic. BERT applies dropout to the attention distribution as
    /// well as to residual branches in its encoder.
    pub fn forward_with_dropout<R>(
        &self,
        graph: &mut autograd::Graph<R>,
        device: &R::Device,
        query: autograd::NodeId,
        dropout_probability: f32,
        training: bool,
        rng: &mut impl RngExt,
    ) -> Result<autograd::NodeId>
    where
        R: Runtime<DType = DType>,
        R::Client: TensorOps<R> + CompareOps<R> + ScalarOps<R> + IndexingOps<R>,
    {
        self.forward_attention_with_dropout(
            graph,
            device,
            query,
            query,
            false,
            dropout_probability,
            training,
            rng,
        )
    }

    /// Applies causal multi-head self-attention.
    ///
    /// Position `t` can attend only to positions `0..=t`; future positions are
    /// masked before the softmax. This is the self-attention used by the
    /// Transformer decoder.
    pub fn forward_causal_with_dropout<R>(
        &self,
        graph: &mut autograd::Graph<R>,
        device: &R::Device,
        query: autograd::NodeId,
        dropout_probability: f32,
        training: bool,
        rng: &mut impl RngExt,
    ) -> Result<autograd::NodeId>
    where
        R: Runtime<DType = DType>,
        R::Client: TensorOps<R> + CompareOps<R> + ScalarOps<R> + IndexingOps<R>,
    {
        self.forward_attention_with_dropout(
            graph,
            device,
            query,
            query,
            true,
            dropout_probability,
            training,
            rng,
        )
    }

    /// Applies multi-head cross-attention between a decoder query and encoder
    /// memory.
    ///
    /// Queries come from `query`; keys and values come from `memory`. Every
    /// query position may attend to every memory position.
    pub fn forward_cross_with_dropout<R>(
        &self,
        graph: &mut autograd::Graph<R>,
        device: &R::Device,
        query: autograd::NodeId,
        memory: autograd::NodeId,
        dropout_probability: f32,
        training: bool,
        rng: &mut impl RngExt,
    ) -> Result<autograd::NodeId>
    where
        R: Runtime<DType = DType>,
        R::Client: TensorOps<R> + CompareOps<R> + ScalarOps<R> + IndexingOps<R>,
    {
        self.forward_attention_with_dropout(
            graph,
            device,
            query,
            memory,
            false,
            dropout_probability,
            training,
            rng,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn forward_attention_with_dropout<R>(
        &self,
        graph: &mut autograd::Graph<R>,
        device: &R::Device,
        query: autograd::NodeId,
        memory: autograd::NodeId,
        causal: bool,
        dropout_probability: f32,
        training: bool,
        rng: &mut impl RngExt,
    ) -> Result<autograd::NodeId>
    where
        R: Runtime<DType = DType>,
        R::Client: TensorOps<R> + CompareOps<R> + ScalarOps<R> + IndexingOps<R>,
    {
        let query_shape = graph.nodes[query].data.shape().to_vec();
        let memory_shape = graph.nodes[memory].data.shape().to_vec();
        let d_model = graph.nodes[self.w_o].data.shape()[0];

        if query_shape.len() != 2 || memory_shape.len() != 2 {
            return invalid_attention("attention inputs must be two-dimensional");
        }
        if query_shape[1] != d_model || memory_shape[1] != d_model {
            return invalid_attention(format!(
                "attention inputs must have width d_model ({d_model}), got query {:?} and memory {:?}",
                query_shape, memory_shape
            ));
        }
        if causal && query_shape[0] != memory_shape[0] {
            return invalid_attention(format!(
                "causal attention requires equal query and key lengths, got {} and {}",
                query_shape[0], memory_shape[0]
            ));
        }

        let scale = 1.0 / (self.d_head as f32).sqrt();
        let scale_node = graph.variable(Tensor::from_slice(&[scale], &[1], device)?)?;
        let causal_mask = if causal {
            Some(causal_mask(graph, device, query_shape[0])?)
        } else {
            None
        };

        let mut heads = Vec::with_capacity(self.n_heads);
        for head in 0..self.n_heads {
            let q = linear(graph, query, self.w_q[head], self.b_q[head])?;
            let k = linear(graph, memory, self.w_k[head], self.b_k[head])?;
            let v = linear(graph, memory, self.w_v[head], self.b_v[head])?;

            let k_t = graph.transpose(k)?;
            let raw_scores = graph.matmul(q, k_t)?;
            let scaled_scores = graph.mul(raw_scores, scale_node)?;
            let scaled_scores = match causal_mask {
                Some(mask) => graph.sum(scaled_scores, mask)?,
                None => scaled_scores,
            };

            let attn_probs = graph.softmax(scaled_scores)?;
            let attn_probs = if training {
                graph.dropout(attn_probs, dropout_probability, rng)?
            } else {
                attn_probs
            };
            heads.push(graph.matmul(attn_probs, v)?);
        }

        let concatenated = graph.concat(&heads, 1)?;
        linear(graph, concatenated, self.w_o, self.b_o)
    }

    /// Returns the node IDs of every trainable parameter in this layer.
    pub fn parameters(&self) -> Vec<autograd::NodeId> {
        let mut params = Vec::with_capacity(6 * self.n_heads + 2);
        for head in 0..self.n_heads {
            params.extend([
                self.w_q[head],
                self.b_q[head],
                self.w_k[head],
                self.b_k[head],
                self.w_v[head],
                self.b_v[head],
            ]);
        }
        params.push(self.w_o);
        params.push(self.b_o);
        params
    }
}

/// BERT encoder layer.
///
/// The encoder implements multi-head bidirectional self-attention followed by
/// a position-wise feed-forward network. Both sub-layers use Post-LayerNorm
/// with residual connections, matching Vaswani et al. (2017):
///
/// ```text
/// x1 = LayerNorm(x + Dropout(MHA(x)))
/// x2 = LayerNorm(x1 + Dropout(FFN(x1)))
/// ```
///
/// # Parameters
///
/// - Multi-head self-attention
/// - Layer norms: `gamma_1`, `beta_1` (post-attention), `gamma_2`, `beta_2` (post-FFN)
/// - FFN projections: `w_1`, `b_1`, `w_2`, `b_2`
///
/// All weights are initialized using Kaiming normal initialization,
/// biases are zero-initialized, and LayerNorm parameters are initialized
/// with gamma=1.0 and beta=0.0.
pub struct Encoder {
    pub attn: MultiHeadAttention,
    pub gamma_1: autograd::NodeId,
    pub beta_1: autograd::NodeId,

    pub w_1: autograd::NodeId,
    pub b_1: autograd::NodeId,
    pub w_2: autograd::NodeId,
    pub b_2: autograd::NodeId,
    pub gamma_2: autograd::NodeId,
    pub beta_2: autograd::NodeId,
}

impl Encoder {
    /// Creates a new encoder layer with initialized parameters.
    ///
    /// # Arguments
    ///
    /// * `graph` - Autograd graph to register parameters in
    /// * `device` - Device for tensor allocation
    /// * `d_model` - Model dimension (embedding size)
    /// * `d_ff` - Feed-forward hidden dimension
    /// * `n_heads` - Number of attention heads; must divide `d_model`
    ///
    /// # Errors
    ///
    /// Returns an error if the attention configuration is invalid or tensor
    /// allocation fails.
    pub fn new<R>(
        graph: &mut autograd::Graph<R>,
        device: &R::Device,
        d_model: usize,
        d_ff: usize,
        n_heads: usize,
    ) -> Result<Self>
    where
        R: Runtime<DType = DType>,
        R::Client: TensorOps<R> + CompareOps<R> + ScalarOps<R> + IndexingOps<R>,
    {
        let attn = MultiHeadAttention::new(graph, device, d_model, n_heads)?;

        let gamma_1 = graph.variable(Tensor::ones(&[1, d_model], DType::F32, device)?)?;
        let beta_1 = graph.variable(Tensor::zeros(&[1, d_model], DType::F32, device)?)?;

        let w_1 = graph.variable(Tensor::from_slice(
            &kaiming_init(d_model * d_ff, d_model),
            &[d_model, d_ff],
            device,
        )?)?;
        let b_1 = graph.variable(Tensor::zeros(&[1, d_ff], DType::F32, device)?)?;

        let w_2 = graph.variable(Tensor::from_slice(
            &kaiming_init(d_ff * d_model, d_ff),
            &[d_ff, d_model],
            device,
        )?)?;
        let b_2 = graph.variable(Tensor::zeros(&[1, d_model], DType::F32, device)?)?;

        let gamma_2 = graph.variable(Tensor::ones(&[1, d_model], DType::F32, device)?)?;
        let beta_2 = graph.variable(Tensor::zeros(&[1, d_model], DType::F32, device)?)?;

        Ok(Self {
            attn,
            gamma_1,
            beta_1,
            w_1,
            b_1,
            w_2,
            b_2,
            gamma_2,
            beta_2,
        })
    }

    /// Forward pass through the encoder layer.
    ///
    /// # Arguments
    ///
    /// * `graph` - Autograd graph to build computation in
    /// * `device` - Device (used for temporary tensors)
    /// * `x` - Input node ID with shape `[seq_len, d_model]`
    ///
    /// # Returns
    ///
    /// Node ID of output tensor with shape `[seq_len, d_model]`
    ///
    /// # Computation
    ///
    /// 1. Bidirectional multi-head self-attention
    /// 2. Optional dropout, residual connection, then LayerNorm
    /// 3. Position-wise FFN: Linear -> GELU -> Linear
    /// 4. Optional dropout, residual connection, then LayerNorm
    #[allow(dead_code)]
    pub fn forward<R>(
        &self,
        graph: &mut autograd::Graph<R>,
        device: &R::Device,
        x: autograd::NodeId,
    ) -> Result<autograd::NodeId>
    where
        R: Runtime<DType = DType>,
        R::Client: TensorOps<R> + CompareOps<R> + ScalarOps<R> + IndexingOps<R>,
    {
        let mut unused_rng = StdRng::seed_from_u64(0);
        self.forward_with_dropout(graph, device, x, 0.0, false, &mut unused_rng)
    }

    /// Forward pass with optional dropout on attention weights and residual
    /// branches.
    ///
    /// `rng` is only sampled when `training` is true and `dropout_probability`
    /// is greater than zero, so evaluation passes are deterministic.
    pub fn forward_with_dropout<R>(
        &self,
        graph: &mut autograd::Graph<R>,
        device: &R::Device,
        x: autograd::NodeId,
        dropout_probability: f32,
        training: bool,
        rng: &mut impl RngExt,
    ) -> Result<autograd::NodeId>
    where
        R: Runtime<DType = DType>,
        R::Client: TensorOps<R> + CompareOps<R> + ScalarOps<R> + IndexingOps<R>,
    {
        let attn_out =
            self.attn
                .forward_with_dropout(graph, device, x, dropout_probability, training, rng)?;
        let attn_out = if training {
            graph.dropout(attn_out, dropout_probability, rng)?
        } else {
            attn_out
        };
        let x_1 = graph.sum(x, attn_out)?;
        let x_1 = graph.layer_norm(x_1, self.gamma_1, self.beta_1, LAYER_NORM_EPS)?;

        let ffn_hidden = linear(graph, x_1, self.w_1, self.b_1)?;
        let ffn_activated = graph.gelu(ffn_hidden)?;
        let ffn_out = linear(graph, ffn_activated, self.w_2, self.b_2)?;
        let ffn_out = if training {
            graph.dropout(ffn_out, dropout_probability, rng)?
        } else {
            ffn_out
        };
        let x_2 = graph.sum(x_1, ffn_out)?;

        graph.layer_norm(x_2, self.gamma_2, self.beta_2, LAYER_NORM_EPS)
    }

    /// Returns the node IDs of every trainable parameter in this layer.
    pub fn parameters(&self) -> Vec<autograd::NodeId> {
        let mut params = self.attn.parameters();
        params.extend([
            self.gamma_1,
            self.beta_1,
            self.w_1,
            self.b_1,
            self.w_2,
            self.b_2,
            self.gamma_2,
            self.beta_2,
        ]);
        params
    }
}

/// Transformer decoder layer.
///
/// The decoder combines causal self-attention, encoder-decoder cross-attention,
/// and a position-wise feed-forward network. Each sub-layer uses the same
/// Post-LayerNorm residual pattern as the encoder:
///
/// ```text
/// x1 = LayerNorm(x + Dropout(MaskedMHA(x)))
/// x2 = LayerNorm(x1 + Dropout(CrossMHA(x1, memory)))
/// x3 = LayerNorm(x2 + Dropout(FFN(x2)))
/// ```
///
/// # Parameters
///
/// - Causal self-attention
/// - Cross-attention over the encoder output
/// - Layer norms: `gamma_1`, `beta_1`, `gamma_2`, `beta_2`, `gamma_3`, `beta_3`
/// - FFN projections: `w_1`, `b_1`, `w_2`, `b_2`
pub struct Decoder {
    pub self_attn: MultiHeadAttention,
    pub cross_attn: MultiHeadAttention,
    pub gamma_1: autograd::NodeId,
    pub beta_1: autograd::NodeId,
    pub gamma_2: autograd::NodeId,
    pub beta_2: autograd::NodeId,
    pub gamma_3: autograd::NodeId,
    pub beta_3: autograd::NodeId,
    pub w_1: autograd::NodeId,
    pub b_1: autograd::NodeId,
    pub w_2: autograd::NodeId,
    pub b_2: autograd::NodeId,
}

impl Decoder {
    /// Creates a decoder layer with initialized parameters.
    ///
    /// # Errors
    ///
    /// Returns an error if the attention configuration is invalid or tensor
    /// allocation fails.
    pub fn new<R>(
        graph: &mut autograd::Graph<R>,
        device: &R::Device,
        d_model: usize,
        d_ff: usize,
        n_heads: usize,
    ) -> Result<Self>
    where
        R: Runtime<DType = DType>,
        R::Client: TensorOps<R> + CompareOps<R> + ScalarOps<R> + IndexingOps<R>,
    {
        let self_attn = MultiHeadAttention::new(graph, device, d_model, n_heads)?;
        let cross_attn = MultiHeadAttention::new(graph, device, d_model, n_heads)?;

        let gamma_1 = graph.variable(Tensor::ones(&[1, d_model], DType::F32, device)?)?;
        let beta_1 = graph.variable(Tensor::zeros(&[1, d_model], DType::F32, device)?)?;
        let gamma_2 = graph.variable(Tensor::ones(&[1, d_model], DType::F32, device)?)?;
        let beta_2 = graph.variable(Tensor::zeros(&[1, d_model], DType::F32, device)?)?;
        let gamma_3 = graph.variable(Tensor::ones(&[1, d_model], DType::F32, device)?)?;
        let beta_3 = graph.variable(Tensor::zeros(&[1, d_model], DType::F32, device)?)?;

        let w_1 = graph.variable(Tensor::from_slice(
            &kaiming_init(d_model * d_ff, d_model),
            &[d_model, d_ff],
            device,
        )?)?;
        let b_1 = graph.variable(Tensor::zeros(&[1, d_ff], DType::F32, device)?)?;
        let w_2 = graph.variable(Tensor::from_slice(
            &kaiming_init(d_ff * d_model, d_ff),
            &[d_ff, d_model],
            device,
        )?)?;
        let b_2 = graph.variable(Tensor::zeros(&[1, d_model], DType::F32, device)?)?;

        Ok(Self {
            self_attn,
            cross_attn,
            gamma_1,
            beta_1,
            gamma_2,
            beta_2,
            gamma_3,
            beta_3,
            w_1,
            b_1,
            w_2,
            b_2,
        })
    }

    /// Applies one decoder layer.
    ///
    /// # Arguments
    ///
    /// * `x` - Decoder hidden states with shape `[target_len, d_model]`
    /// * `memory` - Encoder output with shape `[source_len, d_model]`
    #[allow(clippy::too_many_arguments)]
    pub fn forward_with_dropout<R>(
        &self,
        graph: &mut autograd::Graph<R>,
        device: &R::Device,
        x: autograd::NodeId,
        memory: autograd::NodeId,
        dropout_probability: f32,
        training: bool,
        rng: &mut impl RngExt,
    ) -> Result<autograd::NodeId>
    where
        R: Runtime<DType = DType>,
        R::Client: TensorOps<R> + CompareOps<R> + ScalarOps<R> + IndexingOps<R>,
    {
        let self_out = self.self_attn.forward_causal_with_dropout(
            graph,
            device,
            x,
            dropout_probability,
            training,
            rng,
        )?;
        let self_out = if training {
            graph.dropout(self_out, dropout_probability, rng)?
        } else {
            self_out
        };
        let x_1 = graph.sum(x, self_out)?;
        let x_1 = graph.layer_norm(x_1, self.gamma_1, self.beta_1, LAYER_NORM_EPS)?;

        let cross_out = self.cross_attn.forward_cross_with_dropout(
            graph,
            device,
            x_1,
            memory,
            dropout_probability,
            training,
            rng,
        )?;
        let cross_out = if training {
            graph.dropout(cross_out, dropout_probability, rng)?
        } else {
            cross_out
        };
        let x_2 = graph.sum(x_1, cross_out)?;
        let x_2 = graph.layer_norm(x_2, self.gamma_2, self.beta_2, LAYER_NORM_EPS)?;

        let ffn_hidden = linear(graph, x_2, self.w_1, self.b_1)?;
        let ffn_activated = graph.gelu(ffn_hidden)?;
        let ffn_out = linear(graph, ffn_activated, self.w_2, self.b_2)?;
        let ffn_out = if training {
            graph.dropout(ffn_out, dropout_probability, rng)?
        } else {
            ffn_out
        };
        let x_3 = graph.sum(x_2, ffn_out)?;

        graph.layer_norm(x_3, self.gamma_3, self.beta_3, LAYER_NORM_EPS)
    }

    /// Returns the node IDs of every trainable parameter in this layer.
    pub fn parameters(&self) -> Vec<autograd::NodeId> {
        let mut params = self.self_attn.parameters();
        params.extend(self.cross_attn.parameters());
        params.extend([
            self.gamma_1,
            self.beta_1,
            self.gamma_2,
            self.beta_2,
            self.gamma_3,
            self.beta_3,
            self.w_1,
            self.b_1,
            self.w_2,
            self.b_2,
        ]);
        params
    }
}

/// Applies linear transformation: `output = input @ weight + bias`
pub(crate) fn linear<R>(
    graph: &mut autograd::Graph<R>,
    x: autograd::NodeId,
    w: autograd::NodeId,
    b: autograd::NodeId,
) -> Result<autograd::NodeId>
where
    R: Runtime<DType = DType>,
    R::Client: TensorOps<R> + CompareOps<R> + ScalarOps<R> + IndexingOps<R>,
{
    let wx = graph.matmul(x, w)?;
    graph.sum(wx, b)
}

/// Builds an additive lower-triangular mask.
///
/// Allowed positions contain `0`; future positions contain a large negative
/// value so their softmax probability is zero in `f32`.
fn causal_mask<R>(
    graph: &mut autograd::Graph<R>,
    device: &R::Device,
    length: usize,
) -> Result<autograd::NodeId>
where
    R: Runtime<DType = DType>,
    R::Client: TensorOps<R> + CompareOps<R> + ScalarOps<R> + IndexingOps<R>,
{
    let mut values = vec![0.0_f32; length * length];
    for row in 0..length {
        for column in (row + 1)..length {
            values[row * length + column] = -1e9;
        }
    }

    graph.variable(Tensor::from_slice(&values, &[length, length], device)?)
}

fn invalid_attention<T>(reason: impl Into<String>) -> Result<T> {
    Err(Error::InvalidArgument {
        arg: "attention",
        reason: reason.into(),
    })
}

/// Generates zero-mean normal initialization values with the given standard
/// deviation using the Box-Muller transform.
pub(crate) fn normal_init(size: usize, std: f32) -> Vec<f32> {
    let mut guard = INIT_RNG
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    let rng = guard.get_or_insert_with(|| StdRng::seed_from_u64(DEFAULT_INIT_SEED));

    (0..size)
        .map(|_| {
            // Clamp to avoid `ln(0)` if the RNG ever returns exactly zero.
            let u1: f32 = rng.random::<f32>().max(f32::MIN_POSITIVE);
            let u2: f32 = rng.random();
            let normal = (-2.0 * u1.ln()).sqrt() * (2.0 * std::f32::consts::PI * u2).cos();
            normal * std
        })
        .collect()
}

/// Generates Kaiming normal initialization values.
/// Standard deviation is `sqrt(2 / fan_in)`.
///
/// Used for weight initialization in linear layers.
/// Based on He et al. 2015: "Delving Deep into Rectifiers".
pub(crate) fn kaiming_init(size: usize, fan_in: usize) -> Vec<f32> {
    normal_init(size, (2.0 / fan_in as f32).sqrt())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::autograd::Graph;
    use numr::runtime::cpu::CpuDevice;

    fn setup() -> (CpuDevice, Graph) {
        (
            CpuDevice::new(),
            Graph::<numr::runtime::cpu::CpuRuntime>::new(),
        )
    }

    #[test]
    fn test_mha_forward_shape() -> Result<()> {
        let (device, mut graph) = setup();
        let d_model = 8;
        let n_heads = 2;
        let seq_len = 4;

        let attn = MultiHeadAttention::new(&mut graph, &device, d_model, n_heads)?;
        let input = graph.variable(Tensor::zeros(&[seq_len, d_model], DType::F32, &device)?)?;
        let out = attn.forward(&mut graph, &device, input)?;

        assert_eq!(graph.nodes[out].data.shape(), &[seq_len, d_model]);

        Ok(())
    }

    #[test]
    fn test_mha_backward_grads() -> Result<()> {
        let (device, mut graph) = setup();
        let d_model = 8;
        let n_heads = 2;
        let seq_len = 3;

        let attn = MultiHeadAttention::new(&mut graph, &device, d_model, n_heads)?;
        let input_data: Vec<f32> = (0..(seq_len * d_model))
            .map(|i| (i + 1) as f32 * 0.1)
            .collect();
        let input = graph.variable(Tensor::from_slice(
            &input_data,
            &[seq_len, d_model],
            &device,
        )?)?;
        let out = attn.forward(&mut graph, &device, input)?;

        let target_data: Vec<f32> = (0..(seq_len * d_model))
            .map(|i| (i + 1) as f32 * 0.05)
            .collect();
        let target = graph.variable(Tensor::from_slice(
            &target_data,
            &[seq_len, d_model],
            &device,
        )?)?;
        let loss = graph.mul(out, target)?;

        graph.backward_with_grad(
            loss,
            Tensor::ones(&[seq_len, d_model], DType::F32, &device)?,
        )?;

        let params = [
            ("w_q_0", attn.w_q[0]),
            ("b_q_0", attn.b_q[0]),
            ("w_o", attn.w_o),
            ("b_o", attn.b_o),
        ];
        for (name, param) in params {
            let grad = &graph.nodes[param].grad;
            assert!(
                grad.to_vec::<f32>().iter().any(|&g| g.abs() > 1e-8),
                "No grad for {}",
                name
            );
        }

        assert_eq!(
            graph.nodes[attn.b_q[0]].grad.shape(),
            &[1, d_model / n_heads]
        );

        Ok(())
    }

    #[test]
    fn test_causal_attention_ignores_future() -> Result<()> {
        let (device, mut graph) = setup();
        let d_model = 8;
        let n_heads = 2;
        let attn = MultiHeadAttention::new(&mut graph, &device, d_model, n_heads)?;

        let prefix_data: Vec<f32> = (0..d_model).map(|index| (index + 1) as f32 * 0.1).collect();
        let mut full_data = prefix_data.clone();
        full_data.extend((0..2 * d_model).map(|index| (index + 1) as f32 * 0.2));

        let prefix = graph.variable(Tensor::from_slice(&prefix_data, &[1, d_model], &device)?)?;
        let full = graph.variable(Tensor::from_slice(&full_data, &[3, d_model], &device)?)?;
        let mut rng = StdRng::seed_from_u64(0);

        let prefix_out =
            attn.forward_causal_with_dropout(&mut graph, &device, prefix, 0.0, false, &mut rng)?;
        let full_out =
            attn.forward_causal_with_dropout(&mut graph, &device, full, 0.0, false, &mut rng)?;

        let prefix_out = graph.nodes[prefix_out].data.to_vec::<f32>();
        let full_out = graph.nodes[full_out].data.to_vec::<f32>();
        for (prefix, full) in prefix_out.iter().zip(&full_out[..d_model]) {
            assert!(
                (prefix - full).abs() < 1e-6,
                "future positions changed the first causal output"
            );
        }
        Ok(())
    }

    #[test]
    fn test_cross_attention_shape_and_grads() -> Result<()> {
        let (device, mut graph) = setup();
        let d_model = 8;
        let n_heads = 2;
        let attn = MultiHeadAttention::new(&mut graph, &device, d_model, n_heads)?;
        let query = graph.variable(Tensor::from_slice(
            &(0..2 * d_model)
                .map(|index| (index + 1) as f32 * 0.1)
                .collect::<Vec<_>>(),
            &[2, d_model],
            &device,
        )?)?;
        let memory = graph.variable(Tensor::from_slice(
            &(0..5 * d_model)
                .map(|index| (index + 1) as f32 * 0.05)
                .collect::<Vec<_>>(),
            &[5, d_model],
            &device,
        )?)?;
        let mut rng = StdRng::seed_from_u64(0);

        let out = attn
            .forward_cross_with_dropout(&mut graph, &device, query, memory, 0.0, false, &mut rng)?;
        assert_eq!(graph.nodes[out].data.shape(), &[2, d_model]);

        graph.backward_with_grad(out, Tensor::ones(&[2, d_model], DType::F32, &device)?)?;
        assert!(
            graph.nodes[attn.w_k[0]]
                .grad
                .to_vec::<f32>()
                .iter()
                .any(|value| value.abs() > 1e-8),
            "cross-attention keys received no gradient"
        );
        Ok(())
    }

    #[test]
    fn test_decoder_forward_shape_and_grads() -> Result<()> {
        let (device, mut graph) = setup();
        let d_model = 8;
        let d_ff = 32;
        let n_heads = 2;
        let seq_len = 3;
        let decoder = Decoder::new(&mut graph, &device, d_model, d_ff, n_heads)?;
        let x = graph.variable(Tensor::from_slice(
            &(0..seq_len * d_model)
                .map(|index| (index + 1) as f32 * 0.1)
                .collect::<Vec<_>>(),
            &[seq_len, d_model],
            &device,
        )?)?;
        let memory = graph.variable(Tensor::from_slice(
            &(0..4 * d_model)
                .map(|index| (index + 1) as f32 * 0.05)
                .collect::<Vec<_>>(),
            &[4, d_model],
            &device,
        )?)?;
        let mut rng = StdRng::seed_from_u64(0);

        let out =
            decoder.forward_with_dropout(&mut graph, &device, x, memory, 0.0, false, &mut rng)?;
        assert_eq!(graph.nodes[out].data.shape(), &[seq_len, d_model]);

        graph.backward_with_grad(out, Tensor::ones(&[seq_len, d_model], DType::F32, &device)?)?;
        for (name, parameter) in [
            ("self-attention", decoder.self_attn.w_q[0]),
            ("cross-attention", decoder.cross_attn.w_k[0]),
            ("feed-forward", decoder.w_1),
        ] {
            assert!(
                graph.nodes[parameter]
                    .grad
                    .to_vec::<f32>()
                    .iter()
                    .any(|value| value.abs() > 1e-10),
                "{name} received no gradient"
            );
        }
        Ok(())
    }

    #[test]
    fn test_encoder_forward_shape() -> Result<()> {
        let (device, mut graph) = setup();
        let d_model = 8;
        let d_ff = 32;
        let n_heads = 2;
        let seq_len = 4;

        let encoder = Encoder::new(&mut graph, &device, d_model, d_ff, n_heads)?;
        let input = graph.variable(Tensor::zeros(&[seq_len, d_model], DType::F32, &device)?)?;
        let out = encoder.forward(&mut graph, &device, input)?;

        assert_eq!(graph.nodes[out].data.shape(), &[seq_len, d_model]);

        Ok(())
    }

    #[test]
    fn test_encoder_backward_grads() -> Result<()> {
        let (device, mut graph) = setup();
        let d_model = 8;
        let d_ff = 32;
        let n_heads = 2;
        let seq_len = 3;

        let encoder = Encoder::new(&mut graph, &device, d_model, d_ff, n_heads)?;
        let input_data: Vec<f32> = (0..(seq_len * d_model))
            .map(|i| (i + 1) as f32 * 0.1)
            .collect();
        let input = graph.variable(Tensor::from_slice(
            &input_data,
            &[seq_len, d_model],
            &device,
        )?)?;
        let out = encoder.forward(&mut graph, &device, input)?;

        let target_data: Vec<f32> = (0..(seq_len * d_model))
            .map(|i| (i + 1) as f32 * 0.1)
            .collect();
        let target = graph.variable(Tensor::from_slice(
            &target_data,
            &[seq_len, d_model],
            &device,
        )?)?;
        let loss = graph.mul(out, target)?;

        graph.backward_with_grad(
            loss,
            Tensor::ones(&[seq_len, d_model], DType::F32, &device)?,
        )?;

        let params = [
            ("w_v_0", encoder.attn.w_v[0]),
            ("w_o", encoder.attn.w_o),
            ("b_o", encoder.attn.b_o),
            ("w_1", encoder.w_1),
            ("gamma_1", encoder.gamma_1),
        ];
        for (name, param) in params {
            let grad = &graph.nodes[param].grad;
            assert!(
                grad.to_vec::<f32>().iter().any(|&g| g.abs() > 1e-8),
                "No grad for {}",
                name
            );
        }

        assert_eq!(
            graph.nodes[encoder.attn.b_q[0]].grad.shape(),
            &[1, d_model / n_heads]
        );

        Ok(())
    }

    #[test]
    fn test_layer_norm_output_normalized() -> Result<()> {
        let (device, mut graph) = setup();

        let x = graph.variable(Tensor::from_slice(
            &[1.0_f32, 2.0, 3.0, 4.0],
            &[1, 4],
            &device,
        )?)?;
        let gamma = graph.variable(Tensor::ones(&[1, 4], DType::F32, &device)?)?;
        let beta = graph.variable(Tensor::zeros(&[1, 4], DType::F32, &device)?)?;

        let out = graph.layer_norm(x, gamma, beta, LAYER_NORM_EPS)?;

        let out_data = graph.nodes[out].data.to_vec::<f32>();
        // Mean should be ~0
        let mean: f32 = out_data.iter().sum::<f32>() / out_data.len() as f32;
        assert!(mean.abs() < 1e-5);

        // Std should be ~1
        let var: f32 =
            out_data.iter().map(|v| (v - mean).powi(2)).sum::<f32>() / out_data.len() as f32;
        assert!((var.sqrt() - 1.0).abs() < 1e-5);

        Ok(())
    }
}
