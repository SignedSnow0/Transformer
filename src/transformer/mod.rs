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
use numr::ops::GemmEpilogueOps;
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
/// Query, key, and value projections are stored as unified `[d_model, d_model]`
/// matrices, reshaped to `[n_heads, seq_len, d_head]` so all heads compute
/// scaled dot-product attention in a single batched pass, and then reshaped
/// back to `[seq_len, d_model]` before the output projection `w_o`.
///
/// # Parameters
///
/// - Query/key/value projections: `w_q`, `b_q`, `w_k`, `b_k`, `w_v`, `b_v`
/// - Output projection: `w_o`, `b_o`
pub struct MultiHeadAttention {
    pub n_heads: usize,
    pub d_head: usize,
    pub w_q: autograd::NodeId,
    pub b_q: autograd::NodeId,
    pub w_k: autograd::NodeId,
    pub b_k: autograd::NodeId,
    pub w_v: autograd::NodeId,
    pub b_v: autograd::NodeId,
    pub w_o: autograd::NodeId,
    pub b_o: autograd::NodeId,
}

/// Cached key/value tensors for a single decoder layer during autoregressive decoding.
pub struct DecoderKvCache<R: Runtime> {
    /// Cached decoder self-attention keys with shape `[n_heads, past_len, d_head]`.
    pub self_k: Option<Tensor<R>>,
    /// Cached decoder self-attention values with shape `[n_heads, past_len, d_head]`.
    pub self_v: Option<Tensor<R>>,
    /// Precomputed encoder cross-attention keys with shape `[n_heads, src_len, d_head]`.
    pub cross_k: Tensor<R>,
    /// Precomputed encoder cross-attention values with shape `[n_heads, src_len, d_head]`.
    pub cross_v: Tensor<R>,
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
        R::Client: TensorOps<R> + CompareOps<R> + ScalarOps<R> + IndexingOps<R> + GemmEpilogueOps<R>,
    {
        if n_heads == 0 || !d_model.is_multiple_of(n_heads) {
            return Err(Error::InvalidArgument {
                arg: "n_heads",
                reason: format!("must be greater than zero and divide d_model ({d_model})"),
            });
        }
        let d_head = d_model / n_heads;

        let w_q = graph.variable(Tensor::from_slice(
            &kaiming_init(d_model * d_model, d_model),
            &[d_model, d_model],
            device,
        )?)?;
        let b_q = graph.variable(Tensor::zeros(&[1, d_model], DType::F32, device)?)?;

        let w_k = graph.variable(Tensor::from_slice(
            &kaiming_init(d_model * d_model, d_model),
            &[d_model, d_model],
            device,
        )?)?;
        let b_k = graph.variable(Tensor::zeros(&[1, d_model], DType::F32, device)?)?;

        let w_v = graph.variable(Tensor::from_slice(
            &kaiming_init(d_model * d_model, d_model),
            &[d_model, d_model],
            device,
        )?)?;
        let b_v = graph.variable(Tensor::zeros(&[1, d_model], DType::F32, device)?)?;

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
        R::Client: TensorOps<R> + CompareOps<R> + ScalarOps<R> + IndexingOps<R> + GemmEpilogueOps<R>,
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
    #[allow(dead_code)]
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
        R::Client: TensorOps<R> + CompareOps<R> + ScalarOps<R> + IndexingOps<R> + GemmEpilogueOps<R>,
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
    #[allow(dead_code)]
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
        R::Client: TensorOps<R> + CompareOps<R> + ScalarOps<R> + IndexingOps<R> + GemmEpilogueOps<R>,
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
    #[allow(dead_code)]
    #[allow(clippy::too_many_arguments)]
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
        R::Client: TensorOps<R> + CompareOps<R> + ScalarOps<R> + IndexingOps<R> + GemmEpilogueOps<R>,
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

    /// Applies multi-head attention with optional causal masking and optional
    /// additive attention mask (e.g. padding mask). Supports both 2-D
    /// `[seq_len, d_model]` and 3-D `[batch, seq_len, d_model]` inputs.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_attention_masked<R>(
        &self,
        graph: &mut autograd::Graph<R>,
        device: &R::Device,
        query: autograd::NodeId,
        memory: autograd::NodeId,
        causal: bool,
        attention_mask: Option<&Tensor<R>>,
        dropout_probability: f32,
        training: bool,
        rng: &mut impl RngExt,
    ) -> Result<autograd::NodeId>
    where
        R: Runtime<DType = DType>,
        R::Client: TensorOps<R> + CompareOps<R> + ScalarOps<R> + IndexingOps<R> + GemmEpilogueOps<R>,
    {
        let query_shape = graph.nodes[query].data.shape().to_vec();
        let memory_shape = graph.nodes[memory].data.shape().to_vec();
        let d_model = graph.nodes[self.w_o].data.shape()[0];

        let rank = query_shape.len();
        if (rank != 2 && rank != 3) || memory_shape.len() != rank {
            return invalid_attention("attention inputs must be 2-D or 3-D with matching rank");
        }
        let batched = rank == 3;
        let (batch_size, query_len, memory_len) = if batched {
            if query_shape[0] != memory_shape[0] {
                return invalid_attention("query and memory batch sizes must match");
            }
            if query_shape[2] != d_model || memory_shape[2] != d_model {
                return invalid_attention(format!(
                    "attention inputs must have width d_model ({d_model}), got query {:?} and memory {:?}",
                    query_shape, memory_shape
                ));
            }
            (query_shape[0], query_shape[1], memory_shape[1])
        } else {
            if query_shape[1] != d_model || memory_shape[1] != d_model {
                return invalid_attention(format!(
                    "attention inputs must have width d_model ({d_model}), got query {:?} and memory {:?}",
                    query_shape, memory_shape
                ));
            }
            (1, query_shape[0], memory_shape[0])
        };
        if causal && query_len != memory_len {
            return invalid_attention(format!(
                "causal attention requires equal query and key lengths, got {} and {}",
                query_len, memory_len
            ));
        }

        let scale = 1.0_f64 / (self.d_head as f64).sqrt();
        let q = graph.linear(query, self.w_q, self.b_q)?;
        let k = graph.linear(memory, self.w_k, self.b_k)?;
        let v = graph.linear(memory, self.w_v, self.b_v)?;

        let (q_heads, k_heads, v_heads) = if batched {
            let q = graph.reshape(q, &[batch_size, query_len, self.n_heads, self.d_head])?;
            let q = graph.transpose_dims(q, 1, 2)?;
            let k = graph.reshape(k, &[batch_size, memory_len, self.n_heads, self.d_head])?;
            let k = graph.transpose_dims(k, 1, 2)?;
            let v = graph.reshape(v, &[batch_size, memory_len, self.n_heads, self.d_head])?;
            let v = graph.transpose_dims(v, 1, 2)?;
            (q, k, v)
        } else {
            let q = graph.reshape(q, &[query_len, self.n_heads, self.d_head])?;
            let q = graph.transpose_dims(q, 0, 1)?;
            let k = graph.reshape(k, &[memory_len, self.n_heads, self.d_head])?;
            let k = graph.transpose_dims(k, 0, 1)?;
            let v = graph.reshape(v, &[memory_len, self.n_heads, self.d_head])?;
            let v = graph.transpose_dims(v, 0, 1)?;
            (q, k, v)
        };

        let raw_scores = graph.matmul_transpose_b(q_heads, k_heads)?;
        let mut scaled_scores = graph.mul_scalar(raw_scores, scale)?;
        if causal {
            let mask = graph.causal_mask_tensor(device, query_len, batched)?;
            scaled_scores = graph.add_const(scaled_scores, &mask)?;
        }
        if let Some(pad_mask) = attention_mask {
            scaled_scores = graph.add_const(scaled_scores, pad_mask)?;
        }

        let attn_probs = graph.softmax(scaled_scores)?;
        let attn_probs = if training {
            graph.dropout(attn_probs, dropout_probability, rng)?
        } else {
            attn_probs
        };

        let context = graph.matmul(attn_probs, v_heads)?;
        let merged = if batched {
            let context = graph.transpose_dims(context, 1, 2)?;
            graph.reshape(context, &[batch_size, query_len, d_model])?
        } else {
            let context = graph.transpose_dims(context, 0, 1)?;
            graph.reshape(context, &[query_len, d_model])?
        };
        graph.linear(merged, self.w_o, self.b_o)
    }

    #[allow(dead_code)]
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
        R::Client: TensorOps<R> + CompareOps<R> + ScalarOps<R> + IndexingOps<R> + GemmEpilogueOps<R>,
    {
        self.forward_attention_masked(
            graph,
            device,
            query,
            memory,
            causal,
            None,
            dropout_probability,
            training,
            rng,
        )
    }

    /// Precomputes projected keys and values from a static tensor for KV-cached
    /// inference: `[n_heads, seq_len, d_head]` for 2-D input or
    /// `[batch, n_heads, seq_len, d_head]` for 3-D input.
    pub fn project_kv_heads<R>(
        &self,
        graph: &autograd::Graph<R>,
        memory: &Tensor<R>,
    ) -> Result<(Tensor<R>, Tensor<R>)>
    where
        R: Runtime<DType = DType>,
        R::Client: TensorOps<R> + CompareOps<R> + ScalarOps<R> + IndexingOps<R> + GemmEpilogueOps<R>,
    {
        let shape = memory.shape();
        let d_model = self.n_heads * self.d_head;
        let k = linear_tensor(
            memory,
            &graph.nodes[self.w_k].data,
            &graph.nodes[self.b_k].data,
        )?;
        let v = linear_tensor(
            memory,
            &graph.nodes[self.w_v].data,
            &graph.nodes[self.b_v].data,
        )?;

        if shape.len() == 3 {
            let (batch, seq_len) = (shape[0], shape[1]);
            let k_heads = k
                .reshape(&[batch, seq_len, self.n_heads, self.d_head])?
                .transpose(1, 2)?
                .contiguous()?;
            let v_heads = v
                .reshape(&[batch, seq_len, self.n_heads, self.d_head])?
                .transpose(1, 2)?
                .contiguous()?;
            Ok((k_heads, v_heads))
        } else {
            let seq_len = shape[0];
            debug_assert_eq!(shape[1], d_model);
            let k_heads = k
                .reshape(&[seq_len, self.n_heads, self.d_head])?
                .transpose(0, 1)?
                .contiguous()?;
            let v_heads = v
                .reshape(&[seq_len, self.n_heads, self.d_head])?
                .transpose(0, 1)?
                .contiguous()?;
            Ok((k_heads, v_heads))
        }
    }

    /// Runs a single-token inference step of multi-head attention against
    /// precomputed keys and values without adding nodes to the autograd graph.
    /// Supports both 2-D (`[1, d_model]`) and 3-D (`[batch, 1, d_model]`) queries.
    pub fn forward_step_with_kv<R>(
        &self,
        graph: &autograd::Graph<R>,
        query: &Tensor<R>,
        k_heads: &Tensor<R>,
        v_heads: &Tensor<R>,
        attention_mask: Option<&Tensor<R>>,
    ) -> Result<Tensor<R>>
    where
        R: Runtime<DType = DType>,
        R::Client: TensorOps<R> + CompareOps<R> + ScalarOps<R> + IndexingOps<R> + GemmEpilogueOps<R>,
    {
        let shape = query.shape();
        let d_model = self.n_heads * self.d_head;
        let scale = 1.0_f64 / (self.d_head as f64).sqrt();
        let q = linear_tensor(
            query,
            &graph.nodes[self.w_q].data,
            &graph.nodes[self.b_q].data,
        )?;

        if shape.len() == 3 {
            let (batch, query_len) = (shape[0], shape[1]);
            let q_heads = q
                .reshape(&[batch, query_len, self.n_heads, self.d_head])?
                .transpose(1, 2)?
                .contiguous()?;
            let k_t = k_heads.transpose(2, 3)?.contiguous()?;
            let mut scores = q_heads.matmul(&k_t)?.mul_scalar(scale)?;
            if let Some(mask) = attention_mask {
                scores = scores.add(mask)?;
            }
            let attn_probs = scores.softmax(-1)?;
            let context = attn_probs
                .matmul(v_heads)?
                .transpose(1, 2)?
                .contiguous()?
                .reshape(&[batch, query_len, d_model])?;
            linear_tensor(
                &context,
                &graph.nodes[self.w_o].data,
                &graph.nodes[self.b_o].data,
            )
        } else {
            let query_len = shape[0];
            let q_heads = q
                .reshape(&[query_len, self.n_heads, self.d_head])?
                .transpose(0, 1)?
                .contiguous()?;
            let k_t = k_heads.transpose(1, 2)?.contiguous()?;
            let mut scores = q_heads.matmul(&k_t)?.mul_scalar(scale)?;
            if let Some(mask) = attention_mask {
                scores = scores.add(mask)?;
            }
            let attn_probs = scores.softmax(-1)?;
            let context = attn_probs
                .matmul(v_heads)?
                .transpose(0, 1)?
                .contiguous()?
                .reshape(&[query_len, d_model])?;
            linear_tensor(
                &context,
                &graph.nodes[self.w_o].data,
                &graph.nodes[self.b_o].data,
            )
        }
    }

    /// Returns the node IDs of every trainable parameter in this layer.
    pub fn parameters(&self) -> Vec<autograd::NodeId> {
        vec![
            self.w_q, self.b_q, self.w_k, self.b_k, self.w_v, self.b_v, self.w_o, self.b_o,
        ]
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
        R::Client: TensorOps<R> + CompareOps<R> + ScalarOps<R> + IndexingOps<R> + GemmEpilogueOps<R>,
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
        R::Client: TensorOps<R> + CompareOps<R> + ScalarOps<R> + IndexingOps<R> + GemmEpilogueOps<R>,
    {
        let mut unused_rng = StdRng::seed_from_u64(0);
        self.forward_with_dropout(graph, device, x, 0.0, false, &mut unused_rng)
    }

    /// Forward pass with optional attention mask and dropout. Supports both
    /// 2-D `[seq_len, d_model]` and 3-D `[batch, seq_len, d_model]` inputs.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_masked_with_dropout<R>(
        &self,
        graph: &mut autograd::Graph<R>,
        device: &R::Device,
        x: autograd::NodeId,
        attention_mask: Option<&Tensor<R>>,
        dropout_probability: f32,
        training: bool,
        rng: &mut impl RngExt,
    ) -> Result<autograd::NodeId>
    where
        R: Runtime<DType = DType>,
        R::Client: TensorOps<R> + CompareOps<R> + ScalarOps<R> + IndexingOps<R> + GemmEpilogueOps<R>,
    {
        let attn_out = self.attn.forward_attention_masked(
            graph,
            device,
            x,
            x,
            false,
            attention_mask,
            dropout_probability,
            training,
            rng,
        )?;
        let attn_out = if training {
            graph.dropout(attn_out, dropout_probability, rng)?
        } else {
            attn_out
        };
        let x_1 = graph.fused_add_layer_norm(
            x,
            attn_out,
            self.gamma_1,
            self.beta_1,
            LAYER_NORM_EPS,
        )?;

        let ffn_activated = graph.linear_gelu(x_1, self.w_1, self.b_1)?;
        let ffn_out = graph.linear(ffn_activated, self.w_2, self.b_2)?;
        let ffn_out = if training {
            graph.dropout(ffn_out, dropout_probability, rng)?
        } else {
            ffn_out
        };
        graph.fused_add_layer_norm(x_1, ffn_out, self.gamma_2, self.beta_2, LAYER_NORM_EPS)
    }

    /// Forward pass with optional dropout on attention weights and residual
    /// branches.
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
        R::Client: TensorOps<R> + CompareOps<R> + ScalarOps<R> + IndexingOps<R> + GemmEpilogueOps<R>,
    {
        self.forward_masked_with_dropout(
            graph,
            device,
            x,
            None,
            dropout_probability,
            training,
            rng,
        )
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
        R::Client: TensorOps<R> + CompareOps<R> + ScalarOps<R> + IndexingOps<R> + GemmEpilogueOps<R>,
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

    /// Applies one decoder layer with optional source padding mask for
    /// cross-attention. Supports 2-D `[T, D]` and 3-D `[B, T, D]` inputs.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_masked_with_dropout<R>(
        &self,
        graph: &mut autograd::Graph<R>,
        device: &R::Device,
        x: autograd::NodeId,
        memory: autograd::NodeId,
        memory_mask: Option<&Tensor<R>>,
        dropout_probability: f32,
        training: bool,
        rng: &mut impl RngExt,
    ) -> Result<autograd::NodeId>
    where
        R: Runtime<DType = DType>,
        R::Client: TensorOps<R> + CompareOps<R> + ScalarOps<R> + IndexingOps<R> + GemmEpilogueOps<R>,
    {
        let self_out = self.self_attn.forward_attention_masked(
            graph,
            device,
            x,
            x,
            true,
            None,
            dropout_probability,
            training,
            rng,
        )?;
        let self_out = if training {
            graph.dropout(self_out, dropout_probability, rng)?
        } else {
            self_out
        };
        let x_1 = graph.fused_add_layer_norm(
            x,
            self_out,
            self.gamma_1,
            self.beta_1,
            LAYER_NORM_EPS,
        )?;

        let cross_out = self.cross_attn.forward_attention_masked(
            graph,
            device,
            x_1,
            memory,
            false,
            memory_mask,
            dropout_probability,
            training,
            rng,
        )?;
        let cross_out = if training {
            graph.dropout(cross_out, dropout_probability, rng)?
        } else {
            cross_out
        };
        let x_2 = graph.fused_add_layer_norm(
            x_1,
            cross_out,
            self.gamma_2,
            self.beta_2,
            LAYER_NORM_EPS,
        )?;

        let ffn_activated = graph.linear_gelu(x_2, self.w_1, self.b_1)?;
        let ffn_out = graph.linear(ffn_activated, self.w_2, self.b_2)?;
        let ffn_out = if training {
            graph.dropout(ffn_out, dropout_probability, rng)?
        } else {
            ffn_out
        };
        graph.fused_add_layer_norm(x_2, ffn_out, self.gamma_3, self.beta_3, LAYER_NORM_EPS)
    }

    /// Applies one decoder layer.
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
        R::Client: TensorOps<R> + CompareOps<R> + ScalarOps<R> + IndexingOps<R> + GemmEpilogueOps<R>,
    {
        self.forward_masked_with_dropout(
            graph,
            device,
            x,
            memory,
            None,
            dropout_probability,
            training,
            rng,
        )
    }

    /// Initializes a KV cache for this decoder layer by precomputing the static
    /// cross-attention keys and values from encoder `memory`.
    pub fn init_kv_cache<R>(
        &self,
        graph: &autograd::Graph<R>,
        memory: &Tensor<R>,
    ) -> Result<DecoderKvCache<R>>
    where
        R: Runtime<DType = DType>,
        R::Client: TensorOps<R> + CompareOps<R> + ScalarOps<R> + IndexingOps<R> + GemmEpilogueOps<R>,
    {
        let (cross_k, cross_v) = self.cross_attn.project_kv_heads(graph, memory)?;
        Ok(DecoderKvCache {
            self_k: None,
            self_v: None,
            cross_k,
            cross_v,
        })
    }

    /// Runs a single autoregressive inference step for one new token
    /// (`[1, d_model]` or `[batch, 1, d_model]`), updating `cache` in place
    /// without allocating autograd nodes.
    pub fn forward_step_cached<R>(
        &self,
        graph: &autograd::Graph<R>,
        x: &Tensor<R>,
        cache: &mut DecoderKvCache<R>,
        memory_mask: Option<&Tensor<R>>,
    ) -> Result<Tensor<R>>
    where
        R: Runtime<DType = DType>,
        R::Client: TensorOps<R> + CompareOps<R> + ScalarOps<R> + IndexingOps<R> + GemmEpilogueOps<R>,
    {
        let cat_dim: isize = if x.shape().len() == 3 { 2 } else { 1 };
        let (new_k, new_v) = self.self_attn.project_kv_heads(graph, x)?;
        let (all_k, all_v) = match (cache.self_k.take(), cache.self_v.take()) {
            (Some(past_k), Some(past_v)) => (
                Tensor::cat(&[&past_k, &new_k], cat_dim)?,
                Tensor::cat(&[&past_v, &new_v], cat_dim)?,
            ),
            _ => (new_k, new_v),
        };

        let self_out = self
            .self_attn
            .forward_step_with_kv(graph, x, &all_k, &all_v, None)?;
        cache.self_k = Some(all_k);
        cache.self_v = Some(all_v);

        let x_1 = fused_add_layer_norm_tensor(
            x,
            &self_out,
            &graph.nodes[self.gamma_1].data,
            &graph.nodes[self.beta_1].data,
            LAYER_NORM_EPS,
        )?;

        let cross_out = self.cross_attn.forward_step_with_kv(
            graph,
            &x_1,
            &cache.cross_k,
            &cache.cross_v,
            memory_mask,
        )?;
        let x_2 = fused_add_layer_norm_tensor(
            &x_1,
            &cross_out,
            &graph.nodes[self.gamma_2].data,
            &graph.nodes[self.beta_2].data,
            LAYER_NORM_EPS,
        )?;

        let ffn_activated = linear_gelu_tensor(
            &x_2,
            &graph.nodes[self.w_1].data,
            &graph.nodes[self.b_1].data,
        )?;
        let ffn_out = linear_tensor(
            &ffn_activated,
            &graph.nodes[self.w_2].data,
            &graph.nodes[self.b_2].data,
        )?;
        fused_add_layer_norm_tensor(
            &x_2,
            &ffn_out,
            &graph.nodes[self.gamma_3].data,
            &graph.nodes[self.beta_3].data,
            LAYER_NORM_EPS,
        )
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

/// Applies fused linear transformation: `output = input @ weight + bias`
pub(crate) fn linear<R>(
    graph: &mut autograd::Graph<R>,
    x: autograd::NodeId,
    w: autograd::NodeId,
    b: autograd::NodeId,
) -> Result<autograd::NodeId>
where
    R: Runtime<DType = DType>,
    R::Client: TensorOps<R> + CompareOps<R> + ScalarOps<R> + IndexingOps<R> + GemmEpilogueOps<R>,
{
    graph.linear(x, w, b)
}

/// Applies fused `x @ w + b` directly to tensors for graph-free inference.
pub(crate) fn linear_tensor<R>(x: &Tensor<R>, w: &Tensor<R>, b: &Tensor<R>) -> Result<Tensor<R>>
where
    R: Runtime<DType = DType>,
    R::Client: TensorOps<R> + CompareOps<R> + ScalarOps<R> + IndexingOps<R> + GemmEpilogueOps<R>,
{
    let x_shape = x.shape();
    let out_features = w.shape()[1];
    let b_1d = if b.shape() == [out_features] {
        b.clone()
    } else {
        b.reshape(&[out_features])?
    };
    let client = R::default_client(x.device());
    if x_shape.len() == 2 {
        client.matmul_bias(x, w, &b_1d)
    } else {
        let leading: usize = x_shape[..x_shape.len() - 1].iter().product();
        let in_features = *x_shape.last().expect("rank >= 2");
        let x_2d = if x.is_contiguous() {
            x.reshape(&[leading, in_features])?
        } else {
            x.contiguous()?.reshape(&[leading, in_features])?
        };
        let out_2d = client.matmul_bias(&x_2d, w, &b_1d)?;
        let mut out_shape = x_shape.to_vec();
        *out_shape.last_mut().expect("rank >= 2") = out_features;
        out_2d.reshape(&out_shape)
    }
}

/// Applies fused `gelu(x @ w + b)` directly to tensors for graph-free inference.
fn linear_gelu_tensor<R>(x: &Tensor<R>, w: &Tensor<R>, b: &Tensor<R>) -> Result<Tensor<R>>
where
    R: Runtime<DType = DType>,
    R::Client: TensorOps<R> + CompareOps<R> + ScalarOps<R> + IndexingOps<R> + GemmEpilogueOps<R>,
{
    let x_shape = x.shape();
    let out_features = w.shape()[1];
    let b_1d = if b.shape() == [out_features] {
        b.clone()
    } else {
        b.reshape(&[out_features])?
    };
    let client = R::default_client(x.device());
    if x_shape.len() == 2 {
        client.matmul_bias_activation(x, w, &b_1d, numr::ops::GemmActivation::GELU)
    } else {
        let leading: usize = x_shape[..x_shape.len() - 1].iter().product();
        let in_features = *x_shape.last().expect("rank >= 2");
        let x_2d = if x.is_contiguous() {
            x.reshape(&[leading, in_features])?
        } else {
            x.contiguous()?.reshape(&[leading, in_features])?
        };
        let out_2d =
            client.matmul_bias_activation(&x_2d, w, &b_1d, numr::ops::GemmActivation::GELU)?;
        let mut out_shape = x_shape.to_vec();
        *out_shape.last_mut().expect("rank >= 2") = out_features;
        out_2d.reshape(&out_shape)
    }
}

/// Applies fused `LayerNorm(x + residual, gamma, beta, eps)` directly to tensors.
pub(crate) fn fused_add_layer_norm_tensor<R>(
    x: &Tensor<R>,
    residual: &Tensor<R>,
    gamma: &Tensor<R>,
    beta: &Tensor<R>,
    eps: f32,
) -> Result<Tensor<R>>
where
    R: Runtime<DType = DType>,
    R::Client: TensorOps<R> + CompareOps<R> + ScalarOps<R> + IndexingOps<R>,
{
    let hidden = *x.shape().last().expect("rank >= 1");
    let g_1d = if gamma.shape() == [hidden] {
        gamma.clone()
    } else {
        gamma.reshape(&[hidden])?
    };
    let b_1d = if beta.shape() == [hidden] {
        beta.clone()
    } else {
        beta.reshape(&[hidden])?
    };
    let (out, _) =
        R::default_client(x.device()).fused_add_layer_norm(x, residual, &g_1d, &b_1d, eps)?;
    Ok(out)
}

fn invalid_attention<T>(reason: impl Into<String>) -> Result<T> {
    Err(Error::InvalidArgument {
        arg: "attention",
        reason: reason.into(),
    })
}

/// Generates zero-mean normal initialization values with the given standard
/// deviation using the Box-Muller transform, consuming both `cos` and `sin`
/// samples per pair.
pub(crate) fn normal_init(size: usize, std: f32) -> Vec<f32> {
    let mut guard = INIT_RNG
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    let rng = guard.get_or_insert_with(|| StdRng::seed_from_u64(DEFAULT_INIT_SEED));

    let mut values = Vec::with_capacity(size);
    while values.len() < size {
        // Clamp to avoid `ln(0)` if the RNG ever returns exactly zero.
        let u1: f32 = rng.random::<f32>().max(f32::MIN_POSITIVE);
        let u2: f32 = rng.random();
        let radius = (-2.0 * u1.ln()).sqrt() * std;
        let angle = 2.0 * std::f32::consts::PI * u2;
        values.push(radius * angle.cos());
        if values.len() < size {
            values.push(radius * angle.sin());
        }
    }
    values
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
            ("w_q", attn.w_q),
            ("b_q", attn.b_q),
            ("w_o", attn.w_o),
            ("b_o", attn.b_o),
        ];
        for (name, param) in params {
            let grad = graph.nodes[param]
                .grad
                .as_ref()
                .expect("parameter should have a gradient");
            assert!(
                grad.to_vec::<f32>().iter().any(|&g| g.abs() > 1e-8),
                "No grad for {}",
                name
            );
        }

        assert_eq!(
            graph.nodes[attn.b_q].grad.as_ref().unwrap().shape(),
            &[1, d_model]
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
            graph.nodes[attn.w_k]
                .grad
                .as_ref()
                .unwrap()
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
            ("self-attention", decoder.self_attn.w_q),
            ("cross-attention", decoder.cross_attn.w_k),
            ("feed-forward", decoder.w_1),
        ] {
            assert!(
                graph.nodes[parameter]
                    .grad
                    .as_ref()
                    .unwrap()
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
            ("w_v", encoder.attn.w_v),
            ("w_o", encoder.attn.w_o),
            ("b_o", encoder.attn.b_o),
            ("w_1", encoder.w_1),
            ("gamma_1", encoder.gamma_1),
        ];
        for (name, param) in params {
            let grad = graph.nodes[param].grad.as_ref().unwrap();
            assert!(
                grad.to_vec::<f32>().iter().any(|&g| g.abs() > 1e-8),
                "No grad for {}",
                name
            );
        }

        assert_eq!(
            graph.nodes[encoder.attn.b_q].grad.as_ref().unwrap().shape(),
            &[1, d_model]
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

    #[test]
    fn test_gradcheck_mha_encoder_and_decoder() -> Result<()> {
        use crate::autograd::gradcheck::{check_directional_grads, upstream_weights};

        let (device, mut graph) = setup();
        let d_model = 8;
        let d_ff = 16;
        let n_heads = 2;

        // 1. Batched Encoder with padding mask
        let encoder = Encoder::new(&mut graph, &device, d_model, d_ff, n_heads)?;
        let x_vals: Vec<f32> = (0..2 * 3 * d_model)
            .map(|i| ((i * 5 + 1) % 11) as f32 * 0.12 - 0.6)
            .collect();
        let x = graph.variable(Tensor::from_slice(&x_vals, &[2, 3, d_model], &device)?)?;
        let base_len = graph.nodes.len();
        let mask = Tensor::from_slice(&[0.0_f32, 0.0, -1e9, 0.0, 0.0, 0.0], &[2, 1, 1, 3], &device)?;
        let weights = upstream_weights(2 * 3 * d_model);
        let seed = Tensor::from_slice(&weights, &[2, 3, d_model], &device)?;

        let mut rng = StdRng::seed_from_u64(0);
        let out = encoder.forward_masked_with_dropout(
            &mut graph,
            &device,
            x,
            Some(&mask),
            0.0,
            false,
            &mut rng,
        )?;
        graph.backward_with_grad(out, seed)?;
        graph.truncate(base_len);

        let mut params = encoder.parameters();
        params.push(x);
        check_directional_grads(
            &mut graph,
            &device,
            &params,
            |g| {
                let mut r = StdRng::seed_from_u64(0);
                let y = g.no_grad(|g| {
                    encoder.forward_masked_with_dropout(g, &device, x, Some(&mask), 0.0, false, &mut r)
                })?;
                let vals = g.nodes[y].data.to_vec::<f32>();
                g.truncate(base_len);
                Ok(vals
                    .iter()
                    .zip(&weights)
                    .map(|(&v, &w)| f64::from(v) * f64::from(w))
                    .sum())
            },
            17,
            5,
            2e-3,
            5e-3,
            3e-2,
            "batched_encoder",
        )?;

        // 2. Batched Decoder with causal self-attention and padded cross-attention
        let mut graph = Graph::<numr::runtime::cpu::CpuRuntime>::new();
        let decoder = Decoder::new(&mut graph, &device, d_model, d_ff, n_heads)?;
        let dec_x = graph.variable(Tensor::from_slice(&x_vals, &[2, 3, d_model], &device)?)?;
        let mem_vals: Vec<f32> = (0..2 * 4 * d_model)
            .map(|i| ((i * 3 + 2) % 9) as f32 * 0.14 - 0.55)
            .collect();
        let memory = graph.variable(Tensor::from_slice(&mem_vals, &[2, 4, d_model], &device)?)?;
        let dec_base = graph.nodes.len();
        let mem_mask = Tensor::from_slice(
            &[0.0_f32, 0.0, 0.0, -1e9, 0.0, 0.0, -1e9, -1e9],
            &[2, 1, 1, 4],
            &device,
        )?;
        let dec_out = decoder.forward_masked_with_dropout(
            &mut graph,
            &device,
            dec_x,
            memory,
            Some(&mem_mask),
            0.0,
            false,
            &mut rng,
        )?;
        let dec_seed = Tensor::from_slice(&weights, &[2, 3, d_model], &device)?;
        graph.backward_with_grad(dec_out, dec_seed)?;
        graph.truncate(dec_base);

        let mut dec_params = decoder.parameters();
        dec_params.push(dec_x);
        dec_params.push(memory);
        check_directional_grads(
            &mut graph,
            &device,
            &dec_params,
            |g| {
                let mut r = StdRng::seed_from_u64(0);
                let y = g.no_grad(|g| {
                    decoder.forward_masked_with_dropout(
                        g,
                        &device,
                        dec_x,
                        memory,
                        Some(&mem_mask),
                        0.0,
                        false,
                        &mut r,
                    )
                })?;
                let vals = g.nodes[y].data.to_vec::<f32>();
                g.truncate(dec_base);
                Ok(vals
                    .iter()
                    .zip(&weights)
                    .map(|(&v, &w)| f64::from(v) * f64::from(w))
                    .sum())
            },
            29,
            5,
            2e-3,
            5e-3,
            3e-2,
            "batched_decoder",
        )?;

        Ok(())
    }
}
