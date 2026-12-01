//! BERT encoder building blocks backed by the local autograd graph.
//!
//! This module implements the reusable components used by the BERT examples,
//! operating on sequence-major tensors with shape `[sequence_length, model_dimension]`.
//! The implementation features:
//!
//! - Learned token embeddings
//! - Multi-head self-attention with a configurable number of heads
//! - Encoder block with bidirectional self-attention and feed-forward networks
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

    /// Applies multi-head self-attention with optional dropout on the attention
    /// probabilities.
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
        let scale = 1.0 / (self.d_head as f32).sqrt();
        let scale_node = graph.variable(Tensor::from_slice(&[scale], &[1], device)?)?;

        let mut heads = Vec::with_capacity(self.n_heads);
        for head in 0..self.n_heads {
            let q = linear(graph, query, self.w_q[head], self.b_q[head])?;
            let k = linear(graph, query, self.w_k[head], self.b_k[head])?;
            let v = linear(graph, query, self.w_v[head], self.b_v[head])?;

            let k_t = graph.transpose(k)?;
            let raw_scores = graph.matmul(q, k_t)?;
            let scaled_scores = graph.mul(raw_scores, scale_node)?;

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
