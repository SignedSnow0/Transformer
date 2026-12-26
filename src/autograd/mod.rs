//! A small reverse-mode automatic differentiation engine for computational graphs.
//!
//! [`Graph`] stores intermediate tensors and the [`Operation`] that produced
//! them. [`Graph::backward_with_grad`] walks those nodes in reverse order and
//! accumulates gradients lazily in [`Node::grad`]. Fused backend kernels from
//! `numr` (`matmul_bias`, `matmul_bias_activation`, `fused_add_layer_norm`,
//! `layer_norm`, `gelu`, `softmax_bwd`) are used to minimize kernel launches on
//! both CPU and WebGPU.
use numr::ops::{GemmActivation, GemmEpilogueOps, ScatterReduceOp};
use numr::prelude::*;
use numr::runtime::cpu::CpuRuntime;
use rand::RngExt;

/// Reference to a node in a [`Graph`].
///
/// Node IDs are returned by builder methods and should not be constructed manually.
pub type NodeId = usize;

/// Operation produced by a graph node.
///
/// Each variant stores the input node IDs and any cached forward intermediates
/// needed to apply its derivative during reverse-mode differentiation.
#[derive(Debug, Clone)]
pub enum Operation<R: Runtime = CpuRuntime> {
    /// Element-wise addition: `x_i = a_i + b_i`.
    Sum(NodeId, NodeId),
    /// Addition of a constant tensor (e.g. causal or padding mask) with no gradient.
    AddConst(NodeId),
    /// Element-wise multiplication: `x_i = a_i * b_i`.
    #[allow(dead_code)]
    Mul(NodeId, NodeId),
    /// Element-wise multiplication by a constant scalar.
    MulScalar(NodeId, f64),
    /// Matrix multiplication over the last two dimensions: `x = a @ b`.
    MatMul(NodeId, NodeId),
    /// Matrix multiplication with transposed RHS: `x = a @ b^T`.
    MatMulTransposeB(NodeId, NodeId),
    /// Fused linear layer: `x @ w + b` via `matmul_bias`.
    Linear(NodeId, NodeId, NodeId),
    /// Fused linear + GELU layer: `gelu(x @ w + b)` via `matmul_bias_activation`.
    LinearGelu(NodeId, NodeId, NodeId),
    /// Softmax over the final tensor dimension.
    SoftMax(NodeId),
    /// GELU activation using the tanh approximation.
    #[allow(dead_code)]
    Gelu(NodeId),
    /// Inverted dropout storing the scaled mask tensor directly.
    Dropout(NodeId, Tensor<R>),
    /// Row gather / embedding lookup storing the 1-D `i64` index tensor and
    /// leading index shape (e.g. `[T]` or `[B, T]`).
    EmbeddingLookup(NodeId, Tensor<R>, Vec<usize>),
    /// Dimension swap between `dim0` and `dim1`.
    Transpose(NodeId, usize, usize),
    /// Shape change preserving element order, storing the input shape.
    Reshape(NodeId, Vec<usize>),
    /// Contiguous slice along `dim` starting at `offset` with length `len`.
    Narrow(NodeId, usize, usize, usize),
    /// Layer normalization backed by `numr`'s fused normalization kernel.
    LayerNorm(NodeId, NodeId, NodeId, f32),
    /// Fused residual add + LayerNorm, caching `pre_norm = x + residual`.
    FusedAddLayerNorm(NodeId, NodeId, NodeId, NodeId, f32, Tensor<R>),
    /// Concatenation of multiple inputs along a dimension.
    #[allow(dead_code)]
    Concat(Vec<NodeId>, usize),
}

/// A single computational step in a graph.
#[derive(Debug, Clone)]
pub struct Node<R: Runtime = CpuRuntime> {
    /// Tensor produced by the forward pass.
    pub data: Tensor<R>,
    /// Gradient accumulated lazily during the backward pass, or `None` if zero / uncomputed.
    pub grad: Option<Tensor<R>>,
    /// Operation that produced `data`, or `None` for an input variable or under `no_grad`.
    pub op: Option<Operation<R>>,
}

/// Computational graph used for forward evaluation and reverse-mode autodiff.
///
/// The runtime defaults to the CPU so unit tests and small examples can run
/// without a GPU; applications choose another backend by spelling the type,
/// for example `Graph<WgpuRuntime>`.
pub struct Graph<R: Runtime = CpuRuntime> {
    /// Nodes in insertion order, addressable by [`NodeId`].
    pub nodes: Vec<Node<R>>,
    /// Whether forward operations record backward metadata.
    grad_enabled: bool,
    /// Cached device-resident `0..N` `i64` position indices reused across steps.
    cached_positions: Option<Tensor<R>>,
    /// Cached device-resident `[1, N, N]` additive causal mask reused across steps.
    cached_causal_mask: Option<Tensor<R>>,
}

impl<R: Runtime> Default for Graph<R> {
    fn default() -> Self {
        Self::new()
    }
}

impl<R: Runtime> Graph<R> {
    /// Creates an empty computational graph with gradient tracking enabled.
    pub fn new() -> Self {
        Graph {
            nodes: Vec::new(),
            grad_enabled: true,
            cached_positions: None,
            cached_causal_mask: None,
        }
    }

    /// Runs `f` with operation recording disabled so inference/evaluation passes
    /// do not retain backward intermediates.
    pub fn no_grad<T>(&mut self, f: impl FnOnce(&mut Self) -> Result<T>) -> Result<T> {
        let previous = self.grad_enabled;
        self.grad_enabled = false;
        let result = f(self);
        self.grad_enabled = previous;
        result
    }

    fn push_node(&mut self, data: Tensor<R>, op: Option<Operation<R>>) -> NodeId {
        let recorded_op = if self.grad_enabled { op } else { None };
        self.nodes.push(Node {
            data,
            grad: None,
            op: recorded_op,
        });
        self.nodes.len() - 1
    }
}

impl<R> Graph<R>
where
    R: Runtime<DType = DType>,
    R::Client: TensorOps<R> + CompareOps<R> + ScalarOps<R> + IndexingOps<R> + GemmEpilogueOps<R>,
{
    /// Returns a cached device-resident `i64` tensor `[0, 1, ..., len - 1]`.
    pub fn positions_tensor(&mut self, device: &R::Device, len: usize) -> Result<Tensor<R>> {
        let need_rebuild = match &self.cached_positions {
            Some(cached) => cached.shape()[0] < len,
            None => true,
        };
        if need_rebuild {
            let cap = len.max(16);
            let vals: Vec<i64> = (0..cap as i64).collect();
            self.cached_positions = Some(Tensor::from_slice(&vals, &[cap], device)?);
        }
        let cached = self.cached_positions.as_ref().expect("positions cached");
        if cached.shape()[0] == len {
            Ok(cached.clone())
        } else {
            cached.narrow(0, 0, len)?.contiguous()
        }
    }

    /// Returns a cached additive lower-triangular causal mask on device:
    /// shape `[1, len, len]` when `batched == false`, or `[1, 1, len, len]` when
    /// `batched == true`.
    pub fn causal_mask_tensor(
        &mut self,
        device: &R::Device,
        len: usize,
        batched: bool,
    ) -> Result<Tensor<R>> {
        let need_rebuild = match &self.cached_causal_mask {
            Some(cached) => cached.shape()[1] < len,
            None => true,
        };
        if need_rebuild {
            let cap = len.max(16);
            let mut values = vec![0.0_f32; cap * cap];
            for row in 0..cap {
                for column in (row + 1)..cap {
                    values[row * cap + column] = -1e9;
                }
            }
            self.cached_causal_mask = Some(Tensor::from_slice(&values, &[1, cap, cap], device)?);
        }
        let cached = self.cached_causal_mask.as_ref().expect("causal mask cached");
        let mask_3d = if cached.shape()[1] == len {
            cached.clone()
        } else {
            cached.narrow(1, 0, len)?.narrow(2, 0, len)?.contiguous()?
        };
        if batched {
            mask_3d.reshape(&[1, 1, len, len])
        } else {
            Ok(mask_3d)
        }
    }

    /// Adds a leaf tensor to the graph.
    pub fn variable(&mut self, data: Tensor<R>) -> Result<NodeId> {
        self.nodes.push(Node {
            data,
            grad: None,
            op: None,
        });
        Ok(self.nodes.len() - 1)
    }

    /// Adds two graph nodes element-wise and records the addition operation.
    pub fn sum(&mut self, a: NodeId, b: NodeId) -> Result<NodeId> {
        let data = self.nodes[a].data.add(&self.nodes[b].data)?;
        Ok(self.push_node(data, Some(Operation::Sum(a, b))))
    }

    /// Adds a non-trainable constant tensor (such as a causal or padding mask)
    /// to `a`. Backward passes gradients straight through to `a` without
    /// allocating or reducing a gradient for the constant.
    pub fn add_const(&mut self, a: NodeId, constant: &Tensor<R>) -> Result<NodeId> {
        let data = self.nodes[a].data.add(constant)?;
        Ok(self.push_node(data, Some(Operation::AddConst(a))))
    }

    /// Multiplies two graph nodes element-wise and records the operation.
    #[allow(dead_code)]
    pub fn mul(&mut self, a: NodeId, b: NodeId) -> Result<NodeId> {
        let data = self.nodes[a].data.mul(&self.nodes[b].data)?;
        Ok(self.push_node(data, Some(Operation::Mul(a, b))))
    }

    /// Scales a graph node by a constant scalar without allocating a scalar tensor.
    pub fn mul_scalar(&mut self, a: NodeId, scale: f64) -> Result<NodeId> {
        let data = self.nodes[a].data.mul_scalar(scale)?;
        Ok(self.push_node(data, Some(Operation::MulScalar(a, scale))))
    }

    /// Multiplies two graph nodes as matrices over their last two dimensions.
    pub fn matmul(&mut self, a: NodeId, b: NodeId) -> Result<NodeId> {
        let data = self.nodes[a].data.matmul(&self.nodes[b].data)?;
        Ok(self.push_node(data, Some(Operation::MatMul(a, b))))
    }

    /// Computes `a @ b^T` over the last two dimensions without requiring a
    /// separate transposed parameter node in the graph.
    pub fn matmul_transpose_b(&mut self, a: NodeId, b: NodeId) -> Result<NodeId> {
        let b_data = &self.nodes[b].data;
        let rank_b = b_data.shape().len();
        if rank_b < 2 {
            return Err(Error::InvalidArgument {
                arg: "b",
                reason: format!("expected rank >= 2, got shape {:?}", b_data.shape()),
            });
        }
        let b_t = b_data
            .transpose((rank_b - 2) as isize, (rank_b - 1) as isize)?
            .contiguous()?;
        let data = self.nodes[a].data.matmul(&b_t)?;
        Ok(self.push_node(data, Some(Operation::MatMulTransposeB(a, b))))
    }

    /// Fused linear transformation `x @ w + b` using `numr`'s `matmul_bias`.
    ///
    /// Supports arbitrary leading dimensions on `x` (`[..., K]`), 2-D `w`
    /// (`[K, N]`), and 1-D `[N]` or `[1, N]` bias `b`.
    pub fn linear(&mut self, x: NodeId, w: NodeId, b: NodeId) -> Result<NodeId> {
        let x_data = &self.nodes[x].data;
        let w_data = &self.nodes[w].data;
        let b_data = &self.nodes[b].data;
        let device = x_data.device().clone();
        let x_shape = x_data.shape();
        let out_features = w_data.shape()[1];
        let b_1d = as_1d(b_data, out_features)?;
        let client = R::default_client(&device);

        let data = if x_shape.len() == 2 {
            client.matmul_bias(x_data, w_data, &b_1d)?
        } else {
            let leading: usize = x_shape[..x_shape.len() - 1].iter().product();
            let in_features = *x_shape.last().expect("rank >= 2");
            let x_2d = ensure_contiguous(x_data)?.reshape(&[leading, in_features])?;
            let out_2d = client.matmul_bias(&x_2d, w_data, &b_1d)?;
            let mut out_shape = x_shape.to_vec();
            *out_shape.last_mut().expect("rank >= 2") = out_features;
            out_2d.reshape(&out_shape)?
        };
        Ok(self.push_node(data, Some(Operation::Linear(x, w, b))))
    }

    /// Fused linear + GELU activation `gelu(x @ w + b)` using `numr`'s
    /// `matmul_bias_activation` epilogue kernel.
    pub fn linear_gelu(&mut self, x: NodeId, w: NodeId, b: NodeId) -> Result<NodeId> {
        let x_data = &self.nodes[x].data;
        let w_data = &self.nodes[w].data;
        let b_data = &self.nodes[b].data;
        let device = x_data.device().clone();
        let x_shape = x_data.shape();
        let out_features = w_data.shape()[1];
        let b_1d = as_1d(b_data, out_features)?;
        let client = R::default_client(&device);

        let data = if x_shape.len() == 2 {
            client.matmul_bias_activation(x_data, w_data, &b_1d, GemmActivation::GELU)?
        } else {
            let leading: usize = x_shape[..x_shape.len() - 1].iter().product();
            let in_features = *x_shape.last().expect("rank >= 2");
            let x_2d = ensure_contiguous(x_data)?.reshape(&[leading, in_features])?;
            let out_2d =
                client.matmul_bias_activation(&x_2d, w_data, &b_1d, GemmActivation::GELU)?;
            let mut out_shape = x_shape.to_vec();
            *out_shape.last_mut().expect("rank >= 2") = out_features;
            out_2d.reshape(&out_shape)?
        };
        Ok(self.push_node(data, Some(Operation::LinearGelu(x, w, b))))
    }

    /// Applies softmax along the final dimension of a node.
    pub fn softmax(&mut self, a: NodeId) -> Result<NodeId> {
        let data = self.nodes[a].data.softmax(-1)?;
        Ok(self.push_node(data, Some(Operation::SoftMax(a))))
    }

    /// Applies the tanh approximation of GELU using `numr`'s fused `gelu` kernel.
    #[allow(dead_code)]
    pub fn gelu(&mut self, a: NodeId) -> Result<NodeId> {
        let data = self.nodes[a].data.gelu()?;
        Ok(self.push_node(data, Some(Operation::Gelu(a))))
    }

    /// Applies inverted dropout to a node.
    pub fn dropout(
        &mut self,
        a: NodeId,
        probability: f32,
        rng: &mut impl RngExt,
    ) -> Result<NodeId> {
        if !(0.0..1.0).contains(&probability) {
            return Err(Error::InvalidArgument {
                arg: "probability",
                reason: "dropout probability must be in [0, 1)".to_string(),
            });
        }
        if probability == 0.0 {
            return Ok(a);
        }

        let (mask, data) = {
            let node = &self.nodes[a];
            let scale = 1.0 / (1.0 - probability);
            let values: Vec<f32> = (0..node.data.numel())
                .map(|_| {
                    if rng.random::<f32>() < probability {
                        0.0
                    } else {
                        scale
                    }
                })
                .collect();
            let mask = Tensor::from_slice(&values, node.data.shape(), node.data.device())?;
            let data = node.data.mul(&mask)?;
            (mask, data)
        };

        let op = if self.grad_enabled {
            Some(Operation::Dropout(a, mask))
        } else {
            None
        };
        Ok(self.push_node(data, op))
    }

    /// Looks up rows of a 2-D tensor using a 1-D or N-D `i64` index tensor.
    ///
    /// If `indices` has shape `[...]` (e.g. `[T]` or `[B, T]`), the output has
    /// shape `[..., width]`. The 2-D index expansion required by `scatter_reduce`
    /// is constructed lazily on-device only during the backward pass.
    pub fn embedding_lookup(&mut self, table: NodeId, indices: Tensor<R>) -> Result<NodeId> {
        let index_shape = indices.shape().to_vec();
        let width = self.nodes[table].data.shape()[1];
        let device = self.nodes[table].data.device().clone();
        let flat_len: usize = index_shape.iter().product();
        let flat_indices = if index_shape.len() == 1 {
            indices
        } else {
            ensure_contiguous(&indices)?.reshape(&[flat_len])?
        };
        let gathered = R::default_client(&device)
            .embedding_lookup(&self.nodes[table].data, &flat_indices)?;
        let data = if index_shape.len() == 1 {
            gathered
        } else {
            let mut out_shape = index_shape.clone();
            out_shape.push(width);
            gathered.reshape(&out_shape)?
        };

        let op = if self.grad_enabled {
            Some(Operation::EmbeddingLookup(table, flat_indices, index_shape))
        } else {
            None
        };
        Ok(self.push_node(data, op))
    }

    /// Differentiably gathers specific rows from a 2-D tensor `x` of shape
    /// `[rows, width]` into `[positions.len(), width]`.
    pub fn gather_rows(&mut self, x: NodeId, positions: &[usize]) -> Result<NodeId> {
        let shape = self.nodes[x].data.shape();
        if shape.len() != 2 {
            return Err(Error::InvalidArgument {
                arg: "x",
                reason: format!("expected a 2-D tensor, got {shape:?}"),
            });
        }
        if positions.is_empty() {
            return Err(Error::InvalidArgument {
                arg: "positions",
                reason: "must not be empty".to_string(),
            });
        }
        let rows = shape[0];
        if positions.iter().any(|&pos| pos >= rows) {
            return Err(Error::InvalidArgument {
                arg: "positions",
                reason: format!("contains a position outside 0..{rows}"),
            });
        }

        let device = self.nodes[x].data.device().clone();
        let indices: Vec<i64> = positions.iter().map(|&pos| pos as i64).collect();
        let indices_1d = Tensor::from_slice(&indices, &[indices.len()], &device)?;
        self.embedding_lookup(x, indices_1d)
    }

    /// Transposes the first two dimensions of a node.
    #[allow(dead_code)]
    pub fn transpose(&mut self, a: NodeId) -> Result<NodeId> {
        self.transpose_dims(a, 0, 1)
    }

    /// Swaps two dimensions `dim0` and `dim1` of a node.
    pub fn transpose_dims(&mut self, a: NodeId, dim0: usize, dim1: usize) -> Result<NodeId> {
        let data = self.nodes[a]
            .data
            .transpose(dim0 as isize, dim1 as isize)?
            .contiguous()?;
        Ok(self.push_node(data, Some(Operation::Transpose(a, dim0, dim1))))
    }

    /// Reshapes a node to `shape`, preserving element order.
    pub fn reshape(&mut self, a: NodeId, shape: &[usize]) -> Result<NodeId> {
        let input_shape = self.nodes[a].data.shape().to_vec();
        let data = ensure_contiguous(&self.nodes[a].data)?.reshape(shape)?;
        let op = if self.grad_enabled {
            Some(Operation::Reshape(a, input_shape))
        } else {
            None
        };
        Ok(self.push_node(data, op))
    }

    /// Slices a contiguous range `[offset..offset + len]` along `dim`.
    pub fn narrow(&mut self, a: NodeId, dim: usize, offset: usize, len: usize) -> Result<NodeId> {
        let data = self.nodes[a]
            .data
            .narrow(dim as isize, offset, len)?
            .contiguous()?;
        Ok(self.push_node(data, Some(Operation::Narrow(a, dim, offset, len))))
    }

    /// Applies layer normalization using `numr`'s fused `layer_norm` kernel.
    pub fn layer_norm(
        &mut self,
        a: NodeId,
        gamma: NodeId,
        beta: NodeId,
        eps: f32,
    ) -> Result<NodeId> {
        let x_data = &self.nodes[a].data;
        let g_data = &self.nodes[gamma].data;
        let b_data = &self.nodes[beta].data;
        let hidden = *x_data.shape().last().expect("rank >= 1");
        let g_1d = as_1d(g_data, hidden)?;
        let b_1d = as_1d(b_data, hidden)?;
        let device = x_data.device().clone();
        let data = R::default_client(&device).layer_norm(x_data, &g_1d, &b_1d, eps)?;

        Ok(self.push_node(data, Some(Operation::LayerNorm(a, gamma, beta, eps))))
    }

    /// Applies fused residual addition + layer normalization:
    /// `LayerNorm(x + residual, gamma, beta, eps)`.
    pub fn fused_add_layer_norm(
        &mut self,
        x: NodeId,
        residual: NodeId,
        gamma: NodeId,
        beta: NodeId,
        eps: f32,
    ) -> Result<NodeId> {
        let x_data = &self.nodes[x].data;
        let res_data = &self.nodes[residual].data;
        let g_data = &self.nodes[gamma].data;
        let b_data = &self.nodes[beta].data;
        let hidden = *x_data.shape().last().expect("rank >= 1");
        let g_1d = as_1d(g_data, hidden)?;
        let b_1d = as_1d(b_data, hidden)?;
        let device = x_data.device().clone();
        let (data, pre_norm) = R::default_client(&device)
            .fused_add_layer_norm(x_data, res_data, &g_1d, &b_1d, eps)?;

        let op = if self.grad_enabled {
            Some(Operation::FusedAddLayerNorm(
                x, residual, gamma, beta, eps, pre_norm,
            ))
        } else {
            None
        };
        Ok(self.push_node(data, op))
    }

    /// Concatenates nodes along a dimension.
    #[allow(dead_code)]
    pub fn concat(&mut self, inputs: &[NodeId], dim: usize) -> Result<NodeId> {
        let data = {
            let tensors: Vec<&Tensor<R>> = inputs
                .iter()
                .map(|&input| &self.nodes[input].data)
                .collect();
            Tensor::cat(&tensors, dim as isize)?
        };

        let op = if self.grad_enabled {
            Some(Operation::Concat(inputs.to_vec(), dim))
        } else {
            None
        };
        Ok(self.push_node(data, op))
    }

    fn accumulate_grad(&mut self, id: NodeId, grad: Tensor<R>) -> Result<()> {
        match &mut self.nodes[id].grad {
            Some(existing) => {
                *existing = existing.add(&grad)?;
            }
            slot @ None => {
                *slot = Some(grad);
            }
        }
        Ok(())
    }

    /// Computes gradients from an output node using a caller-supplied upstream
    /// gradient.
    pub fn backward_with_grad(&mut self, output: NodeId, seed_grad: Tensor<R>) -> Result<()> {
        self.nodes[output].grad = Some(seed_grad);

        for i in (0..=output).rev() {
            let Some(node_grad) = self.nodes[i].grad.clone() else {
                continue;
            };

            if let Some(op) = self.nodes[i].op.clone() {
                match op {
                    Operation::Sum(a, b) => {
                        let grad_a = reduce_broadcast(&node_grad, self.nodes[a].data.shape())?;
                        let grad_b = reduce_broadcast(&node_grad, self.nodes[b].data.shape())?;

                        self.accumulate_grad(a, grad_a)?;
                        self.accumulate_grad(b, grad_b)?;
                    }
                    Operation::AddConst(a) => {
                        let grad_a = reduce_broadcast(&node_grad, self.nodes[a].data.shape())?;
                        self.accumulate_grad(a, grad_a)?;
                    }
                    Operation::Mul(a, b) => {
                        let a_shape = self.nodes[a].data.shape().to_vec();
                        let b_shape = self.nodes[b].data.shape().to_vec();

                        let grad_a =
                            reduce_broadcast(&node_grad.mul(&self.nodes[b].data)?, &a_shape)?;
                        let grad_b =
                            reduce_broadcast(&self.nodes[a].data.mul(&node_grad)?, &b_shape)?;

                        self.accumulate_grad(a, grad_a)?;
                        self.accumulate_grad(b, grad_b)?;
                    }
                    Operation::MulScalar(a, scale) => {
                        let grad_a = node_grad.mul_scalar(scale)?;
                        self.accumulate_grad(a, grad_a)?;
                    }
                    Operation::MatMul(a, b) => {
                        let a_data = &self.nodes[a].data;
                        let b_data = &self.nodes[b].data;
                        let a_shape = a_data.shape().to_vec();
                        let b_shape = b_data.shape().to_vec();
                        let rank_a = a_shape.len();
                        let rank_b = b_shape.len();

                        let a_transpose = a_data
                            .transpose((rank_a - 2) as isize, (rank_a - 1) as isize)?
                            .contiguous()?;
                        let b_transpose = b_data
                            .transpose((rank_b - 2) as isize, (rank_b - 1) as isize)?
                            .contiguous()?;

                        let grad_a = reduce_broadcast(&node_grad.matmul(&b_transpose)?, &a_shape)?;
                        let grad_b = reduce_broadcast(&a_transpose.matmul(&node_grad)?, &b_shape)?;

                        self.accumulate_grad(a, grad_a)?;
                        self.accumulate_grad(b, grad_b)?;
                    }
                    Operation::MatMulTransposeB(a, b) => {
                        let a_data = &self.nodes[a].data;
                        let b_data = &self.nodes[b].data;
                        let a_shape = a_data.shape().to_vec();
                        let b_shape = b_data.shape().to_vec();
                        let rank_g = node_grad.shape().len();

                        let grad_t = node_grad
                            .transpose((rank_g - 2) as isize, (rank_g - 1) as isize)?
                            .contiguous()?;

                        let grad_a = reduce_broadcast(&node_grad.matmul(b_data)?, &a_shape)?;
                        let grad_b = reduce_broadcast(&grad_t.matmul(a_data)?, &b_shape)?;

                        self.accumulate_grad(a, grad_a)?;
                        self.accumulate_grad(b, grad_b)?;
                    }
                    Operation::Linear(x, w, b) => {
                        let x_data = &self.nodes[x].data;
                        let w_data = &self.nodes[w].data;
                        let x_shape = x_data.shape().to_vec();
                        let b_shape = self.nodes[b].data.shape().to_vec();
                        let in_features = w_data.shape()[0];
                        let out_features = w_data.shape()[1];

                        let (x_2d, g_2d) = if x_shape.len() == 2 {
                            (ensure_contiguous(x_data)?, ensure_contiguous(&node_grad)?)
                        } else {
                            let leading: usize = x_shape[..x_shape.len() - 1].iter().product();
                            (
                                ensure_contiguous(x_data)?.reshape(&[leading, in_features])?,
                                ensure_contiguous(&node_grad)?.reshape(&[leading, out_features])?,
                            )
                        };

                        let w_t = w_data.transpose(0, 1)?.contiguous()?;
                        let x_t = x_2d.transpose(0, 1)?.contiguous()?;
                        let grad_x_2d = g_2d.matmul(&w_t)?;
                        let grad_x = if x_shape.len() == 2 {
                            grad_x_2d
                        } else {
                            grad_x_2d.reshape(&x_shape)?
                        };
                        let grad_w = x_t.matmul(&g_2d)?;
                        let grad_b_1d = g_2d.sum(&[0], false)?;
                        let grad_b = if b_shape.len() == 1 {
                            grad_b_1d
                        } else {
                            grad_b_1d.reshape(&b_shape)?
                        };

                        self.accumulate_grad(x, grad_x)?;
                        self.accumulate_grad(w, grad_w)?;
                        self.accumulate_grad(b, grad_b)?;
                    }
                    Operation::LinearGelu(x, w, b) => {
                        let x_data = &self.nodes[x].data;
                        let w_data = &self.nodes[w].data;
                        let b_data = &self.nodes[b].data;
                        let device = x_data.device().clone();
                        let x_shape = x_data.shape().to_vec();
                        let b_shape = b_data.shape().to_vec();
                        let in_features = w_data.shape()[0];
                        let out_features = w_data.shape()[1];
                        let b_1d = as_1d(b_data, out_features)?;
                        let client = R::default_client(&device);

                        let (grad_x, grad_w, grad_b_1d) = if x_shape.len() == 2 {
                            client.matmul_bias_activation_bwd(
                                &node_grad,
                                x_data,
                                w_data,
                                &b_1d,
                                GemmActivation::GELU,
                            )?
                        } else {
                            let leading: usize = x_shape[..x_shape.len() - 1].iter().product();
                            let x_2d =
                                ensure_contiguous(x_data)?.reshape(&[leading, in_features])?;
                            let g_2d = ensure_contiguous(&node_grad)?
                                .reshape(&[leading, out_features])?;
                            let (gx_2d, gw, gb) = client.matmul_bias_activation_bwd(
                                &g_2d,
                                &x_2d,
                                w_data,
                                &b_1d,
                                GemmActivation::GELU,
                            )?;
                            (gx_2d.reshape(&x_shape)?, gw, gb)
                        };
                        let grad_b = if b_shape.len() == 1 {
                            grad_b_1d
                        } else {
                            grad_b_1d.reshape(&b_shape)?
                        };

                        self.accumulate_grad(x, grad_x)?;
                        self.accumulate_grad(w, grad_w)?;
                        self.accumulate_grad(b, grad_b)?;
                    }
                    Operation::SoftMax(a) => {
                        let softmax_output = &self.nodes[i].data;
                        let device = softmax_output.device().clone();
                        let grad_input =
                            R::default_client(&device).softmax_bwd(&node_grad, softmax_output, -1)?;

                        self.accumulate_grad(a, grad_input)?;
                    }
                    Operation::Gelu(a) => {
                        let x = &self.nodes[a].data;
                        let inner = x
                            .add(&x.mul(x)?.mul(x)?.mul_scalar(0.044715)?)?
                            .mul_scalar(0.797_884_6)?;
                        let tanh = inner.tanh()?;
                        let one_plus_tanh = tanh.add_scalar(1.0)?;
                        let one_minus_tanh_sq =
                            tanh.mul(&tanh)?.mul_scalar(-1.0)?.add_scalar(1.0)?;
                        let d_inner_dx = x
                            .mul(x)?
                            .mul_scalar(3.0 * 0.044715)?
                            .add_scalar(1.0)?
                            .mul_scalar(0.797_884_6)?;
                        let derivative = one_plus_tanh.mul_scalar(0.5)?.add(
                            &x.mul(&one_minus_tanh_sq)?
                                .mul(&d_inner_dx)?
                                .mul_scalar(0.5)?,
                        )?;
                        let grad_input = node_grad.mul(&derivative)?;

                        self.accumulate_grad(a, grad_input)?;
                    }
                    Operation::Dropout(a, mask) => {
                        let grad_input = node_grad.mul(&mask)?;
                        self.accumulate_grad(a, grad_input)?;
                    }
                    Operation::EmbeddingLookup(table, indices_1d, _index_shape) => {
                        let (table_shape, dtype, device) = {
                            let table_data = &self.nodes[table].data;
                            (
                                table_data.shape().to_vec(),
                                table_data.dtype(),
                                table_data.device().clone(),
                            )
                        };
                        let n = indices_1d.shape()[0];
                        let width = table_shape[1];
                        let grad_2d = if node_grad.shape().len() == 2 {
                            node_grad
                        } else {
                            ensure_contiguous(&node_grad)?.reshape(&[n, width])?
                        };
                        let indices_2d = indices_1d
                            .reshape(&[n, 1])?
                            .broadcast_to(&[n, width])?
                            .contiguous()?;

                        let (base, include_self) = match self.nodes[table].grad.take() {
                            Some(existing) => (existing, true),
                            None => (Tensor::zeros(&table_shape, dtype, &device)?, false),
                        };
                        let grad_table = R::default_client(&device).scatter_reduce(
                            &base,
                            0,
                            &indices_2d,
                            &grad_2d,
                            ScatterReduceOp::Sum,
                            include_self,
                        )?;

                        self.nodes[table].grad = Some(grad_table);
                    }
                    Operation::Transpose(a, dim0, dim1) => {
                        let grad_a = node_grad
                            .transpose(dim0 as isize, dim1 as isize)?
                            .contiguous()?;
                        self.accumulate_grad(a, grad_a)?;
                    }
                    Operation::Reshape(a, input_shape) => {
                        let grad_a = ensure_contiguous(&node_grad)?.reshape(&input_shape)?;
                        self.accumulate_grad(a, grad_a)?;
                    }
                    Operation::Narrow(a, dim, offset, len) => {
                        let (input_shape, dtype, device) = {
                            let data = &self.nodes[a].data;
                            (data.shape().to_vec(), data.dtype(), data.device().clone())
                        };
                        let total = input_shape[dim];
                        let grad_a = if offset == 0 && len == total {
                            node_grad
                        } else {
                            let mut parts = Vec::with_capacity(3);
                            if offset > 0 {
                                let mut before = input_shape.clone();
                                before[dim] = offset;
                                parts.push(Tensor::zeros(&before, dtype, &device)?);
                            }
                            parts.push(node_grad);
                            let after_len = total - offset - len;
                            if after_len > 0 {
                                let mut after = input_shape;
                                after[dim] = after_len;
                                parts.push(Tensor::zeros(&after, dtype, &device)?);
                            }
                            let refs: Vec<&Tensor<R>> = parts.iter().collect();
                            Tensor::cat(&refs, dim as isize)?
                        };
                        self.accumulate_grad(a, grad_a)?;
                    }
                    Operation::LayerNorm(x, gamma, beta, eps) => {
                        let x_data = &self.nodes[x].data;
                        let g_data = &self.nodes[gamma].data;
                        let b_data = &self.nodes[beta].data;
                        let g_shape = g_data.shape().to_vec();
                        let b_shape = b_data.shape().to_vec();
                        let hidden = *x_data.shape().last().expect("rank >= 1");
                        let g_1d = as_1d(g_data, hidden)?;
                        let b_1d = as_1d(b_data, hidden)?;
                        let device = x_data.device().clone();

                        let (d_x, d_gamma_1d, d_beta_1d) = R::default_client(&device)
                            .fused_add_layer_norm_bwd(&node_grad, x_data, &g_1d, &b_1d, eps)?;
                        let d_gamma = if g_shape.len() == 1 {
                            d_gamma_1d
                        } else {
                            d_gamma_1d.reshape(&g_shape)?
                        };
                        let d_beta = if b_shape.len() == 1 {
                            d_beta_1d
                        } else {
                            d_beta_1d.reshape(&b_shape)?
                        };

                        self.accumulate_grad(x, d_x)?;
                        self.accumulate_grad(gamma, d_gamma)?;
                        self.accumulate_grad(beta, d_beta)?;
                    }
                    Operation::FusedAddLayerNorm(x, residual, gamma, beta, eps, pre_norm) => {
                        let g_data = &self.nodes[gamma].data;
                        let b_data = &self.nodes[beta].data;
                        let g_shape = g_data.shape().to_vec();
                        let b_shape = b_data.shape().to_vec();
                        let hidden = *pre_norm.shape().last().expect("rank >= 1");
                        let g_1d = as_1d(g_data, hidden)?;
                        let b_1d = as_1d(b_data, hidden)?;
                        let device = pre_norm.device().clone();

                        let (d_pre_norm, d_gamma_1d, d_beta_1d) = R::default_client(&device)
                            .fused_add_layer_norm_bwd(&node_grad, &pre_norm, &g_1d, &b_1d, eps)?;
                        let d_gamma = if g_shape.len() == 1 {
                            d_gamma_1d
                        } else {
                            d_gamma_1d.reshape(&g_shape)?
                        };
                        let d_beta = if b_shape.len() == 1 {
                            d_beta_1d
                        } else {
                            d_beta_1d.reshape(&b_shape)?
                        };

                        self.accumulate_grad(x, d_pre_norm.clone())?;
                        self.accumulate_grad(residual, d_pre_norm)?;
                        self.accumulate_grad(gamma, d_gamma)?;
                        self.accumulate_grad(beta, d_beta)?;
                    }
                    Operation::Concat(inputs, dim) => {
                        let mut offset = 0;
                        for input in inputs {
                            let len = self.nodes[input].data.shape()[dim];
                            let grad_slice =
                                node_grad.narrow(dim as isize, offset, len)?.contiguous()?;
                            self.accumulate_grad(input, grad_slice)?;
                            offset += len;
                        }
                    }
                }
            }
        }

        Ok(())
    }

    /// Drops every node at or beyond `len`, keeping `nodes[..len]`.
    pub fn truncate(&mut self, len: usize) {
        self.nodes.truncate(len);
    }
}

fn ensure_contiguous<R>(tensor: &Tensor<R>) -> Result<Tensor<R>>
where
    R: Runtime<DType = DType>,
    R::Client: TensorOps<R>,
{
    if tensor.is_contiguous() {
        Ok(tensor.clone())
    } else {
        tensor.contiguous()
    }
}

fn as_1d<R>(tensor: &Tensor<R>, len: usize) -> Result<Tensor<R>>
where
    R: Runtime<DType = DType>,
    R::Client: TensorOps<R>,
{
    if tensor.shape() == [len] {
        Ok(tensor.clone())
    } else {
        ensure_contiguous(tensor)?.reshape(&[len])
    }
}

/// Reduces a broadcasted gradient back to the shape of the operand it belongs
/// to by summing over the dimensions that were broadcast during the forward
/// pass.
fn reduce_broadcast<R>(grad: &Tensor<R>, target_shape: &[usize]) -> Result<Tensor<R>>
where
    R: Runtime<DType = DType>,
    R::Client: TensorOps<R> + CompareOps<R> + ScalarOps<R> + IndexingOps<R>,
{
    if grad.shape() == target_shape {
        return Ok(grad.clone());
    }

    let mut reduced = grad.clone();

    while reduced.shape().len() > target_shape.len() {
        reduced = reduced.sum(&[0], false)?;
    }

    let ndim = reduced.shape().len();
    for (index, &target_dim) in target_shape.iter().enumerate() {
        let axis = ndim - target_shape.len() + index;
        if target_dim == 1 && reduced.shape()[axis] != 1 {
            reduced = reduced.sum(&[axis], true)?;
        }
    }

    Ok(reduced)
}

#[cfg(test)]
pub(crate) mod gradcheck {
    use super::*;
    use numr::runtime::cpu::CpuDevice;
    use rand::rngs::StdRng;
    use rand::{RngExt, SeedableRng};

    /// Deterministic non-uniform upstream weights (never all-ones, so softmax
    /// and LayerNorm gradients remain non-trivial).
    pub(crate) fn upstream_weights(len: usize) -> Vec<f32> {
        (0..len)
            .map(|i| {
                let centered = ((i * 7 + 3) % 13) as f32 - 6.0;
                centered * 0.13 + 0.07
            })
            .collect()
    }

    pub(crate) fn assert_close_slice(
        analytic: &[f32],
        numeric: &[f32],
        atol: f32,
        rtol: f32,
        label: &str,
    ) {
        assert_eq!(
            analytic.len(),
            numeric.len(),
            "{label}: length mismatch ({} vs {})",
            analytic.len(),
            numeric.len()
        );
        for (idx, (&a, &n)) in analytic.iter().zip(numeric).enumerate() {
            assert!(
                a.is_finite() && n.is_finite(),
                "{label}[{idx}]: non-finite gradient (analytic={a}, numeric={n})"
            );
            let diff = (a - n).abs();
            let tol = atol + rtol * n.abs();
            assert!(
                diff <= tol,
                "{label}[{idx}]: analytic={a:.6}, numeric={n:.6}, diff={diff:.6} > tol={tol:.6}"
            );
        }
    }

    /// Central finite-difference check over every scalar element of every input.
    pub(crate) fn check_op_grads<F>(
        inputs: &[(&str, Vec<f32>, Vec<usize>)],
        build: F,
        eps: f32,
        atol: f32,
        rtol: f32,
    ) -> Result<()>
    where
        F: Fn(&mut Graph, &CpuDevice, &[NodeId]) -> Result<NodeId>,
    {
        let device = CpuDevice::new();

        // Analytic pass.
        let mut graph = Graph::<numr::runtime::cpu::CpuRuntime>::new();
        let mut ids = Vec::with_capacity(inputs.len());
        for (_, values, shape) in inputs {
            ids.push(graph.variable(Tensor::from_slice(values, shape, &device)?)?);
        }
        let out = build(&mut graph, &device, &ids)?;
        let out_shape = graph.nodes[out].data.shape().to_vec();
        let out_len: usize = out_shape.iter().product();
        let weights = upstream_weights(out_len);
        let seed = Tensor::from_slice(&weights, &out_shape, &device)?;
        graph.backward_with_grad(out, seed)?;

        let eval_objective = |perturbed: &[(&str, Vec<f32>, Vec<usize>)]| -> Result<f64> {
            let mut g = Graph::<numr::runtime::cpu::CpuRuntime>::new();
            let mut g_ids = Vec::with_capacity(perturbed.len());
            for (_, values, shape) in perturbed {
                g_ids.push(g.variable(Tensor::from_slice(values, shape, &device)?)?);
            }
            let out_node = g.no_grad(|g| build(g, &device, &g_ids))?;
            let out_vals = g.nodes[out_node].data.to_vec::<f32>();
            Ok(out_vals
                .iter()
                .zip(&weights)
                .map(|(&y, &w)| f64::from(y) * f64::from(w))
                .sum())
        };

        let mut scratch: Vec<(&str, Vec<f32>, Vec<usize>)> = inputs.to_vec();
        for (input_idx, &(name, _, _)) in inputs.iter().enumerate() {
            let analytic = graph.nodes[ids[input_idx]]
                .grad
                .as_ref()
                .unwrap_or_else(|| panic!("{name}: missing analytic gradient"))
                .to_vec::<f32>();
            let mut numeric = Vec::with_capacity(analytic.len());

            for elem_idx in 0..analytic.len() {
                let original = scratch[input_idx].1[elem_idx];
                scratch[input_idx].1[elem_idx] = original + eps;
                let loss_plus = eval_objective(&scratch)?;
                scratch[input_idx].1[elem_idx] = original - eps;
                let loss_minus = eval_objective(&scratch)?;
                scratch[input_idx].1[elem_idx] = original;
                numeric.push(((loss_plus - loss_minus) / (2.0 * f64::from(eps))) as f32);
            }

            assert_close_slice(&analytic, &numeric, atol, rtol, name);
        }

        Ok(())
    }

    /// Directional central finite-difference check over a set of graph
    /// parameters whose analytic gradients are already populated in `graph`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn check_directional_grads<F>(
        graph: &mut Graph,
        device: &CpuDevice,
        parameters: &[NodeId],
        mut eval_scalar: F,
        seed: u64,
        directions: usize,
        eps: f32,
        atol: f32,
        rtol: f32,
        label: &str,
    ) -> Result<()>
    where
        F: FnMut(&mut Graph) -> Result<f64>,
    {
        let base_data: Vec<(Vec<f32>, Vec<usize>)> = parameters
            .iter()
            .map(|&id| {
                (
                    graph.nodes[id].data.to_vec::<f32>(),
                    graph.nodes[id].data.shape().to_vec(),
                )
            })
            .collect();
        let analytic_grads: Vec<Vec<f32>> = parameters
            .iter()
            .map(|&id| {
                graph.nodes[id].grad.as_ref().map_or_else(
                    || vec![0.0_f32; graph.nodes[id].data.numel()],
                    |g| g.to_vec::<f32>(),
                )
            })
            .collect();

        let mut rng = StdRng::seed_from_u64(seed);
        for dir_idx in 0..directions {
            let mut dir_vecs: Vec<Vec<f32>> = base_data
                .iter()
                .map(|(vals, _)| {
                    (0..vals.len())
                        .map(|_| rng.random::<f32>() * 2.0 - 1.0)
                        .collect()
                })
                .collect();
            let norm: f64 = dir_vecs
                .iter()
                .flatten()
                .map(|&d| f64::from(d) * f64::from(d))
                .sum::<f64>()
                .sqrt();
            for vec in &mut dir_vecs {
                for v in vec {
                    *v = (f64::from(*v) / norm) as f32;
                }
            }

            let analytic_dot: f64 = analytic_grads
                .iter()
                .zip(&dir_vecs)
                .flat_map(|(g, d)| g.iter().zip(d))
                .map(|(&g, &d)| f64::from(g) * f64::from(d))
                .sum();

            // +eps * dir
            for ((&id, (base, shape)), dir) in
                parameters.iter().zip(&base_data).zip(&dir_vecs)
            {
                let perturbed: Vec<f32> = base
                    .iter()
                    .zip(dir)
                    .map(|(&b, &d)| b + eps * d)
                    .collect();
                graph.nodes[id].data = Tensor::from_slice(&perturbed, shape, device)?;
            }
            let loss_plus = eval_scalar(graph)?;

            // -eps * dir
            for ((&id, (base, shape)), dir) in
                parameters.iter().zip(&base_data).zip(&dir_vecs)
            {
                let perturbed: Vec<f32> = base
                    .iter()
                    .zip(dir)
                    .map(|(&b, &d)| b - eps * d)
                    .collect();
                graph.nodes[id].data = Tensor::from_slice(&perturbed, shape, device)?;
            }
            let loss_minus = eval_scalar(graph)?;

            let numeric_dot = (loss_plus - loss_minus) / (2.0 * f64::from(eps));
            let diff = (analytic_dot - numeric_dot).abs();
            let tol = f64::from(atol) + f64::from(rtol) * numeric_dot.abs();
            assert!(
                diff <= tol,
                "{label} direction {dir_idx}: analytic={analytic_dot:.6}, numeric={numeric_dot:.6}, diff={diff:.6} > tol={tol:.6}"
            );
        }

        // Restore original parameter values.
        for (&id, (base, shape)) in parameters.iter().zip(&base_data) {
            graph.nodes[id].data = Tensor::from_slice(base, shape, device)?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::gradcheck::check_op_grads;
    use super::*;
    use numr::runtime::cpu::CpuDevice;
    use rand::SeedableRng;
    use rand::rngs::StdRng;

    fn setup() -> (CpuDevice, Graph) {
        (
            CpuDevice::new(),
            Graph::<numr::runtime::cpu::CpuRuntime>::new(),
        )
    }

    fn grad_vec(graph: &Graph, id: NodeId) -> Vec<f32> {
        graph.nodes[id]
            .grad
            .as_ref()
            .expect("node should have a gradient")
            .to_vec::<f32>()
    }

    #[test]
    fn test_op_sum() -> Result<()> {
        let (device, mut graph) = setup();

        let a = graph.variable(Tensor::from_slice(&[1.0_f32, 2.0], &[2], &device)?)?;
        let b = graph.variable(Tensor::from_slice(&[3.0_f32, 4.0], &[2], &device)?)?;
        let out = graph.sum(a, b)?;

        assert!(graph.nodes[out].grad.is_none());
        graph.backward_with_grad(out, Tensor::ones(&[2], DType::F32, &device)?)?;

        assert_eq!(graph.nodes[out].data.to_vec::<f32>(), vec![4.0, 6.0]);
        assert_eq!(grad_vec(&graph, a), vec![1.0, 1.0]);
        assert_eq!(grad_vec(&graph, b), vec![1.0, 1.0]);

        Ok(())
    }

    #[test]
    fn test_op_mul() -> Result<()> {
        let (device, mut graph) = setup();

        let a = graph.variable(Tensor::from_slice(&[2.0_f32, 3.0], &[2], &device)?)?;
        let b = graph.variable(Tensor::from_slice(&[4.0_f32, 5.0], &[2], &device)?)?;
        let out = graph.mul(a, b)?;

        graph.backward_with_grad(out, Tensor::ones(&[2], DType::F32, &device)?)?;

        assert_eq!(graph.nodes[out].data.to_vec::<f32>(), vec![8.0, 15.0]);
        assert_eq!(grad_vec(&graph, a), vec![4.0, 5.0]);
        assert_eq!(grad_vec(&graph, b), vec![2.0, 3.0]);

        Ok(())
    }

    #[test]
    fn test_op_matmul() -> Result<()> {
        let (device, mut graph) = setup();

        let a = graph.variable(Tensor::from_slice(
            &[1.0_f32, 2.0, 3.0, 4.0],
            &[2, 2],
            &device,
        )?)?;
        let b = graph.variable(Tensor::from_slice(
            &[0.5_f32, 0.0, 0.0, 0.5],
            &[2, 2],
            &device,
        )?)?;

        let out = graph.matmul(a, b)?;
        graph.backward_with_grad(out, Tensor::ones(&[2, 2], DType::F32, &device)?)?;

        assert_eq!(
            graph.nodes[out].data.to_vec::<f32>(),
            vec![0.5, 1.0, 1.5, 2.0]
        );
        assert_eq!(grad_vec(&graph, a), vec![0.5, 0.5, 0.5, 0.5]);
        assert_eq!(grad_vec(&graph, b), vec![4.0, 4.0, 6.0, 6.0]);

        Ok(())
    }

    #[test]
    fn test_op_matmul_3d_and_transpose_b() -> Result<()> {
        let (device, mut graph) = setup();

        let a_vals: Vec<f32> = (1..=12).map(|v| v as f32 * 0.25).collect();
        let b_vals: Vec<f32> = (1..=12).map(|v| v as f32 * 0.1).collect();
        let a = graph.variable(Tensor::from_slice(&a_vals, &[2, 2, 3], &device)?)?;
        let b = graph.variable(Tensor::from_slice(&b_vals, &[2, 3, 2], &device)?)?;
        let out = graph.matmul(a, b)?;
        assert_eq!(graph.nodes[out].data.shape(), &[2, 2, 2]);
        graph.backward_with_grad(out, Tensor::ones(&[2, 2, 2], DType::F32, &device)?)?;
        assert_eq!(graph.nodes[a].grad.as_ref().unwrap().shape(), &[2, 2, 3]);
        assert_eq!(graph.nodes[b].grad.as_ref().unwrap().shape(), &[2, 3, 2]);

        let mut g1 = Graph::<numr::runtime::cpu::CpuRuntime>::new();
        let a1 = g1.variable(Tensor::from_slice(
            &[1.0_f32, 2.0, 3.0, 4.0, 5.0, 6.0],
            &[2, 3],
            &device,
        )?)?;
        let b1 = g1.variable(Tensor::from_slice(
            &[0.5_f32, -1.0, 2.0, 1.5, 0.25, -0.5],
            &[2, 3],
            &device,
        )?)?;
        let bt1 = g1.transpose(b1)?;
        let y1 = g1.matmul(a1, bt1)?;
        let seed = Tensor::from_slice(&[1.0_f32, -2.0, 0.5, 3.0], &[2, 2], &device)?;
        g1.backward_with_grad(y1, seed.clone())?;

        let mut g2 = Graph::<numr::runtime::cpu::CpuRuntime>::new();
        let a2 = g2.variable(Tensor::from_slice(
            &[1.0_f32, 2.0, 3.0, 4.0, 5.0, 6.0],
            &[2, 3],
            &device,
        )?)?;
        let b2 = g2.variable(Tensor::from_slice(
            &[0.5_f32, -1.0, 2.0, 1.5, 0.25, -0.5],
            &[2, 3],
            &device,
        )?)?;
        let y2 = g2.matmul_transpose_b(a2, b2)?;
        g2.backward_with_grad(y2, seed)?;

        for (l, r) in g1.nodes[y1]
            .data
            .to_vec::<f32>()
            .iter()
            .zip(g2.nodes[y2].data.to_vec::<f32>())
        {
            assert!((l - r).abs() < 1e-5);
        }
        for (l, r) in grad_vec(&g1, a1).iter().zip(grad_vec(&g2, a2)) {
            assert!((l - r).abs() < 1e-5);
        }
        for (l, r) in grad_vec(&g1, b1).iter().zip(grad_vec(&g2, b2)) {
            assert!((l - r).abs() < 1e-5);
        }
        Ok(())
    }

    #[test]
    fn test_fused_linear_gelu_and_add_layer_norm_match_unfused() -> Result<()> {
        let (device, mut g1) = setup();
        let x_vals = [0.5_f32, -0.3, 1.2, 0.8, -1.0, 0.4];
        let w_vals = [0.2_f32, -0.4, 0.3, 0.1, -0.5, 0.6];
        let b_vals = [0.1_f32, -0.2];
        let seed = Tensor::from_slice(&[1.0_f32, -0.5, 0.3, 0.7, -0.2, 0.9], &[3, 2], &device)?;

        // Unfused linear + gelu
        let x1 = g1.variable(Tensor::from_slice(&x_vals, &[3, 2], &device)?)?;
        let w1 = g1.variable(Tensor::from_slice(&w_vals[..4], &[2, 2], &device)?)?;
        let b1 = g1.variable(Tensor::from_slice(&b_vals, &[1, 2], &device)?)?;
        let wx1 = g1.matmul(x1, w1)?;
        let add1 = g1.sum(wx1, b1)?;
        let y1 = g1.gelu(add1)?;
        g1.backward_with_grad(y1, seed.clone())?;

        // Fused linear_gelu
        let mut g2 = Graph::<numr::runtime::cpu::CpuRuntime>::new();
        let x2 = g2.variable(Tensor::from_slice(&x_vals, &[3, 2], &device)?)?;
        let w2 = g2.variable(Tensor::from_slice(&w_vals[..4], &[2, 2], &device)?)?;
        let b2 = g2.variable(Tensor::from_slice(&b_vals, &[1, 2], &device)?)?;
        let y2 = g2.linear_gelu(x2, w2, b2)?;
        g2.backward_with_grad(y2, seed.clone())?;

        for (l, r) in g1.nodes[y1]
            .data
            .to_vec::<f32>()
            .iter()
            .zip(g2.nodes[y2].data.to_vec::<f32>())
        {
            assert!((l - r).abs() < 1e-4, "forward mismatch: {l} vs {r}");
        }
        for (l, r) in grad_vec(&g1, x1).iter().zip(grad_vec(&g2, x2)) {
            assert!((l - r).abs() < 1e-4, "dx mismatch: {l} vs {r}");
        }
        for (l, r) in grad_vec(&g1, w1).iter().zip(grad_vec(&g2, w2)) {
            assert!((l - r).abs() < 1e-4, "dw mismatch: {l} vs {r}");
        }
        for (l, r) in grad_vec(&g1, b1).iter().zip(grad_vec(&g2, b2)) {
            assert!((l - r).abs() < 1e-4, "db mismatch: {l} vs {r}");
        }

        // FusedAddLayerNorm matches sum + layer_norm
        let mut g3 = Graph::<numr::runtime::cpu::CpuRuntime>::new();
        let a3 = g3.variable(Tensor::from_slice(&x_vals, &[3, 2], &device)?)?;
        let r3 = g3.variable(Tensor::from_slice(&w_vals, &[3, 2], &device)?)?;
        let gm3 = g3.variable(Tensor::from_slice(&[1.2_f32, 0.8], &[2], &device)?)?;
        let bt3 = g3.variable(Tensor::from_slice(&[0.1_f32, -0.1], &[2], &device)?)?;
        let s3 = g3.sum(a3, r3)?;
        let out3 = g3.layer_norm(s3, gm3, bt3, 1e-5)?;
        g3.backward_with_grad(out3, seed.clone())?;

        let mut g4 = Graph::<numr::runtime::cpu::CpuRuntime>::new();
        let a4 = g4.variable(Tensor::from_slice(&x_vals, &[3, 2], &device)?)?;
        let r4 = g4.variable(Tensor::from_slice(&w_vals, &[3, 2], &device)?)?;
        let gm4 = g4.variable(Tensor::from_slice(&[1.2_f32, 0.8], &[2], &device)?)?;
        let bt4 = g4.variable(Tensor::from_slice(&[0.1_f32, -0.1], &[2], &device)?)?;
        let out4 = g4.fused_add_layer_norm(a4, r4, gm4, bt4, 1e-5)?;
        g4.backward_with_grad(out4, seed)?;

        for (l, r) in g3.nodes[out3]
            .data
            .to_vec::<f32>()
            .iter()
            .zip(g4.nodes[out4].data.to_vec::<f32>())
        {
            assert!((l - r).abs() < 1e-4);
        }
        for (l, r) in grad_vec(&g3, a3).iter().zip(grad_vec(&g4, a4)) {
            assert!((l - r).abs() < 1e-4);
        }
        for (l, r) in grad_vec(&g3, r3).iter().zip(grad_vec(&g4, r4)) {
            assert!((l - r).abs() < 1e-4);
        }
        for (l, r) in grad_vec(&g3, gm3).iter().zip(grad_vec(&g4, gm4)) {
            assert!((l - r).abs() < 1e-4);
        }
        Ok(())
    }

    #[test]
    fn test_op_softmax() -> Result<()> {
        let (device, mut graph) = setup();

        let a = graph.variable(Tensor::from_slice(&[0.0_f32, 0.0], &[1, 2], &device)?)?;
        let out = graph.softmax(a)?;

        graph.backward_with_grad(out, Tensor::ones(&[1, 2], DType::F32, &device)?)?;

        assert_eq!(graph.nodes[out].data.to_vec::<f32>(), vec![0.5, 0.5]);
        assert_eq!(grad_vec(&graph, a), vec![0.0, 0.0]);

        Ok(())
    }

    #[test]
    fn test_op_transpose() -> Result<()> {
        let (device, mut graph) = setup();

        let a = graph.variable(Tensor::from_slice(
            &[1.0_f32, 2.0, 3.0, 4.0, 5.0, 6.0],
            &[2, 3],
            &device,
        )?)?;
        let out = graph.transpose(a)?;

        graph.backward_with_grad(out, Tensor::ones(&[3, 2], DType::F32, &device)?)?;

        assert_eq!(
            graph.nodes[out].data.to_vec::<f32>(),
            vec![1.0, 4.0, 2.0, 5.0, 3.0, 6.0]
        );
        assert_eq!(grad_vec(&graph, a), vec![1.0; 6]);

        Ok(())
    }

    #[test]
    fn test_op_reshape_and_narrow() -> Result<()> {
        let (device, mut graph) = setup();
        let x = graph.variable(Tensor::from_slice(
            &[1.0_f32, 2.0, 3.0, 4.0, 5.0, 6.0],
            &[3, 2],
            &device,
        )?)?;
        let sliced = graph.narrow(x, 0, 1, 1)?;
        let reshaped = graph.reshape(sliced, &[2])?;
        assert_eq!(graph.nodes[reshaped].data.to_vec::<f32>(), vec![3.0, 4.0]);

        graph.backward_with_grad(
            reshaped,
            Tensor::from_slice(&[7.0_f32, 8.0], &[2], &device)?,
        )?;
        assert_eq!(grad_vec(&graph, x), vec![0.0, 0.0, 7.0, 8.0, 0.0, 0.0]);
        Ok(())
    }

    #[test]
    fn test_op_concat() -> Result<()> {
        let (device, mut graph) = setup();

        let a = graph.variable(Tensor::from_slice(&[1.0_f32, 2.0], &[2, 1], &device)?)?;
        let b = graph.variable(Tensor::from_slice(&[3.0_f32, 4.0], &[2, 1], &device)?)?;
        let out = graph.concat(&[a, b], 1)?;

        graph.backward_with_grad(out, Tensor::ones(&[2, 2], DType::F32, &device)?)?;

        assert_eq!(
            graph.nodes[out].data.to_vec::<f32>(),
            vec![1.0, 3.0, 2.0, 4.0]
        );
        assert_eq!(grad_vec(&graph, a), vec![1.0, 1.0]);
        assert_eq!(grad_vec(&graph, b), vec![1.0, 1.0]);

        Ok(())
    }

    #[test]
    fn test_broadcast_add_bias_grad_shape() -> Result<()> {
        let (device, mut graph) = setup();

        let x = graph.variable(Tensor::from_slice(
            &[1.0_f32, 2.0, 3.0, 4.0, 5.0, 6.0],
            &[3, 2],
            &device,
        )?)?;
        let bias = graph.variable(Tensor::from_slice(&[0.0_f32, 0.0], &[1, 2], &device)?)?;
        let out = graph.sum(x, bias)?;

        graph.backward_with_grad(out, Tensor::ones(&[3, 2], DType::F32, &device)?)?;

        assert_eq!(graph.nodes[bias].grad.as_ref().unwrap().shape(), &[1, 2]);
        assert_eq!(grad_vec(&graph, bias), vec![3.0, 3.0]);

        Ok(())
    }

    #[test]
    fn test_backward_with_grad_scales_seed() -> Result<()> {
        let (device, mut graph) = setup();

        let a = graph.variable(Tensor::from_slice(&[1.0_f32, 2.0], &[2], &device)?)?;
        let scale = graph.variable(Tensor::from_slice(&[3.0_f32, 4.0], &[2], &device)?)?;
        let out = graph.mul(a, scale)?;

        let seed = Tensor::from_slice(&[2.0_f32, -1.0], &[2], &device)?;
        graph.backward_with_grad(out, seed)?;

        assert_eq!(grad_vec(&graph, a), vec![6.0, -4.0]);
        assert_eq!(grad_vec(&graph, scale), vec![2.0, -2.0]);

        Ok(())
    }

    #[test]
    fn test_truncate_drops_intermediates_and_keeps_parameters() -> Result<()> {
        let (device, mut graph) = setup();

        let a = graph.variable(Tensor::from_slice(&[1.0_f32, 2.0], &[2], &device)?)?;
        let parameter_count = graph.nodes.len();

        let b = graph.variable(Tensor::from_slice(&[3.0_f32, 4.0], &[2], &device)?)?;
        let out = graph.mul(a, b)?;
        graph.backward_with_grad(out, Tensor::ones(&[2], DType::F32, &device)?)?;

        assert!(graph.nodes.len() > parameter_count);
        graph.truncate(parameter_count);

        assert_eq!(graph.nodes.len(), parameter_count);
        assert_eq!(graph.nodes[a].data.to_vec::<f32>(), vec![1.0, 2.0]);
        assert_eq!(grad_vec(&graph, a), vec![3.0, 4.0]);

        Ok(())
    }

    #[test]
    fn test_broadcast_scalar_mul_grad_shape() -> Result<()> {
        let (device, mut graph) = setup();

        let a = graph.variable(Tensor::from_slice(
            &[1.0_f32, 2.0, 3.0, 4.0],
            &[2, 2],
            &device,
        )?)?;
        let scale = graph.variable(Tensor::from_slice(&[2.0_f32], &[1], &device)?)?;
        let out = graph.mul(a, scale)?;

        graph.backward_with_grad(out, Tensor::ones(&[2, 2], DType::F32, &device)?)?;

        assert_eq!(graph.nodes[scale].grad.as_ref().unwrap().shape(), &[1]);
        assert_eq!(grad_vec(&graph, scale), vec![10.0]);

        Ok(())
    }

    #[test]
    fn test_op_gelu_forward_and_gradient() -> Result<()> {
        let (device, mut graph) = setup();
        let x = graph.variable(Tensor::from_slice(&[-1.0_f32, 0.0, 1.0], &[3], &device)?)?;
        let out = graph.gelu(x)?;

        graph.backward_with_grad(out, Tensor::ones(&[3], DType::F32, &device)?)?;

        let actual = graph.nodes[out].data.to_vec::<f32>();
        let gradients = grad_vec(&graph, x);
        for (index, &value) in [-1.0_f32, 0.0, 1.0].iter().enumerate() {
            let inner = 0.797_884_6 * (value + 0.044715 * value.powi(3));
            let expected = 0.5 * value * (1.0 + inner.tanh());
            assert!((actual[index] - expected).abs() < 1e-5);

            let epsilon = 1e-3;
            let upper = 0.797_884_6 * (value + epsilon + 0.044715 * (value + epsilon).powi(3));
            let lower = 0.797_884_6 * (value - epsilon + 0.044715 * (value - epsilon).powi(3));
            let upper = 0.5 * (value + epsilon) * (1.0 + upper.tanh());
            let lower = 0.5 * (value - epsilon) * (1.0 + lower.tanh());
            let expected_gradient = (upper - lower) / (2.0 * epsilon);
            assert!(
                (gradients[index] - expected_gradient).abs() < 1e-4,
                "expected {expected_gradient}, got {}",
                gradients[index]
            );
        }

        Ok(())
    }

    #[test]
    fn test_op_dropout_uses_stored_mask() -> Result<()> {
        let (device, mut graph) = setup();
        let mut rng = StdRng::seed_from_u64(42);
        let x = graph.variable(Tensor::from_slice(&[1.0_f32; 4], &[4], &device)?)?;
        let out = graph.dropout(x, 0.5, &mut rng)?;

        graph.backward_with_grad(out, Tensor::ones(&[4], DType::F32, &device)?)?;

        let output = graph.nodes[out].data.to_vec::<f32>();
        assert!(output.iter().all(|&value| value == 0.0 || value == 2.0));
        assert_eq!(grad_vec(&graph, x), output);
        assert!(graph.dropout(x, 1.0, &mut rng).is_err());
        Ok(())
    }

    #[test]
    fn test_embedding_lookup_and_gather_rows() -> Result<()> {
        let (device, mut graph) = setup();
        let table = graph.variable(Tensor::from_slice(
            &[1.0_f32, 2.0, 3.0, 4.0, 5.0, 6.0],
            &[3, 2],
            &device,
        )?)?;
        let indices_1d = Tensor::from_slice(&[0_i64, 2, 0], &[3], &device)?;
        let out = graph.embedding_lookup(table, indices_1d)?;

        let extra = graph.gather_rows(table, &[2])?;
        let seed_extra = Tensor::from_slice(&[10.0_f32, 20.0], &[1, 2], &device)?;
        graph.backward_with_grad(extra, seed_extra)?;
        graph.backward_with_grad(out, Tensor::ones(&[3, 2], DType::F32, &device)?)?;

        assert_eq!(
            graph.nodes[out].data.to_vec::<f32>(),
            vec![1.0, 2.0, 5.0, 6.0, 1.0, 2.0]
        );
        assert_eq!(
            grad_vec(&graph, table),
            vec![2.0, 2.0, 0.0, 0.0, 11.0, 21.0]
        );
        Ok(())
    }

    #[test]
    fn test_no_grad_skips_operation_recording() -> Result<()> {
        let (device, mut graph) = setup();
        let a = graph.variable(Tensor::from_slice(&[1.0_f32, 2.0], &[2], &device)?)?;
        let b = graph.variable(Tensor::from_slice(&[3.0_f32, 4.0], &[2], &device)?)?;

        let out = graph.no_grad(|g| {
            let sum = g.sum(a, b)?;
            g.gelu(sum)
        })?;
        assert!(graph.nodes[out].op.is_none());
        assert!(graph.nodes[out].grad.is_none());

        let tracked = graph.sum(a, b)?;
        assert!(graph.nodes[tracked].op.is_some());
        Ok(())
    }

    #[test]
    fn test_gradcheck_elementwise_and_shape_ops() -> Result<()> {
        let eps = 2e-3;
        let atol = 2e-3;
        let rtol = 2e-2;

        // Broadcast Sum: [3, 2] + [1, 2]
        check_op_grads(
            &[
                ("sum_a", vec![0.3, -0.7, 1.1, 0.2, -0.4, 0.9], vec![3, 2]),
                ("sum_b", vec![0.5, -0.2], vec![1, 2]),
            ],
            |g, _, ids| g.sum(ids[0], ids[1]),
            eps,
            atol,
            rtol,
        )?;

        // AddConst
        check_op_grads(
            &[("add_const_a", vec![0.4, -0.6, 1.2, -0.3], vec![2, 2])],
            |g, dev, ids| {
                let c = Tensor::from_slice(&[0.0_f32, -1.5, 0.25, 0.75], &[2, 2], dev)?;
                g.add_const(ids[0], &c)
            },
            eps,
            atol,
            rtol,
        )?;

        // Broadcast Mul: [2, 3] * [1, 3]
        check_op_grads(
            &[
                ("mul_a", vec![0.4, -0.8, 0.5, 1.2, -0.3, 0.7], vec![2, 3]),
                ("mul_b", vec![0.6, -0.9, 1.1], vec![1, 3]),
            ],
            |g, _, ids| g.mul(ids[0], ids[1]),
            eps,
            atol,
            rtol,
        )?;

        // MulScalar
        check_op_grads(
            &[("mul_scalar_a", vec![0.5, -1.2, 0.8, 0.3], vec![2, 2])],
            |g, _, ids| g.mul_scalar(ids[0], -0.375),
            eps,
            atol,
            rtol,
        )?;

        // Narrow (middle slice along dim 0 and dim 1)
        check_op_grads(
            &[(
                "narrow_x",
                vec![0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9],
                vec![3, 3],
            )],
            |g, _, ids| {
                let r = g.narrow(ids[0], 0, 1, 2)?;
                g.narrow(r, 1, 1, 2)
            },
            eps,
            atol,
            rtol,
        )?;

        // Reshape + TransposeDims on 3-D tensor
        check_op_grads(
            &[(
                "reshape_transpose_x",
                (1..=12).map(|v| v as f32 * 0.17 - 1.0).collect(),
                vec![2, 6],
            )],
            |g, _, ids| {
                let r = g.reshape(ids[0], &[2, 3, 2])?;
                g.transpose_dims(r, 1, 2)
            },
            eps,
            atol,
            rtol,
        )?;

        // Concat along dim 1
        check_op_grads(
            &[
                ("concat_a", vec![0.2, -0.5, 0.8, 0.1], vec![2, 2]),
                ("concat_b", vec![-0.3, 0.7], vec![2, 1]),
            ],
            |g, _, ids| g.concat(&[ids[0], ids[1]], 1),
            eps,
            atol,
            rtol,
        )?;

        Ok(())
    }

    #[test]
    fn test_gradcheck_matmul_linear_and_activations() -> Result<()> {
        let eps = 2e-3;
        let atol = 3e-3;
        let rtol = 2e-2;

        // 3-D batched MatMul
        check_op_grads(
            &[
                (
                    "matmul3d_a",
                    (0..12).map(|i| (i as f32 - 5.5) * 0.15).collect(),
                    vec![2, 2, 3],
                ),
                (
                    "matmul3d_b",
                    (0..12).map(|i| (i as f32 - 6.0) * 0.12).collect(),
                    vec![2, 3, 2],
                ),
            ],
            |g, _, ids| g.matmul(ids[0], ids[1]),
            eps,
            atol,
            rtol,
        )?;

        // 3-D batched MatMulTransposeB
        check_op_grads(
            &[
                (
                    "mmtb3d_a",
                    (0..12).map(|i| (i as f32 - 5.0) * 0.14).collect(),
                    vec![2, 2, 3],
                ),
                (
                    "mmtb3d_b",
                    (0..12).map(|i| (i as f32 - 4.5) * 0.13).collect(),
                    vec![2, 2, 3],
                ),
            ],
            |g, _, ids| g.matmul_transpose_b(ids[0], ids[1]),
            eps,
            atol,
            rtol,
        )?;

        // 3-D Linear (fused matmul_bias)
        check_op_grads(
            &[
                (
                    "linear3d_x",
                    (0..12).map(|i| (i as f32 - 5.5) * 0.16).collect(),
                    vec![2, 2, 3],
                ),
                (
                    "linear3d_w",
                    (0..6).map(|i| (i as f32 - 2.5) * 0.22).collect(),
                    vec![3, 2],
                ),
                ("linear3d_b", vec![0.15, -0.25], vec![1, 2]),
            ],
            |g, _, ids| g.linear(ids[0], ids[1], ids[2]),
            eps,
            atol,
            rtol,
        )?;

        // 3-D LinearGelu (fused matmul_bias_activation + bwd)
        check_op_grads(
            &[
                (
                    "lineargelu3d_x",
                    (0..12).map(|i| (i as f32 - 5.5) * 0.18).collect(),
                    vec![2, 2, 3],
                ),
                (
                    "lineargelu3d_w",
                    (0..6).map(|i| (i as f32 - 2.5) * 0.25).collect(),
                    vec![3, 2],
                ),
                ("lineargelu3d_b", vec![0.1, -0.2], vec![1, 2]),
            ],
            |g, _, ids| g.linear_gelu(ids[0], ids[1], ids[2]),
            eps,
            atol,
            rtol,
        )?;

        // Non-uniform SoftMax (2-D and 3-D) with non-uniform upstream weights
        check_op_grads(
            &[(
                "softmax3d_x",
                vec![0.4, -0.9, 1.3, 0.2, -0.5, 0.8, -1.1, 0.6, 0.1, -0.3, 0.9, -0.7],
                vec![2, 2, 3],
            )],
            |g, _, ids| g.softmax(ids[0]),
            eps,
            atol,
            rtol,
        )?;

        // Standalone GELU
        check_op_grads(
            &[(
                "gelu_x",
                vec![-1.5, -0.6, -0.1, 0.2, 0.8, 1.4],
                vec![2, 3],
            )],
            |g, _, ids| g.gelu(ids[0]),
            eps,
            atol,
            rtol,
        )?;

        Ok(())
    }

    #[test]
    fn test_gradcheck_layer_norm_embeddings_and_diamond_dag() -> Result<()> {
        let eps = 2e-3;
        let atol = 4e-3;
        let rtol = 3e-2;

        // LayerNorm (3-D) w.r.t. x, gamma, beta
        check_op_grads(
            &[
                (
                    "ln_x",
                    vec![
                        -1.2, 0.4, 1.5, -0.3, 0.9, -0.8, 0.1, 1.3, -0.5, 0.7, -1.1, 0.6, 1.0, -0.2,
                        0.3, -0.9,
                    ],
                    vec![2, 2, 4],
                ),
                ("ln_gamma", vec![1.1, 0.8, 1.3, 0.9], vec![1, 4]),
                ("ln_beta", vec![0.1, -0.2, 0.05, 0.15], vec![1, 4]),
            ],
            |g, _, ids| g.layer_norm(ids[0], ids[1], ids[2], 1e-5),
            eps,
            atol,
            rtol,
        )?;

        // FusedAddLayerNorm (3-D) w.r.t. x, residual, gamma, beta
        check_op_grads(
            &[
                (
                    "faln_x",
                    vec![-0.9, 0.5, 1.1, -0.4, 0.7, -1.0, 0.2, 0.8],
                    vec![2, 1, 4],
                ),
                (
                    "faln_res",
                    vec![0.3, -0.6, 0.4, 0.9, -0.5, 0.8, -0.3, 0.6],
                    vec![2, 1, 4],
                ),
                ("faln_gamma", vec![0.9, 1.2, 0.7, 1.1], vec![4]),
                ("faln_beta", vec![-0.1, 0.2, 0.0, -0.15], vec![4]),
            ],
            |g, _, ids| g.fused_add_layer_norm(ids[0], ids[1], ids[2], ids[3], 1e-5),
            eps,
            atol,
            rtol,
        )?;

        // 2-D [B, T] EmbeddingLookup with repeated indices
        check_op_grads(
            &[(
                "emb_table",
                (0..12).map(|i| (i as f32 - 5.0) * 0.2).collect(),
                vec![4, 3],
            )],
            |g, dev, ids| {
                let idx = Tensor::from_slice(&[0_i64, 2, 0, 3, 2, 2], &[2, 3], dev)?;
                g.embedding_lookup(ids[0], idx)
            },
            eps,
            atol,
            rtol,
        )?;

        // GatherRows + diamond fan-out DAG (verifies lazy grad accumulation)
        check_op_grads(
            &[
                (
                    "dag_x",
                    vec![-0.8, 0.5, 1.1, -0.3, 0.6, -0.9, 0.2, 0.7],
                    vec![4, 2],
                ),
                ("dag_w", vec![0.4, -0.6, 0.7, 0.3], vec![2, 2]),
                ("dag_b", vec![0.1, -0.2], vec![1, 2]),
                ("dag_gamma", vec![1.1, 0.9], vec![2]),
                ("dag_beta", vec![0.05, -0.1], vec![2]),
            ],
            |g, _, ids| {
                let gathered = g.gather_rows(ids[0], &[0, 2, 0])?;
                let branch = g.linear_gelu(gathered, ids[1], ids[2])?;
                g.fused_add_layer_norm(gathered, branch, ids[3], ids[4], 1e-5)
            },
            eps,
            atol,
            rtol,
        )?;

        Ok(())
    }

    #[test]
    fn test_wgpu_autograd_parity_with_cpu() -> Result<()> {
        use numr::runtime::wgpu::{WgpuDevice, WgpuRuntime, is_wgpu_available};
        if !is_wgpu_available() {
            return Ok(());
        }

        let x_vals = vec![-0.8_f32, 0.5, 1.1, -0.3, 0.6, -0.9, 0.2, 0.7];
        let w_vals = vec![0.4_f32, -0.6, 0.7, 0.3, -0.2, 0.5, 0.1, -0.4, 0.3, 0.2, -0.5, 0.6, -0.3, 0.4, 0.2, -0.1];
        let b_vals = vec![0.1_f32, -0.2, 0.05, 0.15];
        let gamma_vals = vec![1.1_f32, 0.9, 1.2, 0.8];
        let beta_vals = vec![0.05_f32, -0.1, 0.02, 0.08];
        let seed_vals = gradcheck::upstream_weights(8);

        struct BlockOutputs {
            out: Vec<f32>,
            dx: Vec<f32>,
            dw: Vec<f32>,
            dgamma: Vec<f32>,
        }

        fn run_block<R>(
            device: &R::Device,
            x_vals: &[f32],
            w_vals: &[f32],
            b_vals: &[f32],
            gamma_vals: &[f32],
            beta_vals: &[f32],
            seed_vals: &[f32],
        ) -> Result<BlockOutputs>
        where
            R: Runtime<DType = DType>,
            R::Client: TensorOps<R> + CompareOps<R> + ScalarOps<R> + IndexingOps<R> + GemmEpilogueOps<R>,
        {
            let mut g = Graph::<R>::new();
            let x = g.variable(Tensor::from_slice(x_vals, &[2, 4], device)?)?;
            let w = g.variable(Tensor::from_slice(w_vals, &[4, 4], device)?)?;
            let b = g.variable(Tensor::from_slice(b_vals, &[1, 4], device)?)?;
            let gamma = g.variable(Tensor::from_slice(gamma_vals, &[4], device)?)?;
            let beta = g.variable(Tensor::from_slice(beta_vals, &[4], device)?)?;

            let h = g.linear_gelu(x, w, b)?;
            let ln = g.fused_add_layer_norm(x, h, gamma, beta, 1e-5)?;
            let out = g.softmax(ln)?;
            g.backward_with_grad(out, Tensor::from_slice(seed_vals, &[2, 4], device)?)?;

            Ok(BlockOutputs {
                out: g.nodes[out].data.to_vec::<f32>(),
                dx: g.nodes[x].grad.as_ref().unwrap().to_vec::<f32>(),
                dw: g.nodes[w].grad.as_ref().unwrap().to_vec::<f32>(),
                dgamma: g.nodes[gamma].grad.as_ref().unwrap().to_vec::<f32>(),
            })
        }

        let cpu_dev = CpuDevice::new();
        let wgpu_dev = WgpuDevice::new(0);
        let cpu = run_block::<numr::runtime::cpu::CpuRuntime>(
            &cpu_dev,
            &x_vals,
            &w_vals,
            &b_vals,
            &gamma_vals,
            &beta_vals,
            &seed_vals,
        )?;
        let gpu = run_block::<WgpuRuntime>(
            &wgpu_dev,
            &x_vals,
            &w_vals,
            &b_vals,
            &gamma_vals,
            &beta_vals,
            &seed_vals,
        )?;

        gradcheck::assert_close_slice(&gpu.out, &cpu.out, 1e-4, 1e-3, "wgpu_out");
        gradcheck::assert_close_slice(&gpu.dx, &cpu.dx, 1e-4, 1e-3, "wgpu_dx");
        gradcheck::assert_close_slice(&gpu.dw, &cpu.dw, 1e-4, 1e-3, "wgpu_dw");
        gradcheck::assert_close_slice(&gpu.dgamma, &cpu.dgamma, 1e-4, 1e-3, "wgpu_dgamma");
        Ok(())
    }
}
