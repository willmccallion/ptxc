//! `Template`: the right-hand side of a rule, resolved against a match.

mod quantized;
mod replacement;
mod scales;

use super::pattern::{Bindings, Capture};
use crate::attention::{constant_scalar, fused_attention};
use ptxc_core::float::{Bf16, F16, Overflow};
use ptxc_core::{Axis, DType, Dim, HostTensor, Shape, TensorData};
use ptxc_graph::{
    AttentionAttrs, AttentionLayout, AttentionMask, CastAttrs, DequantizeAttrs, Graph,
    LayerNormAttrs, LayerNormKind, Layout, Op, QuantizeAttrs, StashType, TensorType,
    TransposeAttrs, ValueDef,
};
use ptxc_interp::evaluate_op;

use quantized::bias_grid;
pub(crate) use quantized::{
    ProductOperand, QuantizedTemplate, accumulator_scale, dequantized_params, quantized_params,
};
pub(crate) use replacement::Replacement;
pub(crate) use scales::ScaledAxis;

/// What a match is replaced with, as MLIR's declarative rewrites build
/// their result ops.
#[derive(Clone, PartialEq, Eq, Debug)]
pub(crate) enum Template {
    /// A value the pattern bound.
    Captured(Capture),
    /// A new node of `op` reading `operands`, its one output.
    Node {
        /// The op.
        op: OpTemplate,
        /// One template per operand.
        operands: Vec<Self>,
    },
    /// A scalar of `like`'s element type holding the epsilon of the batch
    /// normalisation that gives `of`.
    Epsilon {
        /// A value a batch normalisation gives.
        of: Capture,
        /// A value of the scalar's type.
        like: Capture,
    },
    /// The captured constant float bias quantized onto the grid of the
    /// integer sum of a convolution of the two captured dequantizations,
    /// where `QConv` adds it.
    BiasOnGrid {
        /// The constant bias.
        bias: Capture,
        /// The convolution's input's dequantization.
        input: Capture,
        /// Its weights' dequantization.
        weights: Capture,
    },
    /// The scales of the captured dequantization, whose zero points are all
    /// zero, in its type.
    Scales {
        /// The dequantization.
        of: Capture,
        /// The axis they vary along.
        along: ScaledAxis,
    },
}

/// The op of a node a template builds.
#[derive(Clone, PartialEq, Eq, Debug)]
pub(crate) enum OpTemplate {
    /// This op.
    Exact(Op),
    /// The op of the node that gives the captured value.
    Of(Capture),
    /// A reshape of a vector of `C` elements to `[C, 1, ..., 1]`, of the
    /// captured value's rank, so it scales that value along its first axis.
    AlongFirstAxisOf(Capture),
    /// A reshape to the captured `leading` value's shape with its last
    /// axis that of the captured `last` value.
    ReshapedLike {
        /// The value whose axes but the last the result keeps.
        leading: Capture,
        /// The value whose last axis the result ends with.
        last: Capture,
    },
    /// The transpose doing `outer`'s transpose after `inner`'s.
    Composed {
        /// The value the first transpose gives.
        inner: Capture,
        /// The value the second gives.
        outer: Capture,
    },
    /// A cast to the captured value's element type.
    CastLike(Capture),
    /// The captured dequantization, of its input read through the captured
    /// transpose of its result.
    DequantizedTransposed {
        /// The dequantization.
        dequantized: Capture,
        /// The transpose reading it.
        transposed: Capture,
    },
    /// A quantized op on the grids of captured quantization nodes.
    Quantized(QuantizedTemplate),
    /// The captured `attention` in the sequence-major layout, its other
    /// attributes the same.
    SequenceMajor {
        /// The attention in the heads layout.
        attention: Capture,
    },
    /// Fused attention scaling its scores by the constant `scale` holds,
    /// with the mask operand `mask`.
    Attention {
        /// The scores' constant factor.
        scale: Capture,
        /// The mask operand.
        mask: AttentionMask,
    },
    /// RMS normalisation of the first operand over its last axis, its
    /// statistics in f32, adding the constant `epsilon` holds.
    RmsNorm {
        /// What is added to the mean square.
        epsilon: Capture,
    },
}

impl Template {
    /// What replaces a match with `bindings` in `graph`; `None`, so the
    /// rule does not apply, if the template reads a capture or an attribute
    /// the match lacks, or builds a node whose type rule refuses it.
    pub(crate) fn resolve(&self, graph: &Graph, bindings: &Bindings) -> Option<Replacement> {
        match self {
            Self::Captured(capture) => bindings.get(capture).copied().map(Replacement::Existing),
            Self::Node { op, operands } => {
                let operands: Vec<Replacement> = operands
                    .iter()
                    .map(|operand| operand.resolve(graph, bindings))
                    .collect::<Option<_>>()?;
                let types: Vec<TensorType> =
                    operands.iter().map(|operand| operand.ty(graph)).collect();
                let op = op.resolve(graph, bindings, &types)?;
                Replacement::node(op, operands, &types)
            }
            Self::Epsilon { of, like } => {
                let Op::BatchNorm(attrs) = producer_op(graph, bindings, of)? else { return None };
                let dtype = graph.value(*bindings.get(like)?).ty().dtype();
                float_tensor(dtype, Shape::scalar(), &[attrs.epsilon.get()])
                    .map(Replacement::Constant)
            }
            Self::BiasOnGrid { bias, input, weights } => {
                bias_on_grid(graph, bindings, [bias, input, weights]).map(Replacement::Constant)
            }
            Self::Scales { of, along } => {
                scales::scales(graph, *bindings.get(of)?, *along).map(Replacement::Constant)
            }
        }
    }
}

/// The constant `bias` quantized onto the grid of the integer sum of the
/// convolution of the dequantized `input` and `weights`, rounded and
/// saturated as `QuantizeLinear` does; `None` if `bias` is not a constant.
fn bias_on_grid(
    graph: &Graph,
    bindings: &Bindings,
    [bias, input, weights]: [&Capture; 3],
) -> Option<HostTensor> {
    let ValueDef::Constant(constant) = graph.value(*bindings.get(bias)?).def() else {
        return None;
    };
    let params = |capture: &Capture| dequantized_params(graph, *bindings.get(capture)?);
    let grid = bias_grid(params(input)?, params(weights)?)?;
    let bias = graph.constant(constant);
    let ty = TensorType::new(DType::I32, bias.shape().clone(), Layout::RowMajor);
    let quantize = Op::Quantize(QuantizeAttrs::new(grid, Overflow::Saturate));
    evaluate_op(&quantize, &[bias], &[&ty]).ok()?.into_iter().next()
}

impl OpTemplate {
    /// The op, for a node reading operands of `types`.
    fn resolve(&self, graph: &Graph, bindings: &Bindings, types: &[TensorType]) -> Option<Op> {
        match self {
            Self::Exact(op) => Some(op.clone()),
            Self::Of(capture) => producer_op(graph, bindings, capture).cloned(),
            Self::AlongFirstAxisOf(capture) => {
                let rank = graph.value(*bindings.get(capture)?).ty().shape().dims().len();
                let length = types.first()?.shape().element_count().get();
                let dims =
                    std::iter::once(length).chain(std::iter::repeat_n(1, rank.checked_sub(1)?));
                Some(Op::Reshape(Shape::new(dims.map(Dim::new).collect()).ok()?))
            }
            Self::ReshapedLike { leading, last } => {
                let dims_of = |capture: &Capture| {
                    Some(graph.value(*bindings.get(capture)?).ty().shape().dims().to_vec())
                };
                let (mut dims, last) = (dims_of(leading)?, *dims_of(last)?.last()?);
                *dims.last_mut()? = last;
                Some(Op::Reshape(Shape::new(dims).ok()?))
            }
            Self::Composed { inner, outer } => composed(graph, bindings, [inner, outer]),
            Self::CastLike(capture) => {
                let dtype = graph.value(*bindings.get(capture)?).ty().dtype();
                Some(Op::Cast(CastAttrs::new(dtype, Overflow::Saturate)))
            }
            Self::DequantizedTransposed { dequantized, transposed } => {
                dequantized_transposed(graph, bindings, [dequantized, transposed])
            }
            Self::Quantized(quantized) => quantized.resolve(graph, bindings),
            Self::SequenceMajor { attention } => {
                let Op::Attention(attrs) = producer_op(graph, bindings, attention)? else {
                    return None;
                };
                let layout = AttentionLayout::SequenceMajor;
                Some(Op::Attention(AttentionAttrs { layout, ..*attrs }))
            }
            Self::Attention { scale, mask } => {
                let scale = constant_scalar(graph, *bindings.get(scale)?)?;
                Some(Op::Attention(fused_attention(scale, *mask)))
            }
            Self::RmsNorm { epsilon } => {
                let last = types.first()?.shape().dims().len().checked_sub(1)?;
                Some(Op::LayerNorm(LayerNormAttrs {
                    kind: LayerNormKind::Rms,
                    axis: Axis::new(last),
                    epsilon: constant_scalar(graph, *bindings.get(epsilon)?)?,
                    stash: StashType::F32,
                }))
            }
        }
    }
}

/// The transpose doing `outer`'s transpose after `inner`'s.
fn composed(graph: &Graph, bindings: &Bindings, [inner, outer]: [&Capture; 2]) -> Option<Op> {
    let (Op::Transpose(first), Op::Transpose(second)) =
        (producer_op(graph, bindings, inner)?, producer_op(graph, bindings, outer)?)
    else {
        return None;
    };
    let permutation =
        second.permutation.iter().map(|axis| first.permutation.get(axis.index()).copied());
    let permutation = permutation.collect::<Option<Vec<Axis>>>()?;
    Some(Op::Transpose(TransposeAttrs { permutation }))
}

/// The dequantization `dequantized`, of its input transposed as
/// `transposed` transposes its result.
fn dequantized_transposed(
    graph: &Graph,
    bindings: &Bindings,
    [dequantized, transposed]: [&Capture; 2],
) -> Option<Op> {
    let (Op::Dequantize(attrs), Op::Transpose(transpose)) =
        (producer_op(graph, bindings, dequantized)?, producer_op(graph, bindings, transposed)?)
    else {
        return None;
    };
    let shape = graph.value(*bindings.get(dequantized)?).ty().shape();
    let params = attrs.params.transposed(shape, &transpose.permutation)?;
    Some(Op::Dequantize(DequantizeAttrs { params, output: attrs.output }))
}

/// The op of the node that gives the captured value.
fn producer_op<'g>(graph: &'g Graph, bindings: &Bindings, capture: &Capture) -> Option<&'g Op> {
    let node = graph.producer(*bindings.get(capture)?)?;
    Some(graph.node(node)?.op())
}

/// `values`, each rounded to the float type `dtype`, as a tensor of
/// `shape`.
fn float_tensor(dtype: DType, shape: Shape, values: &[f32]) -> Option<HostTensor> {
    let values = values.iter().copied();
    let data: TensorData = match dtype {
        DType::F32 => values.collect::<Vec<_>>().into(),
        DType::F16 => values.map(F16::from_f32).collect::<Vec<_>>().into(),
        DType::Bf16 => values.map(Bf16::from_f32).collect::<Vec<_>>().into(),
        _ => return None,
    };
    HostTensor::new(shape, data).ok()
}
