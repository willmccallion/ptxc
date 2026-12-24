//! `GridGuard`: what rules ask of the grids of quantization nodes.

use super::pattern::{Bindings, Capture};
use super::template::{accumulator_scale, dequantized_params, quantized_params};
use ptxc_core::{Affine, DType, Granularity, QuantParams, ZeroPoint};
use ptxc_graph::{Graph, Op, ValueId};

/// The smallest scale whose dequantized values stay normal f32 numbers:
/// an FP8 value is at least 2^-17 apart from zero, and f32's normal range
/// starts at 2^-126.
const SMALLEST_EXACT_SCALE: f32 = 1.0e-30;

/// The largest scale whose dequantized values stay finite: no quantized
/// value exceeds 2^16 from its zero point.
const LARGEST_EXACT_SCALE: f32 = 1.0e30;

/// A condition on a match's quantized values and the grids of its
/// quantization nodes.
#[derive(Clone, PartialEq, Eq, Debug)]
pub(crate) enum GridGuard {
    /// The value's elements are integers.
    IntegerElements(Capture),
    /// The value's elements are 8-bit integers, exact in f16 and bf16.
    ByteElements(Capture),
    /// The value's elements are FP8.
    Fp8Elements(Capture),
    /// The dequantizations giving a convolution's bias, input and weights
    /// put the bias on the grid `QConv` adds it to the integer sum on.
    BiasOnGrid {
        /// The bias's dequantization.
        bias: Capture,
        /// The input's dequantization.
        input: Capture,
        /// The weights' dequantization.
        weights: Capture,
    },
    /// The value is a quantization onto one grid for the whole tensor.
    PerTensorQuantization(Capture),
    /// The `quantized` value is a quantization of the `dequantized` one
    /// onto its own grid, which gives back the dequantized input exactly.
    RoundTrip {
        /// A dequantization to f32.
        dequantized: Capture,
        /// Its quantization.
        quantized: Capture,
    },
}

impl GridGuard {
    /// Whether the guard holds of `bindings` in `graph`. A capture the
    /// pattern did not bind fails it.
    pub(super) fn holds(&self, graph: &Graph, bindings: &Bindings) -> bool {
        let value = |capture: &Capture| bindings.get(capture).copied();
        let dtype = |capture: &Capture| value(capture).map(|found| graph.value(found).ty().dtype());
        match self {
            Self::IntegerElements(capture) => {
                matches!(dtype(capture), Some(DType::I8 | DType::U8 | DType::I32 | DType::I64))
            }
            Self::ByteElements(capture) => {
                matches!(dtype(capture), Some(DType::I8 | DType::U8))
            }
            Self::Fp8Elements(capture) => {
                matches!(dtype(capture), Some(DType::F8E4M3Fn | DType::F8E5M2))
            }
            Self::BiasOnGrid { bias, input, weights } => {
                let params = |capture: &Capture| dequantized_params(graph, value(capture)?);
                match (params(bias), params(input), params(weights)) {
                    (Some(bias), Some(input), Some(weights)) => {
                        is_bias_on_grid(bias, input, weights)
                    }
                    _ => false,
                }
            }
            Self::PerTensorQuantization(capture) => {
                value(capture).is_some_and(|quantized| is_per_tensor_quantization(graph, quantized))
            }
            Self::RoundTrip { dequantized, quantized } => {
                match (value(dequantized), value(quantized)) {
                    (Some(dequantized), Some(quantized)) => {
                        round_trips(graph, dequantized, quantized)
                    }
                    _ => false,
                }
            }
        }
    }
}

/// Whether `value` is a quantization onto one grid for the whole tensor,
/// so it commutes with any movement of the tensor's elements.
fn is_per_tensor_quantization(graph: &Graph, value: ValueId) -> bool {
    quantized_params(graph, value)
        .is_some_and(|params| matches!(params.granularity(), Granularity::PerTensor(_)))
}

/// Whether `quantized`, a quantization of `dequantized`, a dequantization
/// to f32, puts each value back where it came from: both on one grid
/// whose every scale keeps the f32 values normal, so `(x - z) * s / s`
/// rounds back to `x - z`.
fn round_trips(graph: &Graph, dequantized: ValueId, quantized: ValueId) -> bool {
    let Some(Op::Dequantize(attrs)) =
        graph.producer(dequantized).and_then(|node| graph.node(node)).map(ptxc_graph::Node::op)
    else {
        return false;
    };
    let same_grid = quantized_params(graph, quantized) == dequantized_params(graph, dequantized);
    attrs.output == DType::F32 && same_grid && has_exact_scales(&attrs.params)
}

/// Whether every scale of `params` lies where dequantizing onto f32 and
/// dividing back is exact.
fn has_exact_scales(params: &QuantParams) -> bool {
    let exact = |scale: f32| (SMALLEST_EXACT_SCALE..=LARGEST_EXACT_SCALE).contains(&scale);
    match params.granularity() {
        Granularity::PerTensor(map) => exact(map.scale.get()),
        Granularity::PerAxis { maps, .. } => maps.iter().all(|map| exact(map.scale.get())),
    }
}

/// Whether `bias` has zero point 0 and, for each output channel, the scale
/// of `input`'s one map times that channel's weight scale: the grid of the
/// integer sum `QConv` adds it to, as ONNX's `QLinearConv` defines its
/// bias. Its `i32` type is the type rule's to check.
fn is_bias_on_grid(bias: &QuantParams, input: &QuantParams, weights: &QuantParams) -> bool {
    let Granularity::PerTensor(input) = input.granularity() else { return false };
    let (Some(bias_maps), Some(weight_maps)) = (channel_maps(bias), channel_maps(weights)) else {
        return false;
    };
    let channels = bias_maps.len().max(weight_maps.len());
    (0..channels).all(|channel| {
        match (map_of_channel(bias_maps, channel), map_of_channel(weight_maps, channel)) {
            (Some(bias), Some(weights)) => {
                bias.zero_point == ZeroPoint::new(0)
                    && bias.scale == accumulator_scale(*input, weights)
            }
            _ => false,
        }
    })
}

/// The maps of a tensor whose first axis is the output channels: one for
/// all of them, or one per channel.
fn channel_maps(params: &QuantParams) -> Option<&[Affine]> {
    match params.granularity() {
        Granularity::PerTensor(map) => Some(std::slice::from_ref(map)),
        Granularity::PerAxis { axis, maps } => (axis.index() == 0).then_some(maps.as_slice()),
    }
}

/// The map of `channel`, from one map for all channels or one per channel.
fn map_of_channel(maps: &[Affine], channel: usize) -> Option<Affine> {
    match maps {
        [map] => Some(*map),
        maps => maps.get(channel).copied(),
    }
}
