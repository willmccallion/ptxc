//! The quantized ops QDQ folding builds, from the quantization nodes a
//! pattern captured.

use super::producer_op;
use crate::rewrite::pattern::{Bindings, Capture};
use ptxc_core::{Affine, Axis, Granularity, QuantDType, QuantParams, Scale, ZeroPoint};
use ptxc_graph::{Graph, Op, Orientation, QConvAttrs, QMatMulAttrs, QuantizedOutput, ValueId};

/// A quantized op on the grids of the quantization nodes a pattern
/// captured.
#[derive(Clone, PartialEq, Eq, Debug)]
pub(crate) enum QuantizedTemplate {
    /// `QMatMul` of two dequantized operands, giving the captured float
    /// result's type (D72).
    Product {
        /// The left operand.
        a: ProductOperand,
        /// The right operand.
        b: ProductOperand,
        /// The float product.
        result: Capture,
    },
    /// The captured float-result `QMatMul`, requantized onto the grid of
    /// the captured quantization.
    Requantized {
        /// The float-result `QMatMul`'s output.
        product: Capture,
        /// The quantization's output.
        quantized: Capture,
    },
    /// `QConv` with the captured convolution's geometry, on the grids of
    /// its input's and weights' dequantizations, giving the convolution's
    /// float result: the dequantized convolution.
    FloatConv {
        /// The convolution's output.
        conv: Capture,
        /// The input's dequantization.
        input: Capture,
        /// The weights' dequantization.
        weights: Capture,
    },
    /// `QConv` with the captured convolution's geometry, on the grids of
    /// its input's and weights' dequantizations and of the quantization of
    /// its result.
    Conv {
        /// The convolution's output.
        conv: Capture,
        /// The input's dequantization.
        input: Capture,
        /// The weights' dequantization.
        weights: Capture,
        /// The quantization's output.
        quantized: Capture,
    },
}

/// A dequantized matrix a quantized product reads, and whether it reads it
/// transposed, as `Gemm` may.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) struct ProductOperand {
    /// The matrix's dequantization.
    pub(crate) dequantized: Capture,
    /// How the product reads it.
    pub(crate) orientation: Orientation,
}

impl QuantizedTemplate {
    /// The op, if the captured values come from the ops it reads.
    pub(super) fn resolve(&self, graph: &Graph, bindings: &Bindings) -> Option<Op> {
        let value = |capture: &Capture| bindings.get(capture).copied();
        let dequantized = |capture: &Capture| dequantized_params(graph, value(capture)?).cloned();
        let quantized = |capture: &Capture| quantized_params(graph, value(capture)?).cloned();
        let operand = |operand: &ProductOperand| {
            let params = dequantized(&operand.dequantized)?;
            match operand.orientation {
                Orientation::AsIs => Some(params),
                Orientation::Transposed => transposed(&params),
            }
        };
        match self {
            Self::Product { a, b, result } => {
                let dtype = graph.value(*bindings.get(result)?).ty().dtype();
                Some(Op::QMatMul(QMatMulAttrs {
                    a: operand(a)?,
                    b: operand(b)?,
                    output: QuantizedOutput::Float(dtype),
                }))
            }
            Self::Requantized { product, quantized: grid } => {
                let Op::QMatMul(QMatMulAttrs { a, b, output: QuantizedOutput::Float(_) }) =
                    producer_op(graph, bindings, product)?
                else {
                    return None;
                };
                let output = QuantizedOutput::Quantized(quantized(grid)?);
                Some(Op::QMatMul(QMatMulAttrs { a: a.clone(), b: b.clone(), output }))
            }
            Self::FloatConv { conv, input, weights } => {
                let Op::Conv(geometry) = producer_op(graph, bindings, conv)? else { return None };
                let dtype = graph.value(value(conv)?).ty().dtype();
                Some(Op::QConv(QConvAttrs {
                    conv: geometry.clone(),
                    input: dequantized(input)?,
                    weights: dequantized(weights)?,
                    output: QuantizedOutput::Float(dtype),
                }))
            }
            Self::Conv { conv, input, weights, quantized: grid } => {
                let Op::Conv(geometry) = producer_op(graph, bindings, conv)? else { return None };
                Some(Op::QConv(QConvAttrs {
                    conv: geometry.clone(),
                    input: dequantized(input)?,
                    weights: dequantized(weights)?,
                    output: QuantizedOutput::Quantized(quantized(grid)?),
                }))
            }
        }
    }
}

/// The step of a convolution's integer sum: its input's step times its
/// weights'.
pub(crate) fn accumulator_scale(input: Affine, weights: Affine) -> Scale {
    Scale::new(input.scale.get() * weights.scale.get())
}

/// The `i32` grid of the integer sum of a convolution of `input`, on one
/// map, and `weights`, on one map or one per output channel: zero point 0
/// and the sum's step for each channel, as ONNX's `QLinearConv` defines
/// its bias.
pub(crate) fn bias_grid(input: &QuantParams, weights: &QuantParams) -> Option<QuantParams> {
    let Granularity::PerTensor(input) = input.granularity() else { return None };
    let on_grid = |weights: &Affine| Affine {
        scale: accumulator_scale(*input, *weights),
        zero_point: ZeroPoint::new(0),
    };
    let granularity = match weights.granularity() {
        Granularity::PerTensor(map) => Granularity::PerTensor(on_grid(map)),
        Granularity::PerAxis { axis, maps } if axis.index() == 0 => {
            Granularity::PerAxis { axis: *axis, maps: maps.iter().map(on_grid).collect() }
        }
        Granularity::PerAxis { .. } | Granularity::PerBlock(_) => return None,
    };
    QuantParams::new(QuantDType::I32, granularity).ok()
}

/// The grid of the dequantization that gives `value`.
pub(crate) fn dequantized_params(graph: &Graph, value: ValueId) -> Option<&QuantParams> {
    match graph.node(graph.producer(value)?)?.op() {
        Op::Dequantize(attrs) => Some(&attrs.params),
        _ => None,
    }
}

/// The grid of the quantization that gives `value`.
pub(crate) fn quantized_params(graph: &Graph, value: ValueId) -> Option<&QuantParams> {
    match graph.node(graph.producer(value)?)?.op() {
        Op::Quantize(attrs) => Some(attrs.params()),
        _ => None,
    }
}

/// The grid of a matrix's transpose: maps varying along one axis vary
/// along the other.
fn transposed(params: &QuantParams) -> Option<QuantParams> {
    permuted(params, &[Axis::new(1), Axis::new(0)])
}

/// The grid of a tensor's transpose by `permutation`, whose maps vary along
/// the axis their own is moved to; `None` for maps that vary by block, whose
/// order the transpose changes.
pub(super) fn permuted(params: &QuantParams, permutation: &[Axis]) -> Option<QuantParams> {
    let granularity = match params.granularity() {
        Granularity::PerTensor(map) => Granularity::PerTensor(*map),
        Granularity::PerAxis { axis, maps } => {
            let moved = Axis::new(permutation.iter().position(|source| source == axis)?);
            Granularity::PerAxis { axis: moved, maps: maps.clone() }
        }
        Granularity::PerBlock(_) => return None,
    };
    QuantParams::new(params.dtype(), granularity).ok()
}

#[cfg(test)]
#[allow(clippy::unwrap_used, reason = "test code: a panic is a test failure")]
mod tests {
    use super::bias_grid;
    use ptxc_core::{Affine, Axis, Granularity, QuantDType, QuantParams, Scale, ZeroPoint};

    fn affine(scale: f32) -> Affine {
        Affine { scale: Scale::new(scale), zero_point: ZeroPoint::new(0) }
    }

    fn per_axis(axis: usize) -> QuantParams {
        let maps = vec![affine(0.5), affine(0.25)];
        QuantParams::new(QuantDType::I8, Granularity::PerAxis { axis: Axis::new(axis), maps })
            .unwrap()
    }

    #[test]
    fn a_bias_is_on_the_sum_s_grid_per_output_channel_and_on_none_per_input_channel() {
        let input =
            QuantParams::new(QuantDType::U8, Granularity::PerTensor(affine(0.125))).unwrap();

        let per_output = bias_grid(&input, &per_axis(0)).unwrap();

        let expected = Granularity::PerAxis {
            axis: Axis::new(0),
            maps: vec![affine(0.0625), affine(0.031_25)],
        };
        assert_eq!(per_output.granularity(), &expected);
        assert_eq!(bias_grid(&input, &per_axis(1)), None);
    }
}
