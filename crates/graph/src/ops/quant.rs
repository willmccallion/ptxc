//! Quantize, dequantize and quantized-compute ops.

use super::accepts::Accepts;
use super::conv::{ConvAttrs, check_bias};
use super::matmul::matmul_shape;
use super::{TypeError, TypeRule, exact_operands, operands_with_optional, require_dtype};
use crate::tensor_type::{Layout, TensorType};
use ptxc_core::float::Overflow;
use ptxc_core::{Axis, DType, Granularity, QuantDType, QuantParams};

/// ONNX `QuantizeLinear`: a float tensor rounded onto `params`' grid. The
/// scales and zero points are constants at import, so they are attributes.
#[derive(Clone, PartialEq, Eq, Hash, Debug)]
pub struct QuantizeAttrs {
    params: QuantParams,
    overflow: Overflow,
}

impl QuantizeAttrs {
    /// Quantization onto `params`. `overflow` is ONNX's `saturate`, which
    /// only affects FP8 targets; for integer targets it is normalised to
    /// `Saturate`, as integer quantization always saturates.
    pub const fn new(params: QuantParams, overflow: Overflow) -> Self {
        let overflow = match params.dtype() {
            QuantDType::F8E4M3Fn | QuantDType::F8E5M2 => overflow,
            QuantDType::I4 | QuantDType::I8 | QuantDType::U8 | QuantDType::I32 => {
                Overflow::Saturate
            }
        };
        Self { params, overflow }
    }

    /// The target grid.
    pub const fn params(&self) -> &QuantParams {
        &self.params
    }

    /// What an out-of-range value becomes in an FP8 target.
    pub const fn overflow(&self) -> Overflow {
        self.overflow
    }
}

impl TypeRule for QuantizeAttrs {
    fn infer(&self, operands: &[&TensorType]) -> Result<Vec<TensorType>, TypeError> {
        let [input] = exact_operands(operands)?;
        Accepts::Float.check(input.dtype())?;
        let dtype = quantized_dtype(&self.params)?;
        check_params(&self.params, input)?;
        Ok(vec![TensorType::new(dtype, input.shape().clone(), Layout::RowMajor)])
    }
}

/// ONNX `DequantizeLinear`: a quantized tensor mapped back to `output`, a
/// float type. ONNX takes `output` from the scale tensor's type or
/// `output_dtype`; scales here are always f32, so it is recorded.
#[derive(Clone, PartialEq, Eq, Hash, Debug)]
pub struct DequantizeAttrs {
    /// The grid the input is on. `I32` is allowed: QDQ models store biases
    /// that way.
    pub params: QuantParams,
    /// The float element type of the result.
    pub output: DType,
}

impl TypeRule for DequantizeAttrs {
    fn infer(&self, operands: &[&TensorType]) -> Result<Vec<TensorType>, TypeError> {
        let [input] = exact_operands(operands)?;
        require_dtype(self.params.dtype().dtype(), input)?;
        Accepts::Float.check(self.output)?;
        check_params(&self.params, input)?;
        Ok(vec![TensorType::new(self.output, input.shape().clone(), Layout::RowMajor)])
    }
}

/// A matrix product on quantized operands, as ONNX `QLinearMatMul` and the
/// `Dequantize -> MatMul [-> Quantize]` chains QDQ folding (M4) turns into
/// it. Shapes follow `MatMul`.
#[derive(Clone, PartialEq, Eq, Hash, Debug)]
pub struct QMatMulAttrs {
    /// The left operand's grid.
    pub a: QuantParams,
    /// The right operand's grid.
    pub b: QuantParams,
    /// What the product gives.
    pub output: QuantizedOutput,
}

/// What a quantized product or convolution gives (D72).
#[derive(Clone, PartialEq, Eq, Hash, Debug)]
pub enum QuantizedOutput {
    /// The result requantized onto this grid, as `QLinearMatMul` and
    /// `QLinearConv` give it, from operands on integer grids.
    Quantized(QuantParams),
    /// The dequantized result in this float type, as `Dequantize` before
    /// `MatMul` or `Conv` gives it, from operands both on integer grids or
    /// both on FP8 ones.
    Float(DType),
}

impl TypeRule for QMatMulAttrs {
    /// As ONNX `QLinearMatMul`: `a`'s maps may vary by row and `b`'s by
    /// column, which the sum over the inner axis leaves constant; a
    /// quantized result has one map.
    fn infer(&self, operands: &[&TensorType]) -> Result<Vec<TensorType>, TypeError> {
        let [a, b] = exact_operands(operands)?;
        for (operand, params) in [(a, &self.a), (b, &self.b)] {
            check_quantized_operand(operand, params)?;
        }
        let rank = |operand: &TensorType| operand.shape().rank().get();
        check_varies_only_along(&self.a, rank(a).checked_sub(2).map(Axis::new))?;
        check_varies_only_along(&self.b, (rank(b) >= 2).then(|| Axis::new(rank(b) - 1)))?;
        let shape = matmul_shape(a.shape(), b.shape())?;
        let [a_fp8, b_fp8] = [&self.a, &self.b].map(|params| is_fp8(params.dtype()));
        match &self.output {
            QuantizedOutput::Quantized(params) => {
                if a_fp8 || b_fp8 {
                    let fp8 = if a_fp8 { a } else { b };
                    return Err(TypeError::UnsupportedDType(fp8.dtype()));
                }
                check_varies_only_along(params, None)?;
                let result = TensorType::new(product_dtype(params)?, shape, Layout::RowMajor);
                check_params(params, &result)?;
                Ok(vec![result])
            }
            QuantizedOutput::Float(dtype) => {
                if a_fp8 != b_fp8 {
                    return Err(TypeError::UnsupportedDType(b.dtype()));
                }
                Accepts::Float.check(*dtype)?;
                Ok(vec![TensorType::new(*dtype, shape, Layout::RowMajor)])
            }
        }
    }
}

/// Whether `dtype` is an FP8 grid.
const fn is_fp8(dtype: QuantDType) -> bool {
    matches!(dtype, QuantDType::F8E4M3Fn | QuantDType::F8E5M2)
}

/// A convolution on quantized operands, as ONNX `QLinearConv` and the
/// chains QDQ folding turns into it.
///
/// It gives a quantized result from integer operands, or a float one, the
/// dequantized convolution, from integer or FP8 ones.
///
/// A quantized result's optional bias is `i32`, on the grid of the input
/// scale times the weight scale with zero point 0; a float result's is of
/// its type, added after the scales. Shapes follow `Conv`.
#[derive(Clone, PartialEq, Eq, Hash, Debug)]
pub struct QConvAttrs {
    /// The convolution's geometry.
    pub conv: ConvAttrs,
    /// The input's grid.
    pub input: QuantParams,
    /// The weights' grid; per output channel is usual.
    pub weights: QuantParams,
    /// What the convolution gives.
    pub output: QuantizedOutput,
}

impl TypeRule for QConvAttrs {
    fn infer(&self, operands: &[&TensorType]) -> Result<Vec<TensorType>, TypeError> {
        let ([input, weights], bias) = operands_with_optional(operands)?;
        for (operand, params) in [(input, &self.input), (weights, &self.weights)] {
            check_quantized_operand(operand, params)?;
        }
        check_varies_only_along(&self.input, None)?;
        check_varies_only_along(&self.weights, Some(Axis::new(0)))?;
        let shape = self.conv.output_shape(input.shape(), weights.shape())?;
        let channels = shape.dims()[1];
        let [input_fp8, weights_fp8] = [&self.input, &self.weights].map(|p| is_fp8(p.dtype()));
        let (result, bias_dtype) = match &self.output {
            QuantizedOutput::Quantized(params) => {
                if input_fp8 || weights_fp8 {
                    let fp8 = if input_fp8 { input } else { weights };
                    return Err(TypeError::UnsupportedDType(fp8.dtype()));
                }
                check_varies_only_along(params, None)?;
                let result = TensorType::new(product_dtype(params)?, shape, Layout::RowMajor);
                check_params(params, &result)?;
                (result, DType::I32)
            }
            QuantizedOutput::Float(dtype) => {
                if input_fp8 != weights_fp8 {
                    return Err(TypeError::UnsupportedDType(weights.dtype()));
                }
                Accepts::Float.check(*dtype)?;
                (TensorType::new(*dtype, shape, Layout::RowMajor), *dtype)
            }
        };
        if let Some(bias) = bias {
            check_bias(bias, bias_dtype, channels)?;
        }
        Ok(vec![result])
    }
}

/// The element type of a quantized result, which ONNX never makes `i32`.
const fn quantized_dtype(params: &QuantParams) -> Result<DType, TypeError> {
    match params.dtype() {
        QuantDType::I32 => Err(TypeError::UnsupportedDType(DType::I32)),
        dtype => Ok(dtype.dtype()),
    }
}

/// The element type of a quantized product's operand or result on `params`,
/// 8 bits wide as `QLinearMatMul` and `QLinearConv` take them.
const fn product_dtype(params: &QuantParams) -> Result<DType, TypeError> {
    match params.dtype() {
        QuantDType::I4 | QuantDType::I32 => {
            Err(TypeError::UnsupportedDType(params.dtype().dtype()))
        }
        dtype => Ok(dtype.dtype()),
    }
}

/// Checks that `operand`, a quantized product's, is on `params`' grid.
fn check_quantized_operand(operand: &TensorType, params: &QuantParams) -> Result<(), TypeError> {
    require_dtype(product_dtype(params)?, operand)?;
    check_params(params, operand)
}

/// Checks that `params` has one map, or maps varying only along `allowed`.
fn check_varies_only_along(params: &QuantParams, allowed: Option<Axis>) -> Result<(), TypeError> {
    match params.granularity() {
        Granularity::PerTensor(_) => Ok(()),
        Granularity::PerAxis { axis, .. } if Some(*axis) == allowed => Ok(()),
        Granularity::PerAxis { axis, .. } => Err(TypeError::QuantAxis(*axis)),
        Granularity::PerBlock(_) => Err(TypeError::QuantBlocks),
    }
}

/// Checks that parameters varying along an axis name one of `operand`, and
/// that there is one map for each group of its elements that shares one.
fn check_params(params: &QuantParams, operand: &TensorType) -> Result<(), TypeError> {
    let (granularity, shape) = (params.granularity(), operand.shape());
    let axis = match granularity {
        Granularity::PerTensor(_) => return Ok(()),
        Granularity::PerAxis { axis, .. } => *axis,
        Granularity::PerBlock(blocks) => blocks.axis,
    };
    let out_of_range = TypeError::AxisOutOfRange { axis, rank: shape.rank() };
    let expected = granularity.maps_shape(shape).ok_or(out_of_range)?.element_count();
    let maps = granularity.maps().len();
    if usize::try_from(expected.get()) == Ok(maps) {
        Ok(())
    } else {
        Err(TypeError::QuantMapCount { axis, expected, maps })
    }
}
