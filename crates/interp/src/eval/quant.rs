//! Quantization exactly as ONNX defines it (D19): `QuantizeLinear`,
//! `DequantizeLinear`, `QLinearMatMul` and `QLinearConv`.

use super::conv::Convolution;
use super::matmul::Batched;
use crate::error::{InterpError, Malformed};
use crate::eval::first;
use crate::extents::Extents;
use crate::numeric::{
    Elements, floats, int_to_f32, int_to_f64, saturate_ints, store_floats, store_wide, truncate,
    widen,
};
use ptxc_core::float::Overflow;
use ptxc_core::{Affine, DType, Granularity, HostTensor, QuantParams, Shape, TensorData};
use ptxc_graph::{
    DequantizeAttrs, QConvAttrs, QMatMulAttrs, QuantizeAttrs, QuantizedOutput, TensorType,
};

/// The single map of a per-tensor grid.
fn per_tensor(params: &QuantParams) -> Result<Affine, InterpError> {
    match params.granularity() {
        Granularity::PerTensor(map) => Ok(*map),
        Granularity::PerAxis { .. } | Granularity::PerBlock(_) => {
            Err(Malformed::Granularity.into())
        }
    }
}

/// The map of each element of a tensor of `shape`, in row-major order.
fn maps(params: &QuantParams, shape: &Shape) -> Result<Vec<Affine>, InterpError> {
    let extents = Extents::of(shape)?;
    let granularity = params.granularity();
    Ok(match granularity {
        Granularity::PerTensor(map) => vec![*map; extents.count()],
        Granularity::PerAxis { axis, maps } => {
            extents.indices().map(|index| maps[index[axis.index()]]).collect()
        }
        Granularity::PerBlock(blocks) => {
            let grid = granularity.maps_shape(shape).ok_or(Malformed::Granularity)?;
            let grid = Extents::of(&grid)?;
            let elements = blocks.block.get();
            let block =
                usize::try_from(elements).map_err(|_| InterpError::TooLarge { elements })?;
            let map_at = |mut index: Vec<usize>| {
                index[blocks.axis.index()] /= block;
                blocks.maps[grid.offset(&index)]
            };
            extents.indices().map(map_at).collect()
        }
    })
}

const fn is_fp8(dtype: DType) -> bool {
    matches!(dtype, DType::F8E4M3Fn | DType::F8E5M2)
}

/// Integer results rounded half to even and saturated to the grid's type.
fn store_grid(values: &[f64], dtype: DType) -> Result<TensorData, InterpError> {
    saturate_ints(&values.iter().map(|&v| truncate(v.round_ties_even())).collect::<Vec<_>>(), dtype)
}

/// `QuantizeLinear`: `saturate(round(x / scale) + zero_point)`, the quotient
/// in f32 and rounded half to even. FP8 targets cast `x / scale`, as
/// `saturate` says.
pub(super) fn quantize(
    attrs: &QuantizeAttrs,
    operands: &[&HostTensor],
) -> Result<TensorData, InterpError> {
    let input = first(operands)?;
    let values = floats(input.data())?;
    let maps = maps(attrs.params(), input.shape())?;
    let dtype = attrs.params().dtype().dtype();
    let quotients: Vec<f32> =
        values.iter().zip(&maps).map(|(&x, map)| x / map.scale.get()).collect();
    if is_fp8(dtype) {
        return store_floats(&quotients, dtype, attrs.overflow());
    }
    let shifted: Vec<f64> = quotients
        .iter()
        .zip(&maps)
        .map(|(&q, map)| f64::from(q.round_ties_even()) + f64::from(map.zero_point.get()))
        .collect();
    store_grid(&shifted, dtype)
}

/// `DequantizeLinear`: `(x - zero_point) * scale`, the subtraction exact
/// and the product in f32.
pub(super) fn dequantize(
    attrs: &DequantizeAttrs,
    operands: &[&HostTensor],
) -> Result<TensorData, InterpError> {
    let input = first(operands)?;
    let maps = maps(&attrs.params, input.shape())?;
    let products: Vec<f32> = match widen(input.data()) {
        Elements::Int(values) => values
            .iter()
            .zip(&maps)
            .map(|(&x, map)| int_to_f32(x - i64::from(map.zero_point.get())) * map.scale.get())
            .collect(),
        Elements::Float(values) => {
            values.iter().zip(&maps).map(|(&x, map)| x * map.scale.get()).collect()
        }
        Elements::Bool(_) => return Err(Malformed::DType(input.dtype()).into()),
    };
    store_floats(&products, attrs.output, Overflow::NonFinite)
}

/// A quantized operand's elements minus their zero points, exactly.
fn centered(tensor: &HostTensor, params: &QuantParams) -> Result<Vec<i64>, InterpError> {
    let maps = maps(params, tensor.shape())?;
    match widen(tensor.data()) {
        Elements::Int(values) => Ok(values
            .iter()
            .zip(&maps)
            .map(|(&x, map)| x - i64::from(map.zero_point.get()))
            .collect()),
        _ => Err(Malformed::DType(tensor.dtype()).into()),
    }
}

/// An exact integer sum rescaled onto the output grid, as ONNX's reference
/// computes it: the multiplier `a_scale * b_scale / y_scale` in f32, the
/// product in f64, then the zero point added after rounding.
fn requantize(sum: i64, a: Affine, b: Affine, y: Affine) -> f64 {
    let multiplier = a.scale.get() * b.scale.get() / y.scale.get();
    (int_to_f64(sum) * f64::from(multiplier)).round_ties_even() + f64::from(y.zero_point.get())
}

/// The map for each of `extent` indices along the one axis a grid may vary
/// along, which the op's type rule fixes.
fn maps_along(params: &QuantParams, extent: usize) -> Result<Vec<Affine>, InterpError> {
    match params.granularity() {
        Granularity::PerTensor(map) => Ok(vec![*map; extent]),
        Granularity::PerAxis { maps, .. } => Ok(maps.clone()),
        Granularity::PerBlock(_) => Err(Malformed::Granularity.into()),
    }
}

/// A quantized matmul; `a`'s maps may vary by row and `b`'s by column. A
/// quantized result is the exact integer sum requantized, as
/// `QLinearMatMul`; a float one is the exact sum times both scales in f64,
/// rounded once into its type: the dequantized product.
pub(super) fn qmatmul(
    attrs: &QMatMulAttrs,
    operands: &[&HostTensor],
    output: &TensorType,
) -> Result<TensorData, InterpError> {
    let [lhs, rhs] = operands else { return Err(Malformed::Operands.into()) };
    let (lhs_extents, rhs_extents) = (Extents::of(lhs.shape())?, Extents::of(rhs.shape())?);
    let batched = Batched::of(&lhs_extents, &rhs_extents);
    let (row_count, column_count) = (batched.rows, batched.columns);
    let (rows, columns) = (maps_along(&attrs.a, row_count)?, maps_along(&attrs.b, column_count)?);
    let maps_at =
        |flat: usize| (rows[flat / column_count % row_count], columns[flat % column_count]);
    match &attrs.output {
        QuantizedOutput::Quantized(grid) => {
            let output_map = per_tensor(grid)?;
            let (left, right) = (centered(lhs, &attrs.a)?, centered(rhs, &attrs.b)?);
            let sums = batched.products(&left, &right, 0, |x, w, acc| x * w + acc);
            let scaled: Vec<f64> = sums
                .iter()
                .enumerate()
                .map(|(flat, &sum)| {
                    let (a, b) = maps_at(flat);
                    requantize(sum, a, b, output_map)
                })
                .collect();
            store_grid(&scaled, output.dtype())
        }
        QuantizedOutput::Float(dtype) => {
            let (left, right) = (real_centered(lhs, &attrs.a)?, real_centered(rhs, &attrs.b)?);
            let sums = batched.products(&left, &right, 0.0, f64::mul_add);
            let real: Vec<f64> = sums
                .iter()
                .enumerate()
                .map(|(flat, &sum)| {
                    let (a, b) = maps_at(flat);
                    sum * f64::from(a.scale.get()) * f64::from(b.scale.get())
                })
                .collect();
            store_wide(&real, *dtype)
        }
    }
}

/// A quantized operand's elements minus their zero points as f64: exactly,
/// whether integers or FP8 values, whose zero points are 0.
fn real_centered(tensor: &HostTensor, params: &QuantParams) -> Result<Vec<f64>, InterpError> {
    match widen(tensor.data()) {
        Elements::Float(values) => Ok(values.into_iter().map(f64::from).collect()),
        Elements::Int(_) => Ok(centered(tensor, params)?.into_iter().map(int_to_f64).collect()),
        Elements::Bool(_) => Err(Malformed::DType(tensor.dtype()).into()),
    }
}

/// A quantized convolution. A quantized result is the integer convolution
/// plus the i32 bias, rescaled per output channel, as `QLinearConv`; a float
/// one is the exact convolution of the dequantized operands, times the
/// scales in f64, plus the float bias, rounded once into its type.
pub(super) fn qconv(
    attrs: &QConvAttrs,
    operands: &[&HostTensor],
    output: &TensorType,
) -> Result<TensorData, InterpError> {
    let (x, w, bias) = match operands {
        [x, w] => (x, w, None),
        [x, w, b] => (x, w, Some(widen(b.data()))),
        _ => return Err(Malformed::Operands.into()),
    };
    let convolution = Convolution::of(&attrs.conv.axes, attrs.conv.groups.get(), x, w, output)?;
    let (channels, count) = (convolution.output().strides()[1], convolution.output().dims()[1]);
    let input = per_tensor(&attrs.input)?;
    let weights = maps_along(&attrs.weights, count)?;
    let channel = |flat: usize| flat / channels % count;
    match &attrs.output {
        QuantizedOutput::Quantized(grid) => {
            let bias = bias.map(integer_bias).transpose()?;
            let (x, w) = (centered(x, &attrs.input)?, centered(w, &attrs.weights)?);
            let sums = convolution.convolve(&x, &w, 0, |a, b, acc| a * b + acc);
            let y = per_tensor(grid)?;
            let scaled: Vec<f64> = sums
                .iter()
                .enumerate()
                .map(|(flat, &sum)| {
                    let at = channel(flat);
                    let biased = sum + bias.as_ref().map_or(0, |b| b[at]);
                    requantize(biased, input, weights[at], y)
                })
                .collect();
            store_grid(&scaled, output.dtype())
        }
        QuantizedOutput::Float(dtype) => {
            let bias = bias.map(|bias| float_bias(bias, *dtype)).transpose()?;
            let (x, w) = (real_centered(x, &attrs.input)?, real_centered(w, &attrs.weights)?);
            let sums = convolution.convolve(&x, &w, 0.0, f64::mul_add);
            let real: Vec<f64> = sums
                .iter()
                .enumerate()
                .map(|(flat, &sum)| {
                    let at = channel(flat);
                    let scale = f64::from(input.scale.get()) * f64::from(weights[at].scale.get());
                    sum.mul_add(scale, bias.as_ref().map_or(0.0, |b| f64::from(b[at])))
                })
                .collect();
            store_wide(&real, *dtype)
        }
    }
}

/// A quantized result's bias: integers, as its `i32` type gives them.
fn integer_bias(bias: Elements) -> Result<Vec<i64>, InterpError> {
    match bias {
        Elements::Int(values) => Ok(values),
        Elements::Float(_) | Elements::Bool(_) => Err(Malformed::DType(DType::I32).into()),
    }
}

/// A float result's bias, of `dtype`: floats.
fn float_bias(bias: Elements, dtype: DType) -> Result<Vec<f32>, InterpError> {
    match bias {
        Elements::Float(values) => Ok(values),
        Elements::Int(_) | Elements::Bool(_) => Err(Malformed::DType(dtype).into()),
    }
}
