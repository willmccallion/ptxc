//! `QuantizeLinear`, `DequantizeLinear`, `QLinearMatMul` and `QLinearConv`,
//! as ONNX defines them (D19). Per-axis scales and zero points are tables
//! the stages read (D46).

use super::NodeContext;
use super::conv::{Products, convolved, geometry};
use super::matmul::{dims, product_reads};
use super::quant_requantize::{Multipliers, requantized};
use super::quant_sum::{IntegerSum, centered};
use crate::builder::{GroupBuilder, Operand, StageBuilder};
use crate::compose::{add, div, f32, max, min, mul, sub, unary};
use crate::error::LowerError;
use crate::precision::{convert, promote};
use crate::stage::{Binding, LoweredGroup, TableId};
use ptxc_core::{Axis, BlockSize, DType, Granularity, HostTensor, QuantParams};
use ptxc_graph::{
    DequantizeAttrs, QConvAttrs, QMatMulAttrs, QuantizeAttrs, QuantizedOutput, ValueId,
};
use ptxc_loop::{ExprId, ReduceOp, Scalar, TensorExpr, UnaryOp};

/// Where a grid's scale and zero point come from: one map, inlined as
/// constants, or a map per index along some axes, read from tables.
enum Maps {
    Single { scale: f32, zero_point: i64 },
    Tables { scale: TableId, zero_point: TableId, axes: Vec<TableAxis> },
}

/// An axis of a grid's tables: the tensor's axis it follows, by element or
/// by block.
#[derive(Clone, Copy)]
struct TableAxis {
    axis: Axis,
    block: Option<BlockSize>,
}

/// One element's map: its f32 scale and `i32` zero point.
pub(super) struct Map {
    pub(super) scale: TensorExpr,
    pub(super) zero_point: TensorExpr,
}

impl Maps {
    /// The maps of `params`, the grid `value` is on, as tables in `group` if
    /// there are several.
    fn of(
        cx: &NodeContext<'_>,
        group: &mut GroupBuilder<'_>,
        (params, value): (&QuantParams, ValueId),
    ) -> Result<Self, LowerError> {
        let granularity = params.granularity();
        let shape = cx.graph.value(value).ty().shape();
        let axes = match granularity {
            Granularity::PerTensor(map) => {
                let (scale, zero_point) = (map.scale.get(), i64::from(map.zero_point.get()));
                return Ok(Self::Single { scale, zero_point });
            }
            Granularity::PerAxis { axis, .. } => vec![TableAxis { axis: *axis, block: None }],
            Granularity::PerBlock(blocks) => {
                let block_of = |axis| (axis == blocks.axis).then_some(blocks.block);
                let axes = shape.rank().axes();
                axes.map(|axis| TableAxis { axis, block: block_of(axis) }).collect()
            }
        };
        let maps = granularity.maps();
        let scales: Vec<f32> = maps.iter().map(|map| map.scale.get()).collect();
        let zero_points: Vec<i32> = maps.iter().map(|map| map.zero_point.get()).collect();
        let misfit = || LowerError::Operands(cx.id);
        let maps_shape = granularity.maps_shape(shape).ok_or_else(misfit)?;
        let mut table = |elements| -> Result<TableId, LowerError> {
            let tensor = HostTensor::new(maps_shape.clone(), elements).map_err(|_| misfit())?;
            Ok(group.table(tensor))
        };
        Ok(Self::Tables {
            scale: table(scales.into())?,
            zero_point: table(zero_points.into())?,
            axes,
        })
    }

    /// The zero point of a single map, which a padded tap of a quantized
    /// convolution's input reads, so it centres to zero.
    const fn single_zero_point(&self) -> Option<i64> {
        match *self {
            Self::Single { zero_point, .. } => Some(zero_point),
            Self::Tables { .. } => None,
        }
    }

    /// The map of the element whose index along each axis the maps vary
    /// along is `along(axis)`; a single map needs none.
    fn at(
        &self,
        stage: &mut StageBuilder<'_>,
        along: impl Fn(Axis) -> Option<ExprId>,
    ) -> Option<Map> {
        Some(match self {
            Self::Single { scale, zero_point } => Map {
                scale: f32(*scale),
                zero_point: TensorExpr::Const(Scalar::int(DType::I32, *zero_point)?),
            },
            Self::Tables { scale, zero_point, axes } => {
                let index = axes
                    .iter()
                    .map(|table| table.index(stage, along(table.axis)?))
                    .collect::<Option<Vec<ExprId>>>()?;
                Map {
                    scale: stage.load(Binding::Table(*scale), index.clone()).expr,
                    zero_point: stage.load(Binding::Table(*zero_point), index).expr,
                }
            }
        })
    }
}

impl TableAxis {
    /// The table's index at `element` along the tensor's axis.
    fn index(self, stage: &mut StageBuilder<'_>, element: ExprId) -> Option<ExprId> {
        let Some(block) = self.block else { return Some(element) };
        let block = stage.constant(i64::try_from(block.get()).ok()?);
        Some(stage.exprs().floor_div(element, block))
    }
}

/// `rounded + zero_point`, an integral f32 plus an `i32`, saturated to the
/// 8-bit grid type `dtype`. NaN becomes 0, as the reference's truncation of
/// NaN does. The sum converts to `i32`, saturating past it, and clamps
/// there: 32-bit arithmetic the GPU runs natively, where `i64` takes
/// several instructions each (D140).
pub(super) fn on_grid(
    rounded: TensorExpr,
    zero_point: TensorExpr,
    dtype: DType,
) -> Option<TensorExpr> {
    let (lowest, highest) = match dtype {
        DType::I8 => (i32::from(i8::MIN), i32::from(i8::MAX)),
        DType::U8 => (0, i32::from(u8::MAX)),
        _ => return None,
    };
    // NOTE: the reference adds the zero point in f64; f32 is exact here,
    // as any sum past 2^24 saturates an 8-bit grid either way.
    let shifted = add(rounded, convert(zero_point, DType::I32, DType::F32));
    let integral = convert(shifted, DType::F32, DType::I32);
    let bound = |value: i32| Some(TensorExpr::Const(Scalar::int(DType::I32, i64::from(value))?));
    let saturated = min(max(integral, bound(lowest)?), bound(highest)?);
    Some(convert(saturated, DType::I32, dtype))
}

pub(super) fn round(value: TensorExpr) -> TensorExpr {
    unary(UnaryOp::Round, value)
}

/// `QuantizeLinear`: `saturate(round(x / scale) + zero_point)`, the
/// quotient in f32 rounded half to even; an FP8 grid casts `x / scale`.
pub(super) fn quantize(
    cx: &NodeContext<'_>,
    attrs: &QuantizeAttrs,
) -> Result<LoweredGroup, LowerError> {
    let [input] = cx.values()?;
    let Some(output) = cx.needed_output() else { return Ok(LoweredGroup::default()) };
    let dtype = attrs.params().dtype().dtype();
    let mut group = cx.group();
    let maps = Maps::of(cx, &mut group, (attrs.params(), output))?;
    let mut stage = group.stage(cx.name(), cx.graph.value(output).ty().shape());
    let x = stage.broadcast(input);
    let spatial = stage.spatial().to_vec();
    let map = maps
        .at(&mut stage, |axis| spatial.get(axis.index()).copied())
        .ok_or(LowerError::Operands(cx.id))?;
    let quotient = div(convert(x.expr, x.dtype, DType::F32), map.scale);
    let result = if dtype.is_float() {
        TensorExpr::Cast { to: dtype, overflow: attrs.overflow(), value: Box::new(quotient) }
    } else {
        on_grid(round(quotient), map.zero_point, dtype).ok_or_else(|| cx.unsupported(dtype))?
    };
    stage.output(Binding::Value(output), result);
    let stage = cx.finish(stage)?;
    group.push(stage);
    Ok(group.finish())
}

/// `x - zero_point` exactly, and its type: `i32` for an `x` of at most 8 bits,
/// whose difference fits it, and `i64` for an `i32` one, whose may not (D140).
fn narrow_centered(x: &Operand, zero_point: TensorExpr) -> (TensorExpr, DType) {
    if x.dtype.bits() <= DType::I8.bits() {
        (sub(convert(x.expr.clone(), x.dtype, DType::I32), zero_point), DType::I32)
    } else {
        (centered(x, zero_point), DType::I64)
    }
}

/// `DequantizeLinear`: `(x - zero_point) * scale`, the subtraction exact
/// and the product in f32; an FP8 grid has no zero point.
pub(super) fn dequantize(
    cx: &NodeContext<'_>,
    attrs: &DequantizeAttrs,
) -> Result<LoweredGroup, LowerError> {
    let [input] = cx.values()?;
    let Some(output) = cx.needed_output() else { return Ok(LoweredGroup::default()) };
    let mut group = cx.group();
    let maps = Maps::of(cx, &mut group, (&attrs.params, input))?;
    let mut stage = group.stage(cx.name(), cx.graph.value(output).ty().shape());
    let x = stage.broadcast(input);
    let spatial = stage.spatial().to_vec();
    let map = maps
        .at(&mut stage, |axis| spatial.get(axis.index()).copied())
        .ok_or(LowerError::Operands(cx.id))?;
    let real = if x.dtype.is_float() {
        convert(x.expr, x.dtype, DType::F32)
    } else {
        let (difference, dtype) = narrow_centered(&x, map.zero_point);
        convert(difference, dtype, DType::F32)
    };
    let product = mul(real, map.scale);
    stage.output(Binding::Value(output), convert(product, DType::F32, attrs.output));
    let stage = cx.finish(stage)?;
    group.push(stage);
    Ok(group.finish())
}

/// A quantized matmul, `a`'s map varying by row and `b`'s by column (D72).
/// Integer operands sum exactly, zero-centred; FP8 ones, whose zero points
/// are 0, sum their products widened to f32, as FP8 tensor cores do. The
/// sum is requantized onto the output grid, or dequantized to a float
/// result.
pub(super) fn qmatmul(
    cx: &NodeContext<'_>,
    attrs: &QMatMulAttrs,
) -> Result<LoweredGroup, LowerError> {
    let [lhs, rhs] = cx.values()?;
    let Some(output) = cx.needed_output() else { return Ok(LoweredGroup::default()) };
    let dtype = cx.graph.value(output).ty().dtype();
    let mut group = cx.group();
    let (a_maps, b_maps) =
        (Maps::of(cx, &mut group, (&attrs.a, lhs))?, Maps::of(cx, &mut group, (&attrs.b, rhs))?);
    let y_maps = match &attrs.output {
        QuantizedOutput::Quantized(params) => Some((
            Maps::of(cx, &mut group, (params, output))?,
            Multipliers::of(&mut group, [&attrs.a, &attrs.b, params]),
        )),
        QuantizedOutput::Float(_) => None,
    };
    let mut stage = group.stage(cx.name(), cx.graph.value(output).ty().shape());
    let product = product_reads(cx, &mut stage, lhs, rhs)?;
    let missing = || LowerError::Operands(cx.id);
    let a = a_maps.at(&mut stage, |_| product.row).ok_or_else(missing)?;
    let b = b_maps.at(&mut stage, |_| product.column).ok_or_else(missing)?;
    let (terms, sum_dtype) = if product.lhs.dtype.is_float() {
        (
            mul(
                promote(product.lhs.expr, product.lhs.dtype),
                promote(product.rhs.expr, product.rhs.dtype),
            ),
            DType::F32,
        )
    } else {
        let depth = dims(cx, lhs).last().map_or(0, |dim| dim.get());
        let integer = IntegerSum::of(&attrs.a, &attrs.b, depth);
        let term = integer
            .term((&product.lhs, a.zero_point.clone()), (&product.rhs, b.zero_point.clone()));
        (term, integer.dtype())
    };
    let sum =
        TensorExpr::Reduce { op: ReduceOp::Sum, axes: vec![product.inner], body: Box::new(terms) };
    let result = match y_maps {
        Some((y_maps, multipliers)) => {
            let y = y_maps.at(&mut stage, |_| None).ok_or_else(missing)?;
            let multiplier = multipliers
                .at(&mut stage, [product.row, product.column], [&a, &b, &y])
                .ok_or_else(missing)?;
            requantized((sum, sum_dtype), multiplier, y.zero_point, dtype)
                .ok_or_else(|| cx.unsupported(dtype))?
        }
        None => dequantized((sum, sum_dtype), [&a, &b], dtype),
    };
    stage.output(Binding::Value(output), result);
    let stage = cx.finish(stage)?;
    group.push(stage);
    Ok(group.finish())
}

/// `sum`, of `sum_dtype`, times both operands' scales in f32, converted to
/// the float `dtype`: the dequantized product.
fn dequantized(
    (sum, sum_dtype): (TensorExpr, DType),
    [a, b]: [&Map; 2],
    dtype: DType,
) -> TensorExpr {
    let scaled = mul(mul(convert(sum, sum_dtype, DType::F32), a.scale.clone()), b.scale.clone());
    convert(scaled, DType::F32, dtype)
}

/// A quantized convolution. Integer operands sum exactly, zero-centred, and
/// FP8 ones, whose zero points are 0, sum their products widened to f32, as
/// FP8 tensor cores do. A quantized result adds the `i32` bias to the sum
/// and requantizes it per output channel, as `QLinearConv`; a float one
/// scales the sum, adds the float bias, and converts it to its type.
pub(super) fn qconv(cx: &NodeContext<'_>, attrs: &QConvAttrs) -> Result<LoweredGroup, LowerError> {
    let (input, weights, bias) = match cx.operands()[..] {
        [input, weights] => (input, weights, None),
        [input, weights, bias] => (input, weights, Some(bias)),
        _ => return Err(LowerError::Operands(cx.id)),
    };
    let Some(output) = cx.needed_output() else { return Ok(LoweredGroup::default()) };
    let dtype = cx.graph.value(output).ty().dtype();
    let geometry = geometry(cx, &attrs.conv, [input, weights, output])?;
    let mut group = cx.group();
    let (x_maps, w_maps) = (
        Maps::of(cx, &mut group, (&attrs.input, input))?,
        Maps::of(cx, &mut group, (&attrs.weights, weights))?,
    );
    let y_maps = match &attrs.output {
        QuantizedOutput::Quantized(params) => Some((
            Maps::of(cx, &mut group, (params, output))?,
            Multipliers::of(&mut group, [&attrs.input, &attrs.weights, params]),
        )),
        QuantizedOutput::Float(_) => None,
    };
    let mut stage = group.stage(cx.name(), cx.graph.value(output).ty().shape());
    let spatial = stage.spatial().to_vec();
    let [sample, feature, outs @ ..] = &spatial[..] else {
        return Err(LowerError::Operands(cx.id));
    };
    let missing = || LowerError::Operands(cx.id);
    let x_map = x_maps.at(&mut stage, |_| None).ok_or_else(missing)?;
    let w_map = w_maps.at(&mut stage, |_| Some(*feature)).ok_or_else(missing)?;
    let operands =
        ConvOperands { values: [input, weights], maps: [&x_map, &w_map], x_maps: &x_maps };
    let (sum, sum_dtype) =
        conv_sum(cx, &mut stage, attrs, &operands, (&geometry, (*sample, *feature, outs)))?;
    let bias = bias.map(|bias| stage.load(Binding::Value(bias), vec![*feature]));
    let result = if let Some((y_maps, multipliers)) = y_maps {
        let y_map = y_maps.at(&mut stage, |_| None).ok_or_else(missing)?;
        let multiplier = multipliers
            .at(&mut stage, [None, Some(*feature)], [&x_map, &w_map, &y_map])
            .ok_or_else(missing)?;
        let biased = match bias {
            Some(shift) => add(sum, convert(shift.expr, shift.dtype, sum_dtype)),
            None => sum,
        };
        requantized((biased, sum_dtype), multiplier, y_map.zero_point, dtype)
            .ok_or_else(|| cx.unsupported(dtype))?
    } else {
        let scaled = mul(mul(convert(sum, sum_dtype, DType::F32), x_map.scale), w_map.scale);
        let biased = match bias {
            Some(shift) => add(scaled, promote(shift.expr, shift.dtype)),
            None => scaled,
        };
        convert(biased, DType::F32, dtype)
    };
    stage.output(Binding::Value(output), result);
    let stage = cx.finish(stage)?;
    group.push(stage);
    Ok(group.finish())
}

/// A quantized convolution's operands and their maps at the stage's
/// element.
struct ConvOperands<'m> {
    values: [ValueId; 2],
    maps: [&'m Map; 2],
    x_maps: &'m Maps,
}

/// The convolution's sum and the type it is summed in: integer operands'
/// zero-centred products exactly, padded by the input's zero point; FP8
/// ones' products in f32, padded by 0.
fn conv_sum(
    cx: &NodeContext<'_>,
    stage: &mut StageBuilder<'_>,
    attrs: &QConvAttrs,
    operands: &ConvOperands<'_>,
    (geometry, axes): (&super::conv::Geometry, (ExprId, ExprId, &[ExprId])),
) -> Result<(TensorExpr, DType), LowerError> {
    let [input, weights] = operands.values;
    let input_dtype = cx.graph.value(input).ty().dtype();
    let [x_map, w_map] = operands.maps;
    if input_dtype.is_float() {
        let product = |value: Operand, weight: Operand| {
            mul(promote(value.expr, value.dtype), promote(weight.expr, weight.dtype))
        };
        let zero = TensorExpr::Const(Scalar::zero(DType::F32));
        let products = Products {
            values: [input, weights],
            product: &product,
            padding: Scalar::zero(input_dtype),
            zero,
        };
        return Ok((convolved(cx, stage, &products, geometry, axes)?, DType::F32));
    }
    let weight_dims = cx.graph.value(weights).ty().shape().dims();
    let depth = weight_dims.iter().skip(1).map(|dim| dim.get()).product();
    let integer = IntegerSum::of(&attrs.input, &attrs.weights, depth);
    let product = |value: Operand, weight: Operand| {
        integer.term((&value, x_map.zero_point.clone()), (&weight, w_map.zero_point.clone()))
    };
    let padding = operands
        .x_maps
        .single_zero_point()
        .and_then(|zero_point| Scalar::int(input_dtype, zero_point))
        .ok_or(LowerError::Operands(cx.id))?;
    let products =
        Products { values: [input, weights], product: &product, padding, zero: integer.zero() };
    Ok((convolved(cx, stage, &products, geometry, axes)?, integer.dtype()))
}
