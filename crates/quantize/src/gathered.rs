//! What calibration gathers of the values that weight matrices multiply, by
//! a graph that computes it where the values are.

use crate::error::QuantizeError;
use crate::smooth_quant::InputGrid;
use crate::weight_matrices::{COLUMNS, Product, ROWS, weight_matrices};
use crate::weights::channel_grids;
use ptxc_core::float::Overflow;
use ptxc_core::{DType, Dim, HostTensor, Shape, TensorData};
use ptxc_graph::{
    BinaryOp, CastAttrs, Graph, KeepDims, Op, QuantizeAttrs, ReduceAttrs, ReduceOp, Rewriter,
    TransposeAttrs, UnaryOp, ValueId, ValueName, VariadicOp,
};
use ptxc_onnx_proto::ModelProto;

/// The values multiplied by the matrices of `model` that
/// [`WeightGrids::Int4`](crate::WeightGrids::Int4) rounds, each once.
pub fn multiplied_values(model: &ModelProto) -> Result<Vec<ValueName>, QuantizeError> {
    let graph = model.graph.as_ref().ok_or(QuantizeError::NoGraph)?;
    let mut values = Vec::new();
    for matrix in weight_matrices(graph) {
        for Product { input, .. } in matrix.products() {
            if !values.contains(input) {
                values.push(input.clone());
            }
        }
    }
    Ok(values)
}

/// Makes `graph` return the [`InputMoments`](crate::InputMoments) of
/// `value`, whose last axis is a matrix's inputs, in a new output, `name`.
///
/// A run sums them where it computes the value, and returns no more for a
/// longer batch.
// NOTE: GPTQ sums `xᵀx` as it is. A language model's first token can be so
// much larger than the rest that it makes up almost all of a matrix's sum,
// so each input counts here over its own length.
pub fn output_moments(
    graph: &mut Graph,
    value: ValueId,
    name: ValueName,
) -> Result<(), QuantizeError> {
    let swapped = TransposeAttrs { permutation: vec![COLUMNS, ROWS] };
    let mut rewriter = graph.rewriter();
    let rows = rows_of(&mut rewriter, value)?;
    let least = rewriter.add_constant(least_length());
    let mut add = |op, operands| rewriter.add_node(op, operands).map(|outputs| outputs[0]);
    let lengths = add(along_a_row(ReduceOp::L2, KeepDims::Keep), vec![rows])?;
    let lengths = add(Op::Variadic(VariadicOp::Max), vec![lengths, least])?;
    let rows = add(Op::Binary(BinaryOp::Div), vec![rows, lengths])?;
    let columns = add(Op::Transpose(swapped), vec![rows])?;
    let moments = add(Op::MatMul, vec![columns, rows])?;
    let _ = rewriter.add_named_output(moments, name)?;
    Ok(())
}

/// Makes `graph` return the [`InputPeaks`](crate::InputPeaks) of `value`,
/// whose last axis is a matrix's inputs, in a new output, `name`.
pub fn output_peaks(
    graph: &mut Graph,
    value: ValueId,
    name: ValueName,
) -> Result<(), QuantizeError> {
    let of_a_column =
        ReduceAttrs { op: ReduceOp::Max, axes: vec![ROWS], keep_dims: KeepDims::Drop };
    let mut rewriter = graph.rewriter();
    let rows = rows_of(&mut rewriter, value)?;
    let mut add = |op, operands| rewriter.add_node(op, operands).map(|outputs| outputs[0]);
    let magnitudes = add(Op::Unary(UnaryOp::Abs), vec![rows])?;
    let peaks = add(Op::Reduce(of_a_column), vec![magnitudes])?;
    let _ = rewriter.add_named_output(peaks, name)?;
    Ok(())
}

/// Makes `graph` return the [`RoundingErrors`](crate::RoundingErrors) of
/// `value`, whose last axis is a matrix's inputs, on `grid`, in a new output,
/// `name`.
///
/// Inputs count in steps of their own scales, the units their weights read
/// them in.
pub fn output_rounding_errors(
    graph: &mut Graph,
    (value, grid): (ValueId, &InputGrid),
    name: ValueName,
) -> Result<(), QuantizeError> {
    let scales = grid.scales().iter().map(|scale| scale.get()).collect();
    let on_grid = QuantizeAttrs::new(channel_grids(grid.scales(), COLUMNS)?, Overflow::Saturate);
    let mut rewriter = graph.rewriter();
    let rows = rows_of(&mut rewriter, value)?;
    let scales = rewriter.add_constant(HostTensor::vector(TensorData::F32(scales)));
    let least = rewriter.add_constant(least_length());
    let mut add = |op, operands| rewriter.add_node(op, operands).map(|outputs| outputs[0]);
    let steps = add(Op::Binary(BinaryOp::Div), vec![rows, scales])?;
    let rounded = add(Op::Quantize(on_grid), vec![rows])?;
    let rounded = add(in_f32(), vec![rounded])?;
    let missed = add(Op::Binary(BinaryOp::Sub), vec![rounded, steps])?;
    let missed = add(along_a_row(ReduceOp::SumSquare, KeepDims::Drop), vec![missed])?;
    let whole = add(along_a_row(ReduceOp::SumSquare, KeepDims::Drop), vec![steps])?;
    let whole = add(Op::Variadic(VariadicOp::Max), vec![whole, least])?;
    let errors = add(Op::Binary(BinaryOp::Div), vec![missed, whole])?;
    let _ = rewriter.add_named_output(errors, name)?;
    Ok(())
}

/// `value` in f32 as a matrix, whose rows are what a product multiplies by
/// its own.
fn rows_of(rewriter: &mut Rewriter<'_>, value: ValueId) -> Result<ValueId, QuantizeError> {
    let shape = rewriter.graph().value(value).ty().shape();
    let [batch @ .., inputs] = shape.dims() else { return Err(QuantizeError::NoInputs) };
    let count = Dim::new(batch.iter().map(|dim| dim.get()).product());
    let rows = Op::Reshape(Shape::new(vec![count, *inputs])?);
    let rows = rewriter.add_node(rows, vec![value])?[0];
    Ok(rewriter.add_node(in_f32(), vec![rows])?[0])
}

const fn in_f32() -> Op {
    Op::Cast(CastAttrs::new(DType::F32, Overflow::Saturate))
}

fn along_a_row(op: ReduceOp, keep_dims: KeepDims) -> Op {
    Op::Reduce(ReduceAttrs { op, axes: vec![COLUMNS], keep_dims })
}

/// What a row is divided by in place of its length, or that squared, if it is
/// all zeros.
fn least_length() -> HostTensor {
    HostTensor::vector(TensorData::F32(vec![f32::MIN_POSITIVE]))
}
