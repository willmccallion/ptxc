//! Input moments gathered as a model runs: which values they are of, and a
//! graph that computes them where the values are.

use crate::error::QuantizeError;
use crate::weight_matrices::{COLUMNS, MatrixReaders, ROWS, weight_matrices};
use ptxc_core::float::Overflow;
use ptxc_core::{DType, Dim, HostTensor, Shape, TensorData};
use ptxc_graph::{
    BinaryOp, CastAttrs, Graph, KeepDims, Op, ReduceAttrs, ReduceOp, TransposeAttrs, ValueId,
    ValueName, VariadicOp,
};
use ptxc_onnx_proto::ModelProto;

/// The values multiplied by the matrices of `model` that
/// [`WeightGrids::Int4`](crate::WeightGrids::Int4) rounds, each once.
pub fn multiplied_values(model: &ModelProto) -> Result<Vec<ValueName>, QuantizeError> {
    let graph = model.graph.as_ref().ok_or(QuantizeError::NoGraph)?;
    let mut values = Vec::new();
    for matrix in weight_matrices(graph) {
        let MatrixReaders::Products(multiplied) = matrix.readers else { continue };
        for value in multiplied {
            if !values.contains(&value) {
                values.push(value);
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
    let shape = graph.value(value).ty().shape();
    let [batch @ .., inputs] = shape.dims() else { return Err(QuantizeError::Moments) };
    let count = Dim::new(batch.iter().map(|dim| dim.get()).product());
    let rows = Op::Reshape(Shape::new(vec![count, *inputs])?);
    let length = ReduceAttrs { op: ReduceOp::L2, axes: vec![COLUMNS], keep_dims: KeepDims::Keep };
    let swapped = TransposeAttrs { permutation: vec![COLUMNS, ROWS] };

    let mut rewriter = graph.rewriter();
    let least = HostTensor::vector(TensorData::F32(vec![f32::MIN_POSITIVE]));
    let least = rewriter.add_constant(least);
    let mut add = |op, operands| rewriter.add_node(op, operands).map(|outputs| outputs[0]);
    let rows = add(rows, vec![value])?;
    let rows = add(Op::Cast(CastAttrs::new(DType::F32, Overflow::Saturate)), vec![rows])?;
    let lengths = add(Op::Reduce(length), vec![rows])?;
    let lengths = add(Op::Variadic(VariadicOp::Max), vec![lengths, least])?;
    let rows = add(Op::Binary(BinaryOp::Div), vec![rows, lengths])?;
    let columns = add(Op::Transpose(swapped), vec![rows])?;
    let moments = add(Op::MatMul, vec![columns, rows])?;
    let _ = rewriter.add_named_output(moments, name)?;
    Ok(())
}
