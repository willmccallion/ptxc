//! Imports `TensorScatter`.

use crate::context::NodeContext;
use crate::error::{ImportError, ImportErrorKind};
use crate::lowered::{Lowered, Operand};
use ptxc_core::{Axis, Dim, HostTensor};
use ptxc_graph::{Op, ScatterMode, TensorScatterAttrs};

pub(super) fn lower(
    op: &str,
    context: &mut NodeContext<'_>,
) -> Option<Result<Lowered, ImportError>> {
    (op == "TensorScatter").then(|| tensor_scatter(context))
}

fn tensor_scatter(context: &mut NodeContext<'_>) -> Result<Lowered, ImportError> {
    let rank = context.ty(0)?.shape().rank();
    let axis = context.axis_attr("axis", -2, rank)?;
    let mode = match context.attrs.string_or("mode", "linear")?.as_str() {
        "linear" => ScatterMode::Linear,
        "circular" => ScatterMode::Circular,
        _ => return Err(context.attrs.unsupported("mode")),
    };
    let starts =
        if context.has_input(2) { Operand::Input(2) } else { Operand::Constant(zeros(context)?) };
    let op = Op::TensorScatter(TensorScatterAttrs { axis, mode });
    Ok(Lowered::Node { op, operands: vec![Operand::Input(0), Operand::Input(1), starts] })
}

/// An index of 0 for each sample of the cache.
fn zeros(context: &NodeContext<'_>) -> Result<HostTensor, ImportError> {
    let batch = context.ty(0)?.shape().dim(Axis::new(0)).map_or(0, Dim::get);
    let batch = usize::try_from(batch).map_err(|_| ImportErrorKind::Invalid {
        field: "past_cache",
        problem: format!("a batch of {batch} does not fit in memory"),
    })?;
    Ok(HostTensor::vector(vec![0_i64; batch].into()))
}
