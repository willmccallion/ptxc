//! `Reshape`, `Expand`, `Transpose` and `Tile`.

use super::{delinearized, linearized};
use crate::error::LowerError;
use crate::ops::NodeContext;
use crate::stage::{Binding, LoweredGroup};
use ptxc_core::{Dim, Shape};
use ptxc_graph::TransposeAttrs;
use std::ops::Range;

/// `Reshape` as a copy: a reshape that splits axes reads each input axis
/// at its output axes' row-major position, an affine index a stage it is
/// inlined into can tile, and any other through the flat position. A
/// row-major reshape moves nothing, so the memory plan can make it an
/// alias (a `View` group); until it does, it is a stage like any other.
pub(in crate::ops) fn reshape(
    cx: &NodeContext<'_>,
    target: &Shape,
) -> Result<LoweredGroup, LowerError> {
    let [input] = cx.values()?;
    cx.one_stage(|stage| {
        let spatial = stage.spatial().to_vec();
        let input_dims = cx.graph.value(input).ty().shape().dims().to_vec();
        let index = if let Some(runs) = split_runs(&input_dims, target.dims()) {
            let exprs = stage.exprs();
            let linear = |run: Range<usize>| {
                linearized(cx, exprs, &spatial[run.clone()], &target.dims()[run])
            };
            runs.into_iter().map(linear).collect::<Result<Vec<_>, _>>()?
        } else {
            let flat = linearized(cx, stage.exprs(), &spatial, target.dims())?;
            delinearized(cx, stage.exprs(), flat, &input_dims)?
        };
        Ok(stage.load(Binding::Value(input), index).expr)
    })
}

/// For a reshape from `input` to `output` that splits each input axis into
/// a run of output axes, in order, each input axis's run; `None` for one
/// that merges axes or moves them across others. An input axis of one
/// element takes no output axes, its index always 0, and output axes of
/// one element join the run after them.
fn split_runs(input: &[Dim], output: &[Dim]) -> Option<Vec<Range<usize>>> {
    let mut runs = Vec::with_capacity(input.len());
    let mut next = 0;
    for &dim in input {
        let start = next;
        let mut product = 1_u64;
        while product < dim.get() {
            product = product.checked_mul(output.get(next)?.get())?;
            next += 1;
        }
        if product != dim.get() {
            return None;
        }
        runs.push(start..next);
    }
    (next == output.len()).then_some(runs)
}

/// `Expand`: the input broadcast to the output.
pub(in crate::ops) fn expand(cx: &NodeContext<'_>) -> Result<LoweredGroup, LowerError> {
    cx.elementwise(|operands| {
        let [x] = cx.exact(operands)?;
        Ok(x.expr.clone())
    })
}

/// `Transpose`: output axis `i` reads input axis `permutation[i]`.
pub(in crate::ops) fn transpose(
    cx: &NodeContext<'_>,
    attrs: &TransposeAttrs,
) -> Result<LoweredGroup, LowerError> {
    let [input] = cx.values()?;
    cx.one_stage(|stage| {
        let spatial = stage.spatial().to_vec();
        let mut index = spatial.clone();
        for (&output_axis_var, input_axis) in spatial.iter().zip(&attrs.permutation) {
            let slot = index.get_mut(input_axis.index()).ok_or(LowerError::Operands(cx.id))?;
            *slot = output_axis_var;
        }
        Ok(stage.load(Binding::Value(input), index).expr)
    })
}

/// `Tile`: each output axis reads its input axis modulo the input extent.
pub(in crate::ops) fn tile(cx: &NodeContext<'_>) -> Result<LoweredGroup, LowerError> {
    let [input] = cx.values()?;
    cx.one_stage(|stage| {
        let spatial = stage.spatial().to_vec();
        let dims = cx.graph.value(input).ty().shape().dims().to_vec();
        let mut index = Vec::with_capacity(dims.len());
        for (&var, &dim) in spatial.iter().zip(&dims) {
            // An empty input makes the output empty, so its index is never read.
            let wrapped = if dim.get() == 0 {
                var
            } else {
                let extent = stage.exprs().constant(cx.signed(dim)?);
                stage.exprs().floor_mod(var, extent)
            };
            index.push(wrapped);
        }
        Ok(stage.load(Binding::Value(input), index).expr)
    })
}
