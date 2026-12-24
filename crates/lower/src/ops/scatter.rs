//! `TensorScatter`: a cache with an update written along its sequence axis,
//! at positions held in an index tensor.

use super::NodeContext;
use super::shape::{clamped, position, replaced};
use crate::compose::{at_least, binary, less, select};
use crate::error::LowerError;
use crate::stage::{Binding, LoweredGroup};
use ptxc_core::{Axis, Dim};
use ptxc_graph::{ScatterMode, TensorScatterAttrs, ValueId};
use ptxc_loop::{BinaryOp, Destination, Scalar, TensorExpr};

/// The cache with the update written in: the update alone, in the cache's
/// own memory, where the cache is kept between runs; elsewhere, the whole
/// tensor.
pub(super) fn tensor_scatter(
    cx: &NodeContext<'_>,
    attrs: TensorScatterAttrs,
) -> Result<LoweredGroup, LowerError> {
    if cx.graph.updates_state(cx.id) { in_place(cx, attrs) } else { whole(cx, attrs) }
}

/// Each element of the update stored in the cache from its sample's index.
fn in_place(cx: &NodeContext<'_>, attrs: TensorScatterAttrs) -> Result<LoweredGroup, LowerError> {
    let [_, update, starts] = cx.values()?;
    let Some(output) = cx.needed_output() else { return Ok(LoweredGroup::default()) };
    let shape_of = |value: ValueId| cx.graph.value(value).ty().shape();
    let mut group = cx.group();
    let mut stage = group.stage(cx.name(), shape_of(update));
    let spatial = stage.spatial().to_vec();
    let written = stage.load(Binding::Value(update), spatial.clone()).expr;
    let start = stage.loaded("start", Binding::Value(starts), vec![spatial[0]]);
    let destination = Destination { shape: shape_of(output).clone(), axis: attrs.axis, start };
    stage.output_into(Binding::Value(output), written, destination);
    group.push(cx.finish(stage)?);
    Ok(group.finish())
}

/// Each element of the output from the update where the update's span,
/// starting at the sample's index, covers it, and from the cache elsewhere.
// NOTE: ONNX makes a linear update that passes the end of the cache an
// error, which a kernel cannot raise; ptxc drops what would fall outside.
fn whole(cx: &NodeContext<'_>, attrs: TensorScatterAttrs) -> Result<LoweredGroup, LowerError> {
    let [cache, update, starts] = cx.values()?;
    let extent = signed_dim(cx, cache, attrs.axis)?;
    let length = signed_dim(cx, update, attrs.axis)?;
    cx.one_stage(|stage| {
        let spatial = stage.spatial().to_vec();
        let kept = stage.load(Binding::Value(cache), spatial.clone()).expr;
        if length == 0 {
            return Ok(kept);
        }
        let here = *spatial.get(attrs.axis.index()).ok_or(LowerError::Operands(cx.id))?;
        let start = stage.loaded("start", Binding::Value(starts), vec![spatial[0]]);
        let exprs = stage.exprs();
        let minus_one = exprs.constant(-1);
        let back = exprs.mul(start, minus_one);
        let offset = exprs.add(here, back);
        let offset = match attrs.mode {
            ScatterMode::Linear => offset,
            ScatterMode::Circular => {
                let extent = exprs.constant(extent);
                exprs.floor_mod(offset, extent)
            }
        };
        let source = clamped(exprs, offset, length - 1);
        let written =
            stage.load(Binding::Value(update), replaced(&spatial, attrs.axis, source)).expr;
        let bound = |value| TensorExpr::Const(Scalar::i64(value));
        let after_start = at_least(position(offset), bound(0));
        let before_end = less(position(offset), bound(length));
        Ok(select(binary(BinaryOp::And, after_start, before_end), written, kept))
    })
}

/// `value`'s extent along `axis`.
fn signed_dim(cx: &NodeContext<'_>, value: ValueId, axis: Axis) -> Result<i64, LowerError> {
    let dim: Option<Dim> = cx.graph.value(value).ty().shape().dim(axis);
    cx.signed(dim.ok_or(LowerError::Operands(cx.id))?)
}
