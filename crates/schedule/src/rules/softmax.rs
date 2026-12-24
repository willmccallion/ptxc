//! Softmax sums: a thread per row, as FlashAttention-2 gives each query row
//! one owner, keeping the row's maximum and sum and its output elements'
//! weighted sums in registers through one pass over the keys (D111).

use super::{fused, spread_over_blocks};
use ptxc_loop::{
    ComputeDef, IndexVar, IterKind, IterVarId, LoopId, Open, Primitive, Schedule, ScheduleError,
    TensorExpr,
};
use std::collections::BTreeSet;

/// Puts the loops over the rows, the spatial axes the logit reads,
/// outermost and spreads them over blocks of `threads` threads; then the
/// keys, then the logit's product, then the elements each row's output
/// holds, so each key's logit is computed once per row.
pub(crate) fn one_thread_per_row(
    schedule: &mut Schedule<Open>,
    threads: u64,
) -> Result<(), ScheduleError> {
    let Some(Nest { rows, order }) = row_major(schedule) else { return Ok(()) };
    schedule.apply(Primitive::Reorder { order })?;
    let Some(rows) = fused(schedule, &rows)? else { return Ok(()) };
    spread_over_blocks(schedule, rows, threads)
}

/// The loops of a softmax sum's default nest by role.
struct Nest {
    /// The loops over the spatial axes the logit reads.
    rows: Vec<LoopId>,
    /// Every loop: the rows, the keys, the product's, then the rest.
    order: Vec<LoopId>,
}

/// A softmax sum's axes by role.
pub(crate) struct SoftmaxAxes {
    /// The spatial axes the logit reads.
    pub(crate) rows: Vec<IterVarId>,
    /// The keys.
    pub(crate) key: IterVarId,
    /// The axes the logit's product reduces over.
    pub(crate) product: Vec<IterVarId>,
    /// The other spatial axes: each row's output elements.
    pub(crate) elements: Vec<IterVarId>,
}

/// `compute`'s axes by role, if it is a softmax sum.
pub(crate) fn softmax_axes(compute: &ComputeDef) -> Option<SoftmaxAxes> {
    let Some(TensorExpr::SoftmaxSum { axis, logit, .. }) = softmax_sum(compute) else {
        return None;
    };
    let read = axes_read(compute, logit);
    let mut axes = SoftmaxAxes { rows: vec![], key: *axis, product: vec![], elements: vec![] };
    for (id, iter) in compute.iter_vars().iter_enumerated() {
        match iter.kind {
            IterKind::Spatial if read.contains(&id) => axes.rows.push(id),
            IterKind::Spatial => axes.elements.push(id),
            IterKind::Reduce if id == *axis => {}
            IterKind::Reduce => axes.product.push(id),
        }
    }
    Some(axes)
}

/// `schedule`'s loops by role, if it computes a softmax sum and each axis
/// still has its own loop.
fn row_major(schedule: &Schedule<Open>) -> Option<Nest> {
    let SoftmaxAxes { rows, key, product, elements } = softmax_axes(schedule.compute())?;
    let loops = |axes: &[IterVarId]| -> Option<Vec<LoopId>> {
        axes.iter().map(|&axis| schedule.loops().loop_of(axis)).collect()
    };
    let order = loops(&[&rows[..], &[key], &product, &elements].concat())?;
    Some(Nest { rows: loops(&rows)?, order })
}

/// `compute`'s softmax sum, if its reduction is one.
fn softmax_sum(compute: &ComputeDef) -> Option<&TensorExpr> {
    let reduction = compute.outputs().first()?.expr.reduction()?;
    matches!(reduction, TensorExpr::SoftmaxSum { .. }).then_some(reduction)
}

/// Whether `compute` reduces by a softmax sum.
pub(crate) fn is_softmax_sum(compute: &ComputeDef) -> bool {
    softmax_sum(compute).is_some()
}

/// The axes `expr`'s indices read.
fn axes_read(compute: &ComputeDef, expr: &TensorExpr) -> BTreeSet<IterVarId> {
    let vars = expr.indices().into_iter().flat_map(|index| compute.exprs().vars(index));
    vars.filter_map(|var| match compute.vars()[var] {
        IndexVar::Iter(axis) => Some(axis),
        IndexVar::Loaded { .. } => None,
    })
    .collect()
}
