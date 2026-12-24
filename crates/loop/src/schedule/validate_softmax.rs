//! Checks a softmax sum's nest has a shape lowering builds its one pass
//! over: a thread's, every loop over its keys serial and outside its
//! product's loops and the spatial loops inside them, with nothing staged
//! (D112); the same with its keys shared between a block's warps (D162); or
//! a warp's, tensorized (D115).

use super::error::ScheduleError;
use super::loop_tree::{LoopAnnotation, LoopId, LoopKind, LoopTree};
use super::validate_softmax_tile::{TensorizedSoftmax, check_tensorized_softmax};
use super::validate_softmax_warps::check_warps_of_keys;
use crate::compute::{ComputeDef, IndexVar, IterVarId, TensorExpr};
use crate::expr::ExprId;
use ptxc_core::Dim;
use ptxc_target::{SmemBytes, Target, ThreadsPerBlock};
use thiserror::Error;

/// A softmax sum's nest that lowering does not build.
#[derive(Clone, Debug, PartialEq, Eq, Error)]
pub enum SoftmaxSumError {
    /// An input staged in shared memory or registers in a nest that is
    /// not tensorized, or held in registers in one that is.
    #[error("a softmax sum's inputs are staged only in shared memory, for a tensorized nest")]
    Staged,
    /// A guard in a tensorized nest, whose tiles must be whole.
    #[error("a tensorized softmax sum's tiles must divide its extents")]
    Guarded,
    /// A tensorized nest whose definition is not a scaled product of two
    /// loads weighing a load, of the instruction's types with an f32 sum.
    #[error("the softmax sum is not a product of loads the instruction multiplies")]
    NotTensorizable,
    /// A tensorized nest whose serial loops do not end with the tile and
    /// the product's depth loop.
    #[error("the tile's rows, elements, keys and depth are not the innermost serial loops")]
    TileNotInnermost,
    /// A depth loop that is not a reduction over the product's axes of the
    /// instruction's depth.
    #[error("loop {0} is not the product's depth of the instruction's extent")]
    Depth(crate::compute::VarName),
    /// A serial loop over the rows outside a tensorized tile, which a
    /// warp's tile must hold whole.
    #[error("row loop {0} is serial; a tensorized softmax sum binds its rows")]
    SerialRows(crate::compute::VarName),
    /// An operand not staged in shared memory outside the tile.
    #[error("an operand of the tensorized softmax sum is not staged outside its tile")]
    Unstaged,
    /// An operand staged at a loop that does not enclose the product
    /// reading it: Q and K at a step over the keys or the depth, V at a
    /// step over the keys.
    #[error("an operand is not staged at a step enclosing the product that reads it")]
    StagedInside,
    /// A staged operand whose tile does not hold rows a fixed distance
    /// apart with adjacent elements along them or across them.
    #[error("a staged operand's tile is not laid out as an mma loads it")]
    Layout,
    /// A gather in the logit or value, which no attention reads, or a
    /// limit on the keys loaded at a loop inside them.
    #[error("a softmax sum loads no index but its limit's, once outside its keys")]
    Gather,
    /// A reduction loop bound to threads, whose partial sums would need
    /// combining.
    #[error("the softmax sum's reduction loop {0} is bound to threads")]
    Bound(crate::compute::VarName),
    /// Warps sharing the keys whose lanes do not share the product's depth
    /// and the output's elements, or are not the block's only other axis.
    #[error("the lanes of warps sharing a softmax sum's keys must share its depth and elements")]
    Lanes,
    /// Warps sharing the keys whose partial sums do not fit shared memory.
    #[error("the warps' partial sums take {bytes} bytes of shared memory, more than {}", .limit.get())]
    PartialsTooLarge {
        /// The bytes they take.
        bytes: u64,
        /// The target's limit.
        limit: SmemBytes,
    },
    /// A vectorized loop.
    #[error("the softmax sum's loop {0} is vectorized")]
    Vectorized(crate::compute::VarName),
    /// A loop over both the keys and the product's axes.
    #[error("loop {0} runs over both the keys and the product")]
    KeysWithProduct(crate::compute::VarName),
    /// A key loop inside a loop of the product or a spatial loop inside
    /// the first key loop.
    #[error("key loop {0} is not outside the product's and the spatial loops inside the keys")]
    KeyInside(crate::compute::VarName),
}

/// Fails if `compute` reduces by a softmax sum and `tree` is not a nest
/// lowering builds it from; the tensorized softmax sum, if it is one. The
/// staged tiles have `extents`, filled by `threads`.
pub(super) fn check_softmax_sum(
    (compute, tree): (&ComputeDef, &LoopTree),
    tiles: (&[Vec<Dim>], ThreadsPerBlock),
    target: &Target,
) -> Result<Option<TensorizedSoftmax>, ScheduleError> {
    let Some(TensorExpr::SoftmaxSum { axis, logit, value, visible }) = reduction(compute) else {
        return Ok(None);
    };
    check_gathers(compute, tree, (&[logit.as_ref(), value.as_ref()], *visible))?;
    let keys = key_loops(tree, *axis)?;
    if shares_keys(compute, tree) {
        check_warps_of_keys((compute, tree), (&keys, logit), target)?;
    } else {
        check_unshared(tree)?;
    }
    check_vectorized(tree)?;
    if !tree.local_caches.is_empty() {
        return Err(SoftmaxSumError::Staged.into());
    }
    if let Some(tile) = tree.tensorized {
        let operands = (*axis, logit.as_ref(), value.as_ref());
        return Ok(Some(check_tensorized_softmax((compute, tree, tile), tiles, operands)?));
    }
    if !tree.caches.is_empty() {
        return Err(SoftmaxSumError::Staged.into());
    }
    check_key_order(tree, &keys)?;
    Ok(None)
}

/// Fails where `operands` read a loaded index, or `visible` one loaded at a
/// loop the nest runs inside the keys.
fn check_gathers(
    compute: &ComputeDef,
    tree: &LoopTree,
    (operands, visible): (&[&TensorExpr], Option<ExprId>),
) -> Result<(), SoftmaxSumError> {
    let loaded = |index: ExprId| {
        let vars = compute.exprs().vars(index).into_iter();
        vars.filter_map(|var| match &compute.vars()[var] {
            IndexVar::Loaded { index, .. } => Some(index),
            IndexVar::Iter(_) => None,
        })
    };
    let gathers = operands
        .iter()
        .flat_map(|operand| operand.indices())
        .any(|index| loaded(index).next().is_some());
    let inside = inside_keys(tree);
    let position_moves = |position: ExprId| {
        compute.exprs().vars(position).into_iter().any(|var| match compute.vars()[var] {
            IndexVar::Iter(axis) => tree.loops_over(axis).iter().any(|id| inside.contains(id)),
            IndexVar::Loaded { .. } => true,
        })
    };
    let limit_moves =
        visible.into_iter().flat_map(loaded).flatten().any(|&position| position_moves(position));
    if gathers || limit_moves { Err(SoftmaxSumError::Gather) } else { Ok(()) }
}

/// The serial loops from the first reduction loop, the first key loop, on.
fn inside_keys(tree: &LoopTree) -> Vec<LoopId> {
    let bound = |id: LoopId| matches!(tree.loops[id].annotation, LoopAnnotation::Bound(_));
    let serial = tree.nest.iter().copied().filter(|&id| !bound(id));
    serial.skip_while(|&id| tree.loops[id].kind != LoopKind::Reduce).collect()
}

/// `compute`'s reduction.
fn reduction(compute: &ComputeDef) -> Option<&TensorExpr> {
    compute.outputs().first().and_then(|output| output.expr.reduction())
}

/// Whether `compute` is a softmax sum whose keys `tree` shares between a
/// block's warps: one of their loops is bound to `threadIdx.y`.
pub(super) fn shares_keys(compute: &ComputeDef, tree: &LoopTree) -> bool {
    let Some(TensorExpr::SoftmaxSum { axis, .. }) = reduction(compute) else { return false };
    tree.warps_over(*axis).is_some()
}

/// The nest's loops over the softmax's axis `axis`, after checking no
/// other axis, which only the product's can be, runs over one of them.
fn key_loops(tree: &LoopTree, axis: IterVarId) -> Result<Vec<LoopId>, SoftmaxSumError> {
    let reads = |id: LoopId, index| tree.exprs.vars(index).contains(&LoopTree::var_of(id));
    let keys = tree.loops_over(axis);
    let read_by_another = |id: LoopId| {
        let mut others = tree.axes.iter_enumerated().filter(|&(other, _)| other != axis);
        others.any(|(_, &index)| reads(id, index))
    };
    let shared = keys.iter().find(|&&id| read_by_another(id));
    match shared {
        Some(&id) => Err(SoftmaxSumError::KeysWithProduct(tree.loops[id].name.clone())),
        None => Ok(keys),
    }
}

/// Fails on a reduction loop bound to threads.
fn check_unshared(tree: &LoopTree) -> Result<(), SoftmaxSumError> {
    let mut loops = tree.nest.iter().map(|&id| &tree.loops[id]);
    let bound = loops.find(|found| {
        found.kind == LoopKind::Reduce && matches!(found.annotation, LoopAnnotation::Bound(_))
    });
    bound.map_or(Ok(()), |found| Err(SoftmaxSumError::Bound(found.name.clone())))
}

/// Fails on any vectorized loop.
fn check_vectorized(tree: &LoopTree) -> Result<(), SoftmaxSumError> {
    let mut loops = tree.nest.iter().map(|&id| &tree.loops[id]);
    let vectorized = loops.find(|found| found.annotation == LoopAnnotation::Vectorized);
    vectorized.map_or(Ok(()), |found| Err(SoftmaxSumError::Vectorized(found.name.clone())))
}

/// Fails unless the serial loops from the first reduction loop on start
/// with every key loop.
fn check_key_order(tree: &LoopTree, keys: &[LoopId]) -> Result<(), SoftmaxSumError> {
    let inner = inside_keys(tree);
    let leading = inner.iter().take_while(|id| keys.contains(id)).count();
    match inner[leading..].iter().find(|id| keys.contains(id)) {
        Some(&inside) => Err(SoftmaxSumError::KeyInside(tree.loops[inside].name.clone())),
        None => Ok(()),
    }
}
