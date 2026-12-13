//! Checks a softmax sum's nest has a shape lowering builds its one pass
//! over: a thread's, every loop over its keys serial and outside its
//! product's loops and the spatial loops inside them, with nothing staged
//! (D112); or a warp's, tensorized (D115).

use super::error::ScheduleError;
use super::loop_tree::{LoopAnnotation, LoopId, LoopKind, LoopTree};
use super::validate_softmax_tile::{TensorizedSoftmax, check_tensorized_softmax};
use crate::compute::{ComputeDef, IndexVar, IterVarId, TensorExpr};
use ptxc_core::Dim;
use ptxc_target::ThreadsPerBlock;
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
    /// A gather, which no attention reads.
    #[error("a softmax sum does not read loaded indices")]
    Gather,
    /// A reduction loop bound to threads, whose partial sums would need
    /// combining.
    #[error("the softmax sum's reduction loop {0} is bound to threads")]
    Bound(crate::compute::VarName),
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
    compute: &ComputeDef,
    tree: &LoopTree,
    tiles: (&[Vec<Dim>], ThreadsPerBlock),
) -> Result<Option<TensorizedSoftmax>, ScheduleError> {
    let reduction = compute.outputs().first().and_then(|output| output.expr.reduction());
    let Some(TensorExpr::SoftmaxSum { axis, logit, value, .. }) = reduction else {
        return Ok(None);
    };
    if compute.vars().iter().any(|var| matches!(var, IndexVar::Loaded { .. })) {
        return Err(SoftmaxSumError::Gather.into());
    }
    check_annotations(tree)?;
    let keys = key_loops(tree, *axis)?;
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

/// Fails on a reduction loop bound to threads or any vectorized loop.
fn check_annotations(tree: &LoopTree) -> Result<(), SoftmaxSumError> {
    for &id in &tree.nest {
        let found = &tree.loops[id];
        match found.annotation {
            LoopAnnotation::Bound(_) if found.kind == LoopKind::Reduce => {
                return Err(SoftmaxSumError::Bound(found.name.clone()));
            }
            LoopAnnotation::Vectorized => {
                return Err(SoftmaxSumError::Vectorized(found.name.clone()));
            }
            _ => {}
        }
    }
    Ok(())
}

/// Fails unless the serial loops from the first reduction loop on start
/// with every key loop.
fn check_key_order(tree: &LoopTree, keys: &[LoopId]) -> Result<(), SoftmaxSumError> {
    let serial: Vec<LoopId> = tree
        .nest
        .iter()
        .copied()
        .filter(|&id| !matches!(tree.loops[id].annotation, LoopAnnotation::Bound(_)))
        .collect();
    let first = serial.iter().position(|&id| tree.loops[id].kind == LoopKind::Reduce);
    let inner = first.map_or(&[][..], |first| &serial[first..]);
    let leading = inner.iter().take_while(|id| keys.contains(id)).count();
    match inner[leading..].iter().find(|id| keys.contains(id)) {
        Some(&inside) => Err(SoftmaxSumError::KeyInside(tree.loops[inside].name.clone())),
        None => Ok(()),
    }
}
