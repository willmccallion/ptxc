//! Checks a softmax sum's nest has the shape lowering builds its one pass
//! over: every loop over its keys serial and outside its product's loops
//! and the spatial loops inside them, with nothing staged (D111).

use super::error::ScheduleError;
use super::loop_tree::{LoopAnnotation, LoopId, LoopKind, LoopTree};
use crate::compute::{ComputeDef, IndexVar, IterVarId, TensorExpr};
use thiserror::Error;

/// A softmax sum's nest that lowering does not build.
#[derive(Clone, Debug, PartialEq, Eq, Error)]
pub enum SoftmaxSumError {
    /// An input staged in shared memory or registers, or a tensorized
    /// nest, which the tiled rule will bring (#290).
    #[error("a softmax sum's inputs are not staged and its nest is not tensorized")]
    Staged,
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
/// lowering builds it from.
pub(super) fn check_softmax_sum(
    compute: &ComputeDef,
    tree: &LoopTree,
) -> Result<(), ScheduleError> {
    let reduction = compute.outputs().first().and_then(|output| output.expr.reduction());
    let Some(TensorExpr::SoftmaxSum { axis, .. }) = reduction else { return Ok(()) };
    let staged = !tree.caches.is_empty() || !tree.local_caches.is_empty();
    if staged || tree.tensorized.is_some() {
        return Err(SoftmaxSumError::Staged.into());
    }
    if compute.vars().iter().any(|var| matches!(var, IndexVar::Loaded { .. })) {
        return Err(SoftmaxSumError::Gather.into());
    }
    check_annotations(tree)?;
    Ok(check_key_order(tree, &key_loops(tree, *axis)?)?)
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
