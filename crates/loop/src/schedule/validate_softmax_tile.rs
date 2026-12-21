//! Checks a softmax sum tensorized as FlashAttention-2 computes it (D115):
//! the tile `[rows, elements, keys]` of its second product, `P · V`, and
//! the depth loop of its first, `Q · Kᵀ`, innermost; every other serial
//! loop a step over the keys, then over the product's depth or the
//! elements; the rows bound; Q, K and V staged in shared memory as tiles
//! the `mma`s can load; and no guard, so every tile is whole.

use super::loop_tree::{CacheId, LoopAnnotation, LoopId, LoopKind, LoopTree, Tensorized};
use super::validate_softmax::SoftmaxSumError;
use super::validate_tensorize::Operand;
use crate::compute::{ComputeDef, IterVarId, ReduceOp, TensorExpr, TensorParamId};
use crate::expr::VarId;
use crate::lower::{operand_layout, tile_steps_with};
use ptxc_core::{DType, Dim, Idx};
use ptxc_target::ThreadsPerBlock;

/// A softmax sum tensorized as validation found it.
#[derive(Clone, Debug)]
pub(crate) struct TensorizedSoftmax {
    /// The tile of `P · V` and its instruction, which `Q · Kᵀ` shares.
    pub(crate) tile: Tensorized,
    /// The depth loop of `Q · Kᵀ`, over the product's axes.
    pub(crate) depth: LoopId,
    /// The queries: rows stepping with the tile's rows, columns with the
    /// depth.
    pub(crate) queries: Operand,
    /// The keys, as `Kᵀ`: rows stepping with the depth, columns with the
    /// tile's keys.
    pub(crate) keys: Operand,
    /// The values: rows stepping with the tile's keys, columns with its
    /// elements.
    pub(crate) values: Operand,
}

/// The softmax sum over `axis` of `value` by `logit` in `compute`, checked
/// against `tree`, tensorized by `tile`, with the staged tiles of
/// `extents` filled by `threads`.
pub(super) fn check_tensorized_softmax(
    (compute, tree, tile): (&ComputeDef, &LoopTree, Tensorized),
    (extents, threads): (&[Vec<Dim>], ThreadsPerBlock),
    (axis, logit, value): (IterVarId, &TensorExpr, &TensorExpr),
) -> Result<TensorizedSoftmax, SoftmaxSumError> {
    if !tree.guards().is_empty() {
        return Err(SoftmaxSumError::Guarded);
    }
    let depth = check_nest(compute, tree, (axis, logit), tile)?;
    let instruction = tile.instruction;
    if instruction.accumulator != DType::F32 {
        return Err(SoftmaxSumError::NotTensorizable);
    }
    let [first, second] = product_loads(compute, logit, instruction.multiplicands)?;
    let values = load_of(compute, value, instruction.multiplicands)?;
    let key_loops = tree.loops_over(axis);
    let over_keys = |at: LoopId| key_loops.contains(&at);
    let over_depth = |at: LoopId| {
        let Some(TensorExpr::Reduce { axes, .. }) = logit.reduction() else { return false };
        axes.iter().any(|&axis| tree.loops_over(axis).contains(&at)) && at != depth
    };
    let values_cache = staged(tree, values, &over_keys)?;
    let [m, n, k] = tile.loops.map(|id| VarId::new(id.index()));
    let depth_var = VarId::new(depth.index());
    let tiles = (extents, threads);
    let around_scores = |at: LoopId| over_keys(at) || over_depth(at);
    let (first_cache, second_cache) =
        (staged(tree, first, &around_scores)?, staged(tree, second, &around_scores)?);
    let first_is_queries = tile_steps_with(compute, tree, tiles, first_cache, m);
    let (queries, keys) =
        if first_is_queries { (first_cache, second_cache) } else { (second_cache, first_cache) };
    let layout = |cache: CacheId, vars: [VarId; 3]| {
        let (order, stride) =
            operand_layout(compute, tree, tiles, cache, vars).ok_or(SoftmaxSumError::Layout)?;
        Ok::<_, SoftmaxSumError>(Operand { cache, order, stride })
    };
    Ok(TensorizedSoftmax {
        tile,
        depth,
        queries: layout(queries, [m, depth_var, k])?,
        keys: layout(keys, [depth_var, k, m])?,
        values: layout(values_cache, [k, n, m])?,
    })
}

/// The depth loop, after checking the serial loops end with the tile and
/// it, the rest key loops first, and every spatial loop outside the tile
/// over an axis the logit does not read.
fn check_nest(
    compute: &ComputeDef,
    tree: &LoopTree,
    (axis, logit): (IterVarId, &TensorExpr),
    tile: Tensorized,
) -> Result<LoopId, SoftmaxSumError> {
    let bound = |id: LoopId| matches!(tree.loops()[id].annotation, LoopAnnotation::Bound(_));
    let serial: Vec<LoopId> = tree.nest().iter().copied().filter(|&id| !bound(id)).collect();
    let split = serial.len().checked_sub(4).ok_or(SoftmaxSumError::TileNotInnermost)?;
    let (head, last) = serial.split_at(split);
    let &[m, n, k, depth] = last else { return Err(SoftmaxSumError::TileNotInnermost) };
    let plain = last.iter().all(|&id| tree.loops()[id].annotation == LoopAnnotation::Serial);
    if [m, n, k] != tile.loops || !plain {
        return Err(SoftmaxSumError::TileNotInnermost);
    }
    check_depth(tree, (logit, depth), tile)?;
    let rows: Vec<IterVarId> = logit
        .indices()
        .into_iter()
        .flat_map(|index| compute.exprs().vars(index))
        .filter_map(|var| match compute.vars()[var] {
            crate::compute::IndexVar::Iter(row) => Some(row),
            crate::compute::IndexVar::Loaded { .. } => None,
        })
        .collect();
    let over_rows = |id: LoopId| rows.iter().any(|&row| tree.loops_over(row).contains(&id));
    let serial_row =
        head.iter().find(|&&id| tree.loops()[id].kind == LoopKind::Spatial && over_rows(id));
    if let Some(&id) = serial_row {
        return Err(SoftmaxSumError::SerialRows(tree.loops()[id].name.clone()));
    }
    let keys = tree.loops_over(axis);
    let leading = head.iter().take_while(|id| keys.contains(id)).count();
    if let Some(&inside) = head[leading..].iter().find(|id| keys.contains(id)) {
        return Err(SoftmaxSumError::KeyInside(tree.loops()[inside].name.clone()));
    }
    Ok(depth)
}

/// Fails unless `depth` is a serial reduction loop of the instruction's
/// depth over one of the axes `logit`'s product sums.
fn check_depth(
    tree: &LoopTree,
    (logit, depth): (&TensorExpr, LoopId),
    tile: Tensorized,
) -> Result<(), SoftmaxSumError> {
    let Some(TensorExpr::Reduce { axes, .. }) = logit.reduction() else {
        return Err(SoftmaxSumError::NotTensorizable);
    };
    let found = &tree.loops()[depth];
    let over_product = axes.iter().any(|&axis| tree.loops_over(axis).contains(&depth));
    let fits = found.kind == LoopKind::Reduce && found.extent == tile.instruction.shape.k;
    if over_product && fits { Ok(()) } else { Err(SoftmaxSumError::Depth(found.name.clone())) }
}

/// The two inputs the logit's product multiplies, each of `dtype`.
fn product_loads(
    compute: &ComputeDef,
    logit: &TensorExpr,
    dtype: DType,
) -> Result<[TensorParamId; 2], SoftmaxSumError> {
    let Some(TensorExpr::Reduce { op: ReduceOp::Sum, body, .. }) = logit.reduction() else {
        return Err(SoftmaxSumError::NotTensorizable);
    };
    let TensorExpr::Binary(crate::compute::BinaryOp::Mul, first, second) = body.as_ref() else {
        return Err(SoftmaxSumError::NotTensorizable);
    };
    Ok([load_of(compute, first, dtype)?, load_of(compute, second, dtype)?])
}

/// The input `expr` loads, widened by a cast if at all, if it is of
/// `dtype`.
fn load_of(
    compute: &ComputeDef,
    expr: &TensorExpr,
    dtype: DType,
) -> Result<TensorParamId, SoftmaxSumError> {
    let read = match expr {
        TensorExpr::Cast { value, .. } => value.as_ref(),
        other => other,
    };
    match read {
        TensorExpr::Load { tensor, padding: None, .. }
            if compute.inputs()[*tensor].dtype == dtype =>
        {
            Ok(*tensor)
        }
        _ => Err(SoftmaxSumError::NotTensorizable),
    }
}

/// The stage of `tensor`, which must be at a loop `around` accepts: one
/// enclosing the product that reads it.
fn staged(
    tree: &LoopTree,
    tensor: TensorParamId,
    around: &impl Fn(LoopId) -> bool,
) -> Result<CacheId, SoftmaxSumError> {
    let found = tree.caches().iter().position(|cache| cache.tensor == tensor);
    let cache = found.map(CacheId::new).ok_or(SoftmaxSumError::Unstaged)?;
    if around(tree.caches()[cache.index()].at) {
        Ok(cache)
    } else {
        Err(SoftmaxSumError::StagedInside)
    }
}
