//! Checks the inputs staged in shared memory and registers against the
//! final nest and the target: where each stage sits, that each pipelined
//! loop has tiles to
//! fill ahead, that each reindexed input is staged, that each swizzle
//! permutes bytes only within its tile, and that the tiles fit.

use super::apply::cache::{LoadSite, loads_of};
use super::error::ScheduleError;
use super::loop_tree::LoopId;
use super::loop_tree::{CacheRead, LocalCache, LoopAnnotation, LoopKind, LoopTree};
use crate::compute::{ComputeDef, TensorParamId};
use crate::lower::{local_extents, slots_at, stored_extents, tile_extents};
use ptxc_core::{ByteSize, Dim};
use ptxc_target::Target;

/// Each cache's tile extents, per axis of its input, once every stage sits
/// where lowering can fill it and the tiles fit the block's shared memory.
pub(super) fn check_caches(
    compute: &ComputeDef,
    tree: &LoopTree,
    target: &Target,
) -> Result<Vec<Vec<Dim>>, ScheduleError> {
    for cache in tree.caches() {
        check_placement(compute, tree, cache)?;
    }
    check_pipelines(tree)?;
    check_reindexed(compute, tree)?;
    let tiles = tile_extents(compute, tree)?;
    check_swizzles(compute, tree, &tiles)?;
    check_shared_memory(compute, tree, &tiles, target)?;
    Ok(tiles)
}

/// `cache` is at a serial loop of the nest, in a kernel whose reduction
/// stays within each thread. At or inside the reduction's loops, which run
/// only around the reduction's body, its input is read nowhere else.
fn check_placement(
    compute: &ComputeDef,
    tree: &LoopTree,
    cache: &CacheRead,
) -> Result<(), ScheduleError> {
    let name = || compute.inputs()[cache.tensor].name.clone();
    let at = &tree.loops[cache.at];
    if !tree.nest.contains(&cache.at) || !at.annotation.runs_serially() {
        return Err(ScheduleError::CacheNotSerial { tensor: name(), at: at.name.clone() });
    }
    let shares_reduction = tree.nest.iter().any(|&id| {
        let found = &tree.loops[id];
        found.kind == LoopKind::Reduce && matches!(found.annotation, LoopAnnotation::Bound(_))
    });
    if shares_reduction {
        return Err(ScheduleError::CacheCrossThread(name()));
    }
    check_read_inside(compute, tree, (cache.tensor, cache.at))
}

/// `tensor`, staged at `at`, is read nowhere outside the reduction's body
/// if `at` is at or inside the reduction's loops, which run only around
/// that body.
fn check_read_inside(
    compute: &ComputeDef,
    tree: &LoopTree,
    (tensor, at): (TensorParamId, LoopId),
) -> Result<(), ScheduleError> {
    let mut enclosing = tree.nest.iter().take_while(|&&id| id != at);
    let in_reduction_loops = tree.loops[at].kind == LoopKind::Reduce
        || enclosing.any(|&id| tree.loops[id].kind == LoopKind::Reduce);
    let loads = loads_of(compute, tensor);
    if in_reduction_loops && loads.iter().any(|load| load.site == LoadSite::OutsideReduction) {
        return Err(ScheduleError::CacheOutsideReduction(compute.inputs()[tensor].name.clone()));
    }
    Ok(())
}

/// `local` is at a loop of the nest each thread runs in turn, inside the
/// loop its input's shared tile is staged at, in a nest that is not
/// tensorized.
fn check_local_placement(
    compute: &ComputeDef,
    tree: &LoopTree,
    local: LocalCache,
) -> Result<(), ScheduleError> {
    let name = || compute.inputs()[local.tensor].name.clone();
    if tree.tensorized().is_some() {
        return Err(ScheduleError::LocalTensorized(name()));
    }
    let staged_at = tree.caches().iter().find(|cache| cache.tensor == local.tensor).map(|c| c.at);
    let depth = |id: LoopId| tree.nest.iter().position(|&nested| nested == id);
    let inside = match (staged_at.and_then(depth), depth(local.at)) {
        (Some(staged), Some(held)) => held > staged,
        _ => false,
    };
    let at = &tree.loops[local.at];
    if !inside || !at.annotation.runs_in_turn() {
        return Err(ScheduleError::LocalNotInside { tensor: name(), at: at.name.clone() });
    }
    check_read_inside(compute, tree, (local.tensor, local.at))
}

/// Each local cache's extents, per coordinate of its input's tile, once
/// each sits where lowering can copy it.
pub(super) fn check_local_caches(
    compute: &ComputeDef,
    tree: &LoopTree,
) -> Result<Vec<Vec<Dim>>, ScheduleError> {
    for &local in tree.local_caches() {
        check_local_placement(compute, tree, local)?;
    }
    local_extents(compute, tree)
}

/// Every pipelined loop has an input staged at it.
fn check_pipelines(tree: &LoopTree) -> Result<(), ScheduleError> {
    for &id in &tree.nest {
        let found = &tree.loops[id];
        let pipelined = matches!(found.annotation, LoopAnnotation::Pipelined(_));
        if pipelined && !tree.caches().iter().any(|cache| cache.at == id) {
            return Err(ScheduleError::PipelineUnstaged(found.name.clone()));
        }
    }
    Ok(())
}

/// Every reindexed input is staged.
fn check_reindexed(compute: &ComputeDef, tree: &LoopTree) -> Result<(), ScheduleError> {
    for found in tree.reindexed() {
        if !tree.caches().iter().any(|cache| cache.tensor == found.tensor) {
            return Err(ScheduleError::ReindexUnstaged(
                compute.inputs()[found.tensor].name.clone(),
            ));
        }
    }
    Ok(())
}

/// Each swizzled tile holds whole blocks of its swizzle, so the swizzle
/// moves bytes only within the tile. A unit, at least 16 bytes, always
/// holds whole elements.
fn check_swizzles(
    compute: &ComputeDef,
    tree: &LoopTree,
    tiles: &[Vec<Dim>],
) -> Result<(), ScheduleError> {
    for (cache, extents) in tree.caches().iter().zip(tiles) {
        let Some(swizzle) = cache.swizzle else { continue };
        let bytes = tile_bytes(compute, cache, extents);
        if !bytes.is_some_and(|bytes| bytes.is_multiple_of(swizzle.block_bytes())) {
            return Err(ScheduleError::SwizzleLayout(compute.inputs()[cache.tensor].name.clone()));
        }
    }
    Ok(())
}

/// The tiles together, each as many times as its loop's pipeline has
/// stages, fit the shared memory a block has.
fn check_shared_memory(
    compute: &ComputeDef,
    tree: &LoopTree,
    tiles: &[Vec<Dim>],
    target: &Target,
) -> Result<(), ScheduleError> {
    let mut bytes: u64 = 0;
    for (cache, extents) in tree.caches().iter().zip(tiles) {
        let slots = slots_at(tree, cache.at).get();
        let tile = tile_bytes(compute, cache, extents).and_then(|tile| tile.checked_mul(slots));
        bytes =
            tile.and_then(|tile| bytes.checked_add(tile)).ok_or(ScheduleError::ExtentOverflow)?;
    }
    let limit = target.limits().block.smem;
    if bytes > u64::from(limit.get()) {
        return Err(ScheduleError::SharedTooLarge { bytes: ByteSize::new(bytes), limit });
    }
    Ok(())
}

/// The bytes of one copy of `cache`'s tile of `extents` as its buffer
/// stores it, rows padded, if they fit `u64`.
pub(super) fn tile_bytes(compute: &ComputeDef, cache: &CacheRead, extents: &[Dim]) -> Option<u64> {
    let element = compute.inputs()[cache.tensor].dtype.element_size().get();
    let stored = stored_extents(extents, cache.row_padding);
    stored.iter().try_fold(element, |size, dim| size.checked_mul(dim.get()))
}
