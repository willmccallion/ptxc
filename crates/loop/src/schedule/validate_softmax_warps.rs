//! Checks a softmax sum whose keys a block's warps share (D162): the keys'
//! loop on `threadIdx.y`, and on `threadIdx.x` the 32 lanes, which take
//! turns over the product's depth and the output's elements.

use super::error::ScheduleError;
use super::loop_tree::{LoopAnnotation, LoopId, LoopKind, LoopTree};
use super::primitive::ThreadAxis;
use super::validate_softmax::SoftmaxSumError;
use crate::compute::{ComputeDef, IndexVar, IterVarId, TensorExpr};
use ptxc_core::ByteSize;
use ptxc_target::{SmemBytes, Target};

/// The values a warp shares for each row beside its weighted sums: the
/// maximum and the sum of exponentials.
const ROW_VALUES: u64 = 2;

/// The bytes of an f32, which every shared value is.
const VALUE_BYTES: ByteSize = ByteSize::new(4);

impl LoopTree {
    /// The loop over `axis`, a softmax sum's keys, that a block's warps
    /// share: the one bound to `threadIdx.y`.
    pub(crate) fn warps_over(&self, axis: IterVarId) -> Option<LoopId> {
        let shared = LoopAnnotation::Bound(ThreadAxis::ThreadY);
        self.loops_over(axis).into_iter().find(|&id| self.loops[id].annotation == shared)
    }
}

/// Fails unless the warps sharing `keys` have lanes that share a loop of
/// the product and one of the elements, no row's, and partial sums that fit
/// `target`'s shared memory. Two loops on one axis are always a reduction's
/// and a spatial one, as `bind` allows no others.
pub(super) fn check_warps_of_keys(
    (compute, tree): (&ComputeDef, &LoopTree),
    (keys, logit): (&[LoopId], &TensorExpr),
    target: &Target,
) -> Result<(), ScheduleError> {
    let on = |axis: ThreadAxis| {
        let bound = LoopAnnotation::Bound(axis);
        let mut found = tree.nest.iter().copied().filter(|&id| tree.loops[id].annotation == bound);
        [found.next(), found.next()]
    };
    let [Some(first), Some(second)] = on(ThreadAxis::ThreadX) else {
        return Err(SoftmaxSumError::Lanes.into());
    };
    let lanes = [first, second];
    let whole = lanes.iter().all(|&id| tree.loops[id].is_warp_lanes() && !keys.contains(&id));
    let rows = row_loops(compute, tree, logit);
    let of_row = lanes.iter().any(|id| rows.contains(id));
    let others = on(ThreadAxis::ThreadZ)[0].is_some();
    if !whole || of_row || others {
        return Err(SoftmaxSumError::Lanes.into());
    }
    check_partials(tree, &rows, target)
}

/// The spatial loops `logit` reads.
fn row_loops(compute: &ComputeDef, tree: &LoopTree, logit: &TensorExpr) -> Vec<LoopId> {
    let vars = logit.indices().into_iter().flat_map(|index| compute.exprs().vars(index));
    let axes = vars.filter_map(|var| match compute.vars()[var] {
        IndexVar::Iter(axis) => Some(axis),
        IndexVar::Loaded { .. } => None,
    });
    let loops = axes.flat_map(|axis| tree.loops_over(axis));
    loops.filter(|&id| tree.loops[id].kind == LoopKind::Spatial).collect()
}

/// Fails unless each warp's maximum and sum for every serial row and its
/// weighted sum for every element fit `target`'s shared memory.
fn check_partials(tree: &LoopTree, rows: &[LoopId], target: &Target) -> Result<(), ScheduleError> {
    let serial = |id: &&LoopId| !matches!(tree.loops[**id].annotation, LoopAnnotation::Bound(_));
    let points = |loops: &mut dyn Iterator<Item = LoopId>| {
        loops.fold(1_u64, |points, id| points.saturating_mul(tree.loops[id].extent.get()))
    };
    let spatial = tree.nest.iter().filter(serial).copied();
    let mut spatial = spatial.filter(|&id| tree.loops[id].kind == LoopKind::Spatial);
    let mut serial_rows = tree.nest.iter().filter(serial).copied().filter(|id| rows.contains(id));
    let elements = points(&mut spatial).saturating_mul(tree.axis_extent(ThreadAxis::ThreadX));
    let values = points(&mut serial_rows).saturating_mul(ROW_VALUES).saturating_add(elements);
    let warps = tree.axis_extent(ThreadAxis::ThreadY);
    let bytes = values.saturating_mul(warps).saturating_mul(VALUE_BYTES.get());
    check_fits(bytes, target.limits().block.smem)
}

/// Fails if partial sums of `bytes` are past `limit`.
fn check_fits(bytes: u64, limit: SmemBytes) -> Result<(), ScheduleError> {
    if bytes > u64::from(limit.get()) {
        return Err(SoftmaxSumError::PartialsTooLarge { bytes, limit }.into());
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::{SoftmaxSumError, check_fits};
    use ptxc_target::SmemBytes;

    #[test]
    fn partial_sums_may_fill_shared_memory_and_no_more() {
        let limit = SmemBytes::new(48);

        assert_eq!(check_fits(48, limit), Ok(()));
        assert_eq!(
            check_fits(49, limit),
            Err(SoftmaxSumError::PartialsTooLarge { bytes: 49, limit }.into())
        );
    }
}
