//! Applies `bind` to block and thread axes.

use crate::schedule::error::ScheduleError;
use crate::schedule::loop_tree::{Loop, LoopAnnotation, LoopId, LoopKind, LoopTree};
use crate::schedule::primitive::ThreadAxis;

impl LoopTree {
    /// Runs `target`'s iterations on `axis`. A block axis is bound once; a
    /// thread axis may take a spatial and a reduction loop of one extent, as
    /// TVM lets loops beside each other share an axis, which validation
    /// allows where neither runs inside the other (D162). A reduction loop
    /// may be bound only to a thread axis, whose threads combine their
    /// partial results.
    pub(crate) fn bind(&mut self, target: LoopId, axis: ThreadAxis) -> Result<(), ScheduleError> {
        let bound = self.serial_loop(target)?;
        if bound.extent.get() == 0 {
            return Err(ScheduleError::EmptyBound(bound.name.clone()));
        }
        if axis.is_block() && bound.kind == LoopKind::Reduce {
            return Err(ScheduleError::BlockBoundReduce(bound.name.clone()));
        }
        let lanes = axis == ThreadAxis::ThreadX && self.tensorized.is_some();
        let mut others =
            self.loops.iter().filter(|other| other.annotation == LoopAnnotation::Bound(axis));
        let taken = match (others.next(), others.next()) {
            (None, _) => false,
            (Some(other), None) => axis.is_block() || !may_run_beside(bound, other),
            (Some(_), Some(_)) => true,
        };
        if lanes || taken {
            return Err(ScheduleError::AxisTaken(axis));
        }
        self.loops[target].annotation = LoopAnnotation::Bound(axis);
        Ok(())
    }
}

/// Whether `one` and `other` could take turns on one thread axis: a loop of
/// the outputs and one of a reduction, with as many iterations each.
fn may_run_beside(one: &Loop, other: &Loop) -> bool {
    one.kind != other.kind && one.extent == other.extent
}
