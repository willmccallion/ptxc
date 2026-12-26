//! A loop with its last iteration run apart, as TVM's `LoopPartition`
//! splits off the iterations a condition fails in: the others run a body
//! with no condition, and their tiles' copies check no bounds the last
//! iteration's need.

use super::cache::{Tile, allocate_tiles};
use super::context::{Lowerer, for_kind};
use super::local::allocate_locals;
use crate::expr::{Interval, VarId};
use crate::schedule::{LoopAnnotation, LoopId};
use crate::stmt::{ForKind, Stmt};
use ptxc_core::{Dim, Idx};

impl Lowerer<'_, '_> {
    /// Whether loop `id` can run its last iteration apart: a pipeline
    /// there, whose prologue fills the iterations below `stages - 1`, fills
    /// none of the last's tiles before its loop.
    pub(super) fn peelable(&self, id: LoopId) -> bool {
        let found = &self.tree.loops()[id];
        let before = found.extent.get().saturating_sub(1);
        match found.annotation {
            LoopAnnotation::Pipelined(stages) => before >= u64::from(stages.get() - 1),
            _ => true,
        }
    }

    /// Loop `id` running `whole` in every iteration but the last and `last`
    /// in that one, each filling the tiles staged at `id` first, then the
    /// registers held there. The loop is `peelable` and has an iteration
    /// before its last; a pipelined one has tiles staged there, as
    /// validation requires.
    pub(super) fn peeled(&mut self, id: LoopId, whole: Stmt, last: Stmt) -> Stmt {
        let found = &self.tree.loops()[id];
        let (var, extent, annotation) = (VarId::new(id.index()), found.extent, found.annotation);
        let before = Dim::new(extent.get() - 1);
        let locals = self.locals_read_in(id, &last);
        let whole = self.before_last((var, before), |this| this.copy_locals_before(&locals, whole));
        let last = self.copy_locals_before(&locals, last);
        let tiles = self.tiles_read_in(id, &last);
        let peeled = match annotation {
            LoopAnnotation::Pipelined(stages) => {
                self.pipelined_peeled((var, extent), stages, &tiles, (whole, last))
            }
            _ => self.serial_peeled((var, before), for_kind(annotation), &tiles, (whole, last)),
        };
        allocate_locals(&locals, allocate_tiles(&tiles, peeled))
    }

    /// `build` with `var` known to be one of the `before` iterations that
    /// come before the last.
    fn before_last<T>(
        &mut self,
        (var, before): (VarId, Dim),
        build: impl FnOnce(&mut Self) -> T,
    ) -> T {
        match Interval::of_loop(before) {
            Some(earlier) => self.with_range(var, earlier, build),
            None => build(self),
        }
    }

    /// The loop over `var` to `before`, running `whole` after filling
    /// `tiles` with no checks the last iteration's need, then that
    /// iteration, bound by a `Let`, running `last` after filling them.
    fn serial_peeled(
        &mut self,
        (var, before): (VarId, Dim),
        kind: ForKind,
        tiles: &[Tile],
        (whole, last): (Stmt, Stmt),
    ) -> Stmt {
        let whole = self.before_last((var, before), |this| this.fill_before(tiles, var, whole));
        let looped = Stmt::For { var, extent: before, kind, body: Box::new(whole) };
        let at = self.extent(before);
        let last = self.fill_before(tiles, var, last);
        Stmt::Seq(vec![looped, Stmt::Let { var, value: at, body: Box::new(last) }])
    }
}
