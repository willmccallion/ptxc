//! A pipelined loop's tiles, filled `S - 1` iterations ahead for `S`
//! stages, as CUTLASS's multistage mainloop does. Each tile's buffer holds
//! `S` iterations' copies. Before the loop the block starts the first
//! `S - 1` iterations' copies, a group each. Each iteration waits for its
//! own group, passes a barrier, starts the copies of the iteration `S - 1`
//! ahead into the slot the previous iteration read, and computes on its
//! own slot. The barrier both shows every thread's landed copies to the
//! block and keeps the new copies from overwriting a slot still being read.

use super::cache::Tile;
use super::context::Lowerer;
use crate::expr::{ExprId, Interval, VarId};
use crate::schedule::StageCount;
use crate::stmt::{ForKind, Stmt};
use ptxc_core::Dim;

impl Lowerer<'_, '_> {
    /// The loop over `var` to `extent`, running `body`, with `tiles`
    /// filled `stages - 1` iterations ahead.
    pub(super) fn pipelined(
        &mut self,
        (var, extent): (VarId, Dim),
        stages: StageCount,
        tiles: &[Tile],
        body: Stmt,
    ) -> Stmt {
        let mut steps = self.prologue((var, extent), stages, tiles);
        steps.push(self.pipelined_loop((var, extent), stages, tiles, body));
        Stmt::Seq(steps)
    }

    /// As `pipelined`, with the last iteration run apart from the others:
    /// `whole` in every iteration but the last, whose tiles alone may
    /// overhang the inputs, and `last` in it. The loop's copies then check
    /// no bounds the last iteration's need, and the last iteration's start
    /// once the loop is done, into a slot no iteration still reads. The
    /// loop runs at least `stages` iterations, so the prologue fills none
    /// of the last's.
    pub(super) fn pipelined_peeled(
        &mut self,
        (var, extent): (VarId, Dim),
        stages: StageCount,
        tiles: &[Tile],
        (whole, last): (Stmt, Stmt),
    ) -> Stmt {
        let mut steps = self.prologue((var, extent), stages, tiles);
        let before = Dim::new(extent.get() - 1);
        steps.push(self.pipelined_loop((var, before), stages, tiles, whole));
        let at = self.extent(before);
        let last_fills = self.fill_iteration(tiles, var, at);
        let last = Stmt::Seq(vec![
            self.when_needed(var, at, last_fills),
            Stmt::AsyncCommit,
            Stmt::AsyncWait { pending: 0 },
            Stmt::Barrier,
            last,
        ]);
        steps.push(Stmt::Let { var, value: at, body: Box::new(last) });
        Stmt::Seq(steps)
    }

    /// The copies of the first `stages - 1` iterations' tiles, a group
    /// each, after a barrier: the loop may run again inside an outer one,
    /// whose last iteration may still be reading the slots they write.
    fn prologue(
        &mut self,
        (var, extent): (VarId, Dim),
        stages: StageCount,
        tiles: &[Tile],
    ) -> Vec<Stmt> {
        let mut steps = vec![Stmt::Barrier];
        for iteration in 0..u64::from(stages.get() - 1) {
            if iteration < extent.get() {
                let at = self.extent(Dim::new(iteration));
                let fills = self.fill_iteration(tiles, var, at);
                steps.push(self.when_needed(var, at, fills));
            }
            steps.push(Stmt::AsyncCommit);
        }
        steps
    }

    /// The loop over `var` to `extent`: each iteration waits for its tiles,
    /// starts the copies `stages - 1` iterations ahead, and runs `body`.
    fn pipelined_loop(
        &mut self,
        (var, extent): (VarId, Dim),
        stages: StageCount,
        tiles: &[Tile],
        body: Stmt,
    ) -> Stmt {
        let ahead = stages.get() - 1;
        let refill = self.refill(tiles, (var, extent), ahead);
        let iteration = vec![
            Stmt::AsyncWait { pending: ahead - 1 },
            Stmt::Barrier,
            refill,
            Stmt::AsyncCommit,
            body,
        ];
        Stmt::For { var, extent, kind: ForKind::Serial, body: Box::new(Stmt::Seq(iteration)) }
    }

    /// Each iteration's copies of `tiles` for the iteration `ahead` later,
    /// where there is one; none in a loop the prologue fills entirely.
    fn refill(&mut self, tiles: &[Tile], (var, extent): (VarId, Dim), ahead: u32) -> Stmt {
        if u64::from(ahead) >= extent.get() {
            return Stmt::Seq(Vec::new());
        }
        let current = self.kernel.exprs.var(var);
        let offset = self.extent(Dim::new(u64::from(ahead)));
        let next = self.kernel.exprs.add(current, offset);
        // The copies run only where `next < extent`, so `var` is below
        // `extent - ahead` there: their bounds need checking only past it.
        let fills = match Interval::of_loop(Dim::new(extent.get() - u64::from(ahead))) {
            Some(guarded) => {
                self.with_range(var, guarded, |this| this.fill_iteration(tiles, var, next))
            }
            None => self.fill_iteration(tiles, var, next),
        };
        let needed = self.when_needed(var, next, fills);
        self.within(next, extent, needed)
    }

    /// The copies of `tiles` for the iteration where `var` is `at`, each
    /// into its slot for that iteration.
    fn fill_iteration(&mut self, tiles: &[Tile], var: VarId, at: ExprId) -> Stmt {
        let mut fills = Vec::new();
        for tile in tiles {
            let origin = tile
                .origin
                .iter()
                .map(|&axis| {
                    let substituted = self.kernel.exprs.substitute(axis, var, at);
                    self.simplify(substituted)
                })
                .collect();
            let shifted = Tile { origin, ..tile.clone() };
            let start = self.slot_start(tile, at);
            let run = self.run(&shifted);
            fills.push(self.fill(&shifted, run, start));
        }
        Stmt::Seq(fills)
    }
}
