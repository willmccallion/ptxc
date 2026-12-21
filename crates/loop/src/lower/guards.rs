//! Where a reduction's update checks its guards. Each sits as far out as it
//! can, and a guard on a split's inner loops is unswitched: checked once
//! for all their iterations, which then run unguarded where it holds, as
//! TVM's `LoopPartition` gives a loop's full iterations a body with no
//! condition.

use super::context::Lowerer;
use crate::expr::{Expr, ExprArena, ExprId, Interval, LinearSum, VarId};
use crate::schedule::{Guard, LoopId};
use crate::stmt::{Condition, Stmt};
use ptxc_core::{Dim, Idx};

/// A guard, and how many of the nest's loops enclose it.
#[derive(Clone, Copy)]
struct Placed {
    guard: Guard,
    depth: usize,
}

/// A guard checked once inside the nest's first `depth` loops: `whole` is
/// its index at the last iteration of every loop inside them that it reads.
#[derive(Clone, Copy)]
struct Unswitch {
    guard: Guard,
    depth: usize,
    whole: ExprId,
}

impl Lowerer<'_, '_> {
    /// `body` inside `loops` under `guards`, each just inside the innermost
    /// loop it reads and inside every loop that fills a tile, whose barriers
    /// the whole block must reach. A guard on the depth then encloses a
    /// step's updates rather than each one, so they share their operand
    /// loads, and a step the guard holds throughout does not check it.
    pub(super) fn wrap_guarded_loops(
        &mut self,
        loops: &[LoopId],
        guards: &[Guard],
        body: &Stmt,
    ) -> Stmt {
        let placed: Vec<Placed> =
            guards.iter().map(|&guard| Placed { guard, depth: self.depth(loops, guard) }).collect();
        self.unswitched_nest(loops, &placed, body)
    }

    /// The nest with its outermost unswitchable guard checked once, its
    /// iterations run without it where it holds and with it elsewhere.
    fn unswitched_nest(&mut self, loops: &[LoopId], placed: &[Placed], body: &Stmt) -> Stmt {
        let Some(split) = self.outermost_unswitch(loops, placed) else {
            return self.wrap_placed(loops, placed, body.clone());
        };
        let (outer, inner) = loops.split_at(split.depth);
        let outside: Vec<Placed> =
            placed.iter().copied().filter(|placed| placed.depth <= split.depth).collect();
        let inside: Vec<Placed> = placed
            .iter()
            .filter(|placed| placed.depth > split.depth)
            .map(|&placed| Placed { depth: placed.depth - split.depth, ..placed })
            .collect();
        let unguarded: Vec<Placed> =
            inside.iter().copied().filter(|placed| placed.guard != split.guard).collect();
        let whole = self.unswitched_nest(inner, &unguarded, body);
        let partial = self.wrap_placed(inner, &inside, body.clone());
        let step = loops[split.depth - 1];
        if self.only_last_iteration_fails(step, split) {
            let (around, rest): (Vec<Placed>, Vec<Placed>) =
                outside.iter().partition(|placed| placed.depth == split.depth);
            let around: Vec<Guard> = around.iter().map(|placed| placed.guard).collect();
            let whole = self.wrap_guards(&around, whole);
            let partial = self.wrap_guards(&around, partial);
            let peeled = self.peeled(step, whole, partial);
            return self.wrap_placed(&loops[..split.depth - 1], &rest, peeled);
        }
        let bound = self.extent(split.guard.extent);
        let unswitched = Stmt::If {
            condition: Condition { index: split.whole, bound },
            then: Box::new(whole),
            otherwise: Some(Box::new(partial)),
        };
        self.wrap_placed(outer, &outside, unswitched)
    }

    /// Whether `split`'s guard holds throughout every iteration of `step`,
    /// the outermost loop it reads, but the last, so that one alone can run
    /// under it, apart from the loop.
    fn only_last_iteration_fails(&mut self, step: LoopId, split: Unswitch) -> bool {
        if !self.reads_loop(split.guard, step) || !self.peelable(step) {
            return false;
        }
        let before = self.tree.loops()[step].extent.get() - 1;
        // A loop of one iteration has none before its last to run apart.
        let Some(earlier) = Interval::of_loop(Dim::new(before)) else { return false };
        let var = VarId::new(step.index());
        let largest = self.with_range(var, earlier, |this| this.bounds(split.whole));
        largest.is_some_and(|largest| {
            u64::try_from(largest.max()).is_ok_and(|max| max < split.guard.extent.get())
        })
    }

    /// `body` inside `loops`, each guard enclosed by its depth's loops.
    fn wrap_placed(&mut self, loops: &[LoopId], placed: &[Placed], body: Stmt) -> Stmt {
        let at = |depth: usize| {
            placed.iter().filter(move |placed| placed.depth == depth).map(|placed| &placed.guard)
        };
        let mut body = self.wrap_guards(at(loops.len()), body);
        for (depth, &id) in loops.iter().enumerate().rev() {
            body = self.wrap_loops(&[id], body);
            body = self.wrap_guards(at(depth), body);
        }
        body
    }

    /// How many of `loops` enclose `guard`: those out to the innermost it
    /// reads or that fills a tile.
    fn depth(&self, loops: &[LoopId], guard: Guard) -> usize {
        let floor = self.fill_depth(loops);
        let read = loops.iter().rposition(|&id| self.reads_loop(guard, id));
        read.map_or(floor, |position| floor.max(position + 1))
    }

    /// How many of `loops` enclose the innermost that fills a tile.
    fn fill_depth(&self, loops: &[LoopId]) -> usize {
        let fills = |id: LoopId| self.tiles.iter().any(|tile| tile.at == id);
        loops.iter().rposition(|&id| fills(id)).map_or(0, |position| position + 1)
    }

    /// Of the guards that can be checked once for loops inside the ones
    /// they read, the one checked outermost.
    fn outermost_unswitch(&mut self, loops: &[LoopId], placed: &[Placed]) -> Option<Unswitch> {
        let found: Vec<Unswitch> =
            placed.iter().filter_map(|placed| self.unswitch(loops, placed.guard)).collect();
        found.into_iter().min_by_key(|split| split.depth)
    }

    /// Where `guard` can be checked once: inside the outermost loop it
    /// reads and every loop that fills a tile, for the loops inside those
    /// that it reads, if any.
    fn unswitch(&mut self, loops: &[LoopId], guard: Guard) -> Option<Unswitch> {
        let first = loops.iter().position(|&id| self.reads_loop(guard, id))?;
        let depth = self.fill_depth(loops).max(first + 1);
        let inner: Vec<LoopId> =
            loops[depth..].iter().copied().filter(|&id| self.reads_loop(guard, id)).collect();
        if inner.is_empty() {
            return None;
        }
        let whole = self.at_last_iterations(guard.index, &inner)?;
        Some(Unswitch { guard, depth, whole })
    }

    /// `index` with each of `loops` at its last iteration, if that is its
    /// largest value.
    fn at_last_iterations(&mut self, index: ExprId, loops: &[LoopId]) -> Option<ExprId> {
        let mut lasts = Vec::new();
        for &id in loops {
            let last = Interval::of_loop(self.tree.loops()[id].extent)?.max();
            lasts.push((VarId::new(id.index()), last));
        }
        let largest = largest_at(&mut self.kernel.exprs, index, &lasts)?;
        Some(self.simplify(largest))
    }

    /// Whether `guard` reads loop `id`'s variable.
    fn reads_loop(&self, guard: Guard, id: LoopId) -> bool {
        self.kernel.exprs.vars(guard.index).contains(&VarId::new(id.index()))
    }
}

/// `index` with each variable of `lasts` at its last value, where that is
/// `index`'s largest: where each variable enters it only as itself, with a
/// positive coefficient, so `index` grows with it.
pub(super) fn largest_at(
    exprs: &mut ExprArena,
    index: ExprId,
    lasts: &[(VarId, i64)],
) -> Option<ExprId> {
    let sum = LinearSum::of(exprs, index)?;
    let increasing = |var: VarId| {
        sum.terms().all(|(atom, coefficient)| {
            let is_var = exprs.get(atom) == Expr::Var(var);
            (is_var && coefficient > 0) || !exprs.vars(atom).contains(&var)
        })
    };
    if !lasts.iter().all(|&(var, _)| increasing(var)) {
        return None;
    }
    let mut largest = index;
    for &(var, last) in lasts {
        let last = exprs.constant(last);
        largest = exprs.substitute(largest, var, last);
    }
    Some(largest)
}

#[cfg(test)]
mod tests {
    use super::largest_at;
    use crate::expr::{ExprArena, ExprId, VarId};
    use ptxc_core::Idx;

    /// `index` at `inner = 7`, evaluated at `outer = 2`.
    fn largest_at_seven(arena: &mut ExprArena, index: ExprId, inner: VarId) -> Option<i64> {
        let largest = largest_at(arena, index, &[(inner, 7)])?;
        arena.evaluate(largest, &|_| Some(2))
    }

    #[test]
    fn an_index_growing_with_a_loop_is_largest_at_its_last_iteration() {
        let mut arena = ExprArena::new();
        let (outer, inner) = (VarId::new(0), VarId::new(1));
        let (outer_expr, inner_expr, eight) =
            (arena.var(outer), arena.var(inner), arena.constant(8));
        let step = arena.mul(outer_expr, eight);
        let index = arena.add(inner_expr, step);

        assert_eq!(largest_at_seven(&mut arena, index, inner), Some(23));
    }

    #[test]
    fn an_index_falling_with_a_loop_has_no_largest_at_its_last_iteration() {
        let mut arena = ExprArena::new();
        let inner = VarId::new(1);
        let (inner_expr, minus_one, twenty) =
            (arena.var(inner), arena.constant(-1), arena.constant(20));
        let falling = arena.mul(inner_expr, minus_one);
        let index = arena.add(twenty, falling);

        assert_eq!(largest_at_seven(&mut arena, index, inner), None);
    }

    #[test]
    fn an_index_reading_a_loop_through_a_modulo_has_no_largest_at_its_last_iteration() {
        let mut arena = ExprArena::new();
        let (outer, inner) = (VarId::new(0), VarId::new(1));
        let (outer_expr, inner_expr, three) =
            (arena.var(outer), arena.var(inner), arena.constant(3));
        let wrapped = arena.floor_mod(inner_expr, three);
        let index = arena.add(wrapped, outer_expr);

        assert_eq!(largest_at_seven(&mut arena, index, inner), None);
    }
}
