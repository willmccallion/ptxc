//! Lowers a reduction shared by the 32 lanes of a warp: each lane reduces
//! its share, then five shuffles halve the lanes holding partials, with no
//! shared memory or barrier, and the first lane stores the result, as
//! TVM's warp allreduce does.

use super::combine::{Candidate, combine};
use super::context::Lowerer;
use super::reduction::Accumulator;
use crate::compute::TensorExpr;
use crate::expr::{ExprId, VarId};
use crate::schedule::{LoopId, LoopKind};
use crate::stmt::{Condition, LaneOffset, LanePartner, MemScope, Stmt, ValueExpr, WARP_LANES};
use ptxc_core::Idx;

impl Lowerer<'_, '_> {
    /// The loops computing the outputs when reduction loop `shared` is a
    /// warp's lanes, as `is_warp` says: each lane keeps a partial for each
    /// point of the spatial loops inside the reduction's, folds its share
    /// into each, and the lanes then combine each point's partials.
    pub(super) fn warp_reduce(&mut self, reduction: &TensorExpr, shared: LoopId) -> Stmt {
        let (outer, inner) = self.outer_and_inner_loops();
        let inner_spatial = self.spatial_among(&inner);
        let partial = self.accumulator(reduction, &inner_spatial);
        let theirs = self.theirs(reduction);
        let init = self.initialise(reduction, &partial);
        let init = self.wrap_loops(&inner_spatial, init);
        let update = self.partial_update(reduction, &partial);
        let guards = self.tree.guards().to_vec();
        let update = self.wrap_guards(&guards, update);
        let update = self.wrap_loops(&inner, update);
        let combine = self.combine_lanes(reduction, (&partial, &theirs), shared);
        let combine = self.wrap_loops(&inner_spatial, combine);
        let steps = Stmt::Seq(vec![init, update, combine]);
        let body = Self::allocate(&partial, Self::allocate(&theirs, steps));
        self.wrap_loops(&outer, body)
    }

    /// The lanes' partials of the current point combined by five shuffles,
    /// and the result stored by the first lane, `shared`'s 0.
    fn combine_lanes(
        &mut self,
        reduction: &TensorExpr,
        (partial, theirs): (&Accumulator, &Accumulator),
        shared: LoopId,
    ) -> Stmt {
        let mut steps = self.shuffle_down(reduction, (partial, theirs), WARP_LANES);
        let lane = self.kernel.exprs.var(VarId::new(shared.index()));
        let result = ValueExpr::Load {
            buffer: partial.position.unwrap_or(partial.value),
            index: partial.index,
        };
        let store = self.store_output(&result);
        let first_lane = self.constant(1);
        steps.push(Stmt::If {
            condition: Condition { index: lane, bound: first_lane },
            then: Box::new(store),
            otherwise: None,
        });
        Stmt::Seq(steps)
    }

    /// The first `lanes` lanes' partials, `lanes` a power of two no more
    /// than a warp's, combined into the first lane's by shuffles that each
    /// halve the lanes holding partials, as the shared tree halves them.
    pub(super) fn shuffle_down(
        &mut self,
        reduction: &TensorExpr,
        (partial, theirs): (&Accumulator, &Accumulator),
        lanes: u32,
    ) -> Vec<Stmt> {
        let mut steps = Vec::new();
        let halvings = (0..lanes.trailing_zeros()).rev();
        for offset in halvings.filter_map(|shift| LaneOffset::new(1 << shift)) {
            steps.extend(Self::shuffle(partial, theirs, offset));
            steps.extend(self.fold(reduction, partial, theirs));
        }
        steps
    }

    /// The spatial loops among `loops`, in order.
    fn spatial_among(&self, loops: &[LoopId]) -> Vec<LoopId> {
        let loops_ = self.tree.loops();
        loops.iter().copied().filter(|&id| loops_[id].kind == LoopKind::Spatial).collect()
    }

    /// Where a lane holds the partial a shuffle brings it: its value and,
    /// for an arg-reduction, its position.
    pub(super) fn theirs(&mut self, reduction: &TensorExpr) -> Accumulator {
        let dtype = self.reduced_dtype(reduction);
        let index = self.constant(0);
        let value = self.scratch("theirs", dtype, MemScope::Local, 1);
        let position = matches!(reduction, TensorExpr::ArgReduce { .. })
            .then(|| self.scratch("theirs_position", ptxc_core::DType::I64, MemScope::Local, 1));
        Accumulator { value, position, flag: None, index }
    }

    /// `theirs` set to the lane `offset` above's `partial`: its value and,
    /// for an arg-reduction, its position.
    fn shuffle(partial: &Accumulator, theirs: &Accumulator, offset: LaneOffset) -> Vec<Stmt> {
        let pairs = std::iter::once((theirs.value, partial.value))
            .chain(theirs.position.zip(partial.position));
        pairs
            .map(|(target, source)| Stmt::Shuffle {
                target,
                target_index: theirs.index,
                source,
                source_index: partial.index,
                partner: LanePartner::Above(offset),
            })
            .collect()
    }

    /// `theirs` folded into `partial`, as a step of the shared tree folds a
    /// partner's partial.
    fn fold(
        &mut self,
        reduction: &TensorExpr,
        partial: &Accumulator,
        theirs: &Accumulator,
    ) -> Vec<Stmt> {
        let dtype = self.reduced_dtype(reduction);
        let load = |buffer, index: ExprId| ValueExpr::Load { buffer, index };
        match reduction {
            TensorExpr::Reduce { op, .. } => vec![Stmt::Store {
                buffer: partial.value,
                index: partial.index,
                value: combine(
                    *op,
                    dtype,
                    load(partial.value, partial.index),
                    load(theirs.value, theirs.index),
                ),
            }],
            TensorExpr::ArgReduce { kind, tie, .. } => {
                let Some(position) = theirs.position else { return Vec::new() };
                let challenger = Candidate {
                    value: load(theirs.value, theirs.index),
                    position: load(position, theirs.index),
                };
                self.arg_update(*kind, *tie, dtype, &challenger, partial, partial.index)
            }
            _ => Vec::new(),
        }
    }
}
