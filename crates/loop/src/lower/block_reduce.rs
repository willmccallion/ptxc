//! Lowers a reduction shared by whole warps along `threadIdx.x`, the
//! block's only thread axis: each warp combines its lanes' partials by
//! shuffles, each warp's first lane writes the warp's to shared memory, and
//! after one barrier every warp reads them back and combines them by
//! shuffles, as CUB's `BlockReduce` combines warp reductions. Every warp
//! runs the second round, so no shuffle sits where a warp's lanes diverge.

use super::context::Lowerer;
use super::reduction::Accumulator;
use crate::compute::TensorExpr;
use crate::expr::{ExprId, VarId};
use crate::schedule::{LoopAnnotation, LoopId, ThreadAxis};
use crate::stmt::{Condition, MemScope, Stmt, ValueExpr, WARP_LANES};
use ptxc_core::{DType, Idx};

/// The most warps a block has: 1024 threads.
const MOST_WARPS: u64 = 32;

impl Lowerer<'_, '_> {
    /// Whether reduction loop `shared` is more than one whole warp along
    /// `threadIdx.x`, the block's only thread axis, so each warp's lanes
    /// are one reduction's.
    pub(super) fn is_whole_warps(&self, shared: LoopId) -> bool {
        let found = &self.tree.loops()[shared];
        let lanes = found.extent.get();
        let warp = u64::from(WARP_LANES);
        found.annotation == LoopAnnotation::Bound(ThreadAxis::ThreadX)
            && lanes.is_multiple_of(warp)
            && (2..=MOST_WARPS).contains(&(lanes / warp))
            && self.tree.axis_extent(ThreadAxis::ThreadY) == 1
            && self.tree.axis_extent(ThreadAxis::ThreadZ) == 1
    }

    /// The loops computing the one output when reduction loop `shared` is
    /// whole warps, as `is_whole_warps` says.
    pub(super) fn block_reduce(&mut self, reduction: &TensorExpr, shared: LoopId) -> Stmt {
        let (outer, inner) = self.outer_and_inner_loops();
        let flag = matches!(reduction, TensorExpr::ArgReduce { .. })
            .then(|| self.scratch("replace", DType::Bool, MemScope::Local, 1));
        let partial = self.partial_accumulator(reduction, flag);
        let theirs = self.theirs(reduction);
        let warps = u32::try_from(self.tree.loops()[shared].extent.get() / u64::from(WARP_LANES))
            .unwrap_or(WARP_LANES);
        let slots = self.warp_slots(reduction, warps);
        let lane = self.kernel.exprs.var(VarId::new(shared.index()));

        let mut steps = vec![self.initialise(reduction, &partial)];
        let update = self.partial_update(reduction, &partial);
        let guards = self.tree.guards().to_vec();
        let update = self.wrap_guards(&guards, update);
        steps.push(self.wrap_loops(&inner, update));
        steps.extend(self.shuffle_down(reduction, (&partial, &theirs), WARP_LANES));
        steps.push(self.write_warp_result(&partial, &slots, lane));
        steps.push(Stmt::Barrier);
        steps.push(self.initialise(reduction, &partial));
        steps.push(self.read_warp_result(&partial, &slots, (lane, warps)));
        steps.extend(self.shuffle_down(reduction, (&partial, &theirs), warps.next_power_of_two()));
        let result = ValueExpr::Load {
            buffer: partial.position.unwrap_or(partial.value),
            index: partial.index,
        };
        let store = self.store_output(&result);
        let first = self.constant(1);
        steps.push(Stmt::If {
            condition: Condition { index: lane, bound: first },
            then: Box::new(store),
            otherwise: None,
        });
        if !outer.is_empty() {
            // The next iteration's first lanes overwrite the slots.
            steps.push(Stmt::Barrier);
        }
        let body = Self::allocate(&partial, Self::allocate(&theirs, Stmt::Seq(steps)));
        let body = self.wrap_loops(&outer, body);
        Self::allocate(&slots, body)
    }

    /// A shared slot per warp for its combined partial.
    fn warp_slots(&mut self, reduction: &TensorExpr, warps: u32) -> Accumulator {
        let dtype = self.reduced_dtype(reduction);
        let shared = MemScope::Shared { swizzle: None };
        let value = self.scratch("warp_partials", dtype, shared, u64::from(warps));
        let position = matches!(reduction, TensorExpr::ArgReduce { .. })
            .then(|| self.scratch("warp_positions", DType::I64, shared, u64::from(warps)));
        let index = self.constant(0);
        Accumulator { value, position, flag: None, index }
    }

    /// Each warp's first lane's partial, the warp's, stored in its slot.
    fn write_warp_result(
        &mut self,
        partial: &Accumulator,
        slots: &Accumulator,
        lane: ExprId,
    ) -> Stmt {
        let warp = self.constant(i64::from(WARP_LANES));
        let within = self.kernel.exprs.floor_mod(lane, warp);
        let slot = self.kernel.exprs.floor_div(lane, warp);
        let first = self.constant(1);
        let copy = copy_accumulated((partial, partial.index), (slots, slot));
        Stmt::If {
            condition: Condition { index: within, bound: first },
            then: Box::new(Stmt::Seq(copy)),
            otherwise: None,
        }
    }

    /// The partial of lane `l` of every warp set to warp `l`'s, for each of
    /// the `warps`; the other lanes keep the starting value.
    fn read_warp_result(
        &mut self,
        partial: &Accumulator,
        slots: &Accumulator,
        (lane, warps): (ExprId, u32),
    ) -> Stmt {
        let warp = self.constant(i64::from(WARP_LANES));
        let within = self.kernel.exprs.floor_mod(lane, warp);
        let count = self.constant(i64::from(warps));
        let copy = copy_accumulated((slots, within), (partial, partial.index));
        Stmt::If {
            condition: Condition { index: within, bound: count },
            then: Box::new(Stmt::Seq(copy)),
            otherwise: None,
        }
    }
}

/// `from`'s value (and position) at its index stored in `to`'s at its.
pub(super) fn copy_accumulated(
    (from, from_index): (&Accumulator, ExprId),
    (to, to_index): (&Accumulator, ExprId),
) -> Vec<Stmt> {
    let pairs = std::iter::once((from.value, to.value)).chain(from.position.zip(to.position));
    pairs
        .map(|(source, target)| Stmt::Store {
            buffer: target,
            index: to_index,
            value: ValueExpr::Load { buffer: source, index: from_index },
        })
        .collect()
}
