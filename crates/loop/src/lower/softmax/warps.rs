//! A softmax sum whose keys a block's warps share (D162). A warp's lanes
//! share each key's product, which butterfly shuffles sum into every lane,
//! then each lane keeps its share of the row's elements. Once a warp's keys
//! are in, it leaves its maxima and sums in shared memory, and the first
//! warp adds them up as it did a tile's keys: a warp's keys weigh what one
//! key of its largest logit would, times their sum of exponentials.

use super::steps::{accumulate, load, raise, set_shift, weight};
use super::{KeyWarps, Roles, RowState, Weighted};
use crate::compute::{IterVarId, TensorExpr, VarName};
use crate::expr::{ExprId, Interval, VarId};
use crate::lower::combine::combine;
use crate::lower::context::Lowerer;
use crate::schedule::{LoopAnnotation, LoopId, LoopKind};
use crate::stmt::{
    BufferId, Condition, ForKind, KernelVar, LaneOffset, LanePartner, MemScope, Stmt, WARP_LANES,
};
use ptxc_core::{DType, Dim, Idx};

/// What the warps' passes leave: each warp's running values, by role.
#[derive(Clone, Copy)]
pub(super) struct Passes<'p> {
    pub(super) roles: &'p Roles,
    pub(super) warps: KeyWarps,
    pub(super) rows: &'p RowState,
    pub(super) weighted: &'p Weighted,
}

/// Every warp's partial results, in shared memory.
struct Partials {
    /// Each warp's rows' maxima.
    max: BufferId,
    /// Each warp's rows' sums of exponentials.
    total: BufferId,
    /// Each warp's elements' weighted sums.
    weighted: BufferId,
}

/// Where in `Partials` one warp's current row and element are.
#[derive(Clone, Copy)]
struct Slots {
    row: ExprId,
    element: ExprId,
}

impl Lowerer<'_, '_> {
    /// The warps sharing the keys, `axis`, if the nest shares them.
    pub(super) fn key_warps(&self, axis: IterVarId) -> Option<KeyWarps> {
        let warp = self.tree.warps_over(axis)?;
        let lane = self.thread_loops().into_iter().find(|&id| {
            let found = &self.tree.loops()[id];
            found.is_warp_lanes() && found.kind == LoopKind::Spatial
        })?;
        Some(KeyWarps { warp, lane })
    }

    /// The nest's loops bound to thread axes.
    pub(super) fn thread_loops(&self) -> Vec<LoopId> {
        let on_threads = |id: LoopId| match self.tree.loops()[id].annotation {
            LoopAnnotation::Bound(axis) => !axis.is_block(),
            _ => false,
        };
        self.tree.nest().iter().copied().filter(|&id| on_threads(id)).collect()
    }

    /// Each row's product for each key of the tile, of which each lane holds a share, combined into
    /// every lane, where warps share the keys: each shuffle swaps partials
    /// between lanes, so both hold the same sum after it.
    pub(super) fn share_product(
        &mut self,
        logit: &TensorExpr,
        roles: &Roles,
        rows: &RowState,
    ) -> Stmt {
        let (Some(TensorExpr::Reduce { op, body, .. }), Some(product), Some(_)) =
            (logit.reduction(), rows.product, roles.warps)
        else {
            return Stmt::Seq(Vec::new());
        };
        let dtype = self.compute.dtype_of(body);
        let theirs = self.scratch("theirs", dtype, MemScope::Local, 1);
        let zero = self.constant(0);
        let offsets = (0..WARP_LANES.trailing_zeros()).filter_map(|bit| LaneOffset::new(1 << bit));
        let exchanges = offsets.flat_map(|offset| {
            let shuffle = Stmt::Shuffle {
                target: theirs,
                target_index: zero,
                source: product,
                source_index: rows.key_index,
                partner: LanePartner::Across(offset),
            };
            let (mine, theirs) = (load(product, rows.key_index), load(theirs, zero));
            let value = combine(*op, dtype, mine, theirs);
            [shuffle, Stmt::Store { buffer: product, index: rows.key_index, value }]
        });
        let exchanges = Stmt::Seq(exchanges.collect());
        let exchanges = self.wrap_serial(&[&roles.tile[..], &roles.rows].concat(), exchanges);
        Stmt::Alloc { buffer: theirs, body: Box::new(exchanges) }
    }

    /// Every warp's partial results shared, then added up by the first
    /// warp, whose results `write_back` stores.
    pub(super) fn merge_warps(&mut self, passes: Passes<'_>, write_back: Stmt) -> Stmt {
        let partials = self.partials(passes);
        let share = self.share_partials(&partials, passes);
        let add = self.add_partials(&partials, passes);
        let warp = self.kernel.exprs.var(VarId::new(passes.warps.warp.index()));
        let merge = self.where_first(warp, Stmt::Seq(vec![add, write_back]));
        // The last barrier keeps the first warp's reads ahead of what an
        // outer loop's next iteration shares.
        let steps = Stmt::Seq(vec![share, Stmt::Barrier, merge, Stmt::Barrier]);
        [partials.max, partials.total, partials.weighted]
            .into_iter()
            .rev()
            .fold(steps, |body, buffer| Stmt::Alloc { buffer, body: Box::new(body) })
    }

    /// `body` run only where `index` is 0.
    fn where_first(&mut self, index: ExprId, body: Stmt) -> Stmt {
        let condition = Condition { index, bound: self.constant(1) };
        Stmt::If { condition, then: Box::new(body), otherwise: None }
    }

    /// Shared memory for each warp's partial results.
    fn partials(&mut self, passes: Passes<'_>) -> Partials {
        let warps = self.tree.loops()[passes.warps.warp].extent.get();
        let (rows, _) = self.points(&passes.roles.rows);
        let (elements, _) = self.points(&passes.roles.elements);
        let shared = MemScope::Shared { swizzle: None };
        let mut values =
            |name: &str, each: u64| self.scratch(name, DType::F32, shared, warps * each);
        Partials {
            max: values("warp_max", rows),
            total: values("warp_total", rows),
            weighted: values("warp_weighted", elements * u64::from(WARP_LANES)),
        }
    }

    /// Where warp `warp`'s current row and element are.
    fn slots(&mut self, passes: Passes<'_>, warp: ExprId) -> Slots {
        let Passes { roles, warps, rows, weighted } = passes;
        let count = self.tree.loops()[warps.warp].extent;
        let (rows_each, _) = self.points(&roles.rows);
        let (elements_each, _) = self.points(&roles.elements);
        let lane = self.kernel.exprs.var(VarId::new(warps.lane.index()));
        let lanes = Dim::new(u64::from(WARP_LANES));
        let element = [warp, weighted.index, lane];
        Slots {
            row: self.linearize(&[warp, rows.index], &[count, Dim::new(rows_each)]),
            element: self.linearize(&element, &[count, Dim::new(elements_each), lanes]),
        }
    }

    /// The warp's partial results stored in its slots: its rows' by its
    /// first lane, whose values every lane holds.
    fn share_partials(&mut self, partials: &Partials, passes: Passes<'_>) -> Stmt {
        let Passes { roles, warps, rows, weighted } = passes;
        let warp = self.kernel.exprs.var(VarId::new(warps.warp.index()));
        let slots = self.slots(passes, warp);
        let share = |(from, at), (buffer, index)| {
            let value = load(from, at);
            Stmt::Store { buffer, index, value }
        };
        let row = Stmt::Seq(vec![
            share((rows.max, rows.index), (partials.max, slots.row)),
            share((rows.total, rows.index), (partials.total, slots.row)),
        ]);
        let element = share((weighted.sum, weighted.index), (partials.weighted, slots.element));
        let row = self.wrap_serial(&roles.rows, row);
        let lane = self.kernel.exprs.var(VarId::new(warps.lane.index()));
        let row = self.where_first(lane, row);
        Stmt::Seq(vec![row, self.wrap_serial(&roles.elements, element)])
    }

    /// The first warp's running values set from every warp's partial
    /// results, its own among them: each row's largest maximum, then the
    /// sums, each warp's weighed by its maximum.
    fn add_partials(&mut self, partials: &Partials, passes: Passes<'_>) -> Stmt {
        let Passes { roles, rows, weighted, .. } = passes;
        let own =
            Stmt::Store { buffer: rows.peak, index: rows.index, value: load(rows.max, rows.index) };
        let own = self.wrap_serial(&roles.rows, own);
        let peak = self.each_warp(passes.warps, |this, warp| {
            let slots = this.slots(passes, warp);
            let peak = raise(rows.peak, rows.index, load(partials.max, slots.row));
            this.wrap_serial(&roles.rows, peak)
        });
        let shift = self.wrap_serial(&roles.rows, set_shift(rows));
        let init = self.initialise_sums(roles, rows, weighted);
        let sums = self.each_warp(passes.warps, |this, warp| {
            let slots = this.slots(passes, warp);
            this.add_warp(partials, passes, slots)
        });
        Stmt::Seq(vec![own, peak, shift, init, sums])
    }

    /// The sums of the warp whose results are at `slots`, weighed by its
    /// maximum, added to the running ones.
    fn add_warp(&mut self, partials: &Partials, passes: Passes<'_>, slots: Slots) -> Stmt {
        let Passes { roles, rows, weighted, .. } = passes;
        let share = Stmt::Store {
            buffer: rows.rescale,
            index: rows.index,
            value: weight(rows, load(partials.max, slots.row)),
        };
        let share_of_warp = load(rows.rescale, rows.index);
        let total = accumulate(
            (rows.total, rows.index),
            share_of_warp.clone(),
            load(partials.total, slots.row),
        );
        let sum = accumulate(
            (weighted.sum, weighted.index),
            share_of_warp,
            load(partials.weighted, slots.element),
        );
        Stmt::Seq(vec![
            self.wrap_serial(&roles.rows, Stmt::Seq(vec![share, total])),
            self.wrap_serial(&roles.elements, sum),
        ])
    }

    /// `body` for each warp sharing the keys, one after another.
    fn each_warp(&mut self, warps: KeyWarps, body: impl FnOnce(&mut Self, ExprId) -> Stmt) -> Stmt {
        let extent = self.tree.loops()[warps.warp].extent;
        let var = self.kernel.vars.push(KernelVar::Loop(VarName::new("warp")));
        if let Some(range) = Interval::of_loop(extent) {
            self.insert_range(var, range);
        }
        let warp = self.kernel.exprs.var(var);
        let body = Box::new(body(self, warp));
        Stmt::For { var, extent, kind: ForKind::Serial, body }
    }
}
