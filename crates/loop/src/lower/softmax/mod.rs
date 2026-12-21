//! Lowers a softmax sum in one pass over its keys, as FlashAttention-2's
//! online softmax does (D111). Each row, a point of the spatial loops
//! inside the keys that the logit reads, keeps its running maximum and its
//! running sum of exponentials; each output element keeps its running
//! weighted sum. A key with a larger logit rescales both sums by
//! `exp(old max - new max)`, and the output is the weighted sum over the
//! sum once every key is in.

mod steps;
mod tensor;

use super::context::Lowerer;
use crate::compute::{IterVarId, TensorExpr};
use crate::expr::{ExprId, VarId};
use crate::schedule::{Guard, LoopId, LoopKind};
use crate::stmt::{BufferId, Condition, MemScope, Stmt};
use ptxc_core::{DType, Dim, Idx};
use std::collections::BTreeSet;

/// The loops from the first key loop on, by role.
struct Roles {
    /// Every loop from the first key loop on.
    inner: Vec<LoopId>,
    /// The loops over the keys, outermost first.
    keys: Vec<LoopId>,
    /// The loops over the logit's product and the spatial loops the logit
    /// reads, in nest order: the product's nest.
    product: Vec<LoopId>,
    /// The spatial loops the logit reads: the rows.
    rows: Vec<LoopId>,
    /// Every spatial loop: the output elements.
    elements: Vec<LoopId>,
    /// That the current key is visible, where the softmax sum limits its
    /// keys (D119).
    visible: Option<Condition>,
    /// That the current key is one of the axis's, not a split's overhang.
    exists: Condition,
}

/// A row's running values, local buffers over the rows' points.
struct RowState {
    /// The logit's product, if it has one, of the product's type.
    product: Option<BufferId>,
    /// The current key's logit.
    logit: BufferId,
    /// The largest logit so far.
    max: BufferId,
    /// The sum of `exp(logit - max)` so far.
    total: BufferId,
    /// What the current key rescales the sums by.
    rescale: BufferId,
    /// The current key's `exp(logit - max)`.
    weight: BufferId,
    /// The maximum the current key's exponentials subtract: the new
    /// maximum, or 0 while it is negative infinity.
    shift: BufferId,
    /// The current row's element.
    index: ExprId,
}

impl RowState {
    /// Every buffer, for allocating.
    fn buffers(&self) -> Vec<BufferId> {
        let running = [self.logit, self.max, self.total, self.rescale, self.weight, self.shift];
        self.product.into_iter().chain(running).collect()
    }
}

/// An output element's running weighted sum, a local buffer over the
/// elements' points.
struct Weighted {
    sum: BufferId,
    index: ExprId,
}

impl Lowerer<'_, '_> {
    /// The loops computing the one output, whose expression holds the
    /// softmax sum over `axis` of `value` by `logit`, up to `visible`.
    pub(super) fn softmax_sum(
        &mut self,
        (axis, visible): (IterVarId, Option<ExprId>),
        logit: &TensorExpr,
        value: &TensorExpr,
    ) -> Stmt {
        let serial = self.serial_loops();
        let first = serial
            .iter()
            .position(|&id| self.tree.loops()[id].kind == LoopKind::Reduce)
            .unwrap_or(serial.len());
        let (outer, inner) = serial.split_at(first);
        let mut roles = self.roles(axis, logit, inner);
        roles.visible = visible.map(|visible| self.key_visible(axis, visible));
        let rows = self.row_state(logit, &roles.rows);
        let weighted = self.weighted(&roles.elements);
        let init = self.initialise_sums(&roles, &rows, &weighted);
        let per_key = Stmt::Seq(vec![
            self.product_nest(logit, &roles, &rows),
            self.row_update(logit, &roles, &rows),
            self.element_update(value, &roles, &rows, &weighted),
        ]);
        let keys = self.wrap_loops(&roles.keys, per_key);
        let write_back = self.write_sum_back(&roles, &rows, &weighted);
        let body = rows.buffers().into_iter().chain([weighted.sum]).rev().fold(
            Stmt::Seq(vec![init, keys, write_back]),
            |body, buffer| Stmt::Alloc { buffer, body: Box::new(body) },
        );
        self.wrap_loops(outer, body)
    }

    /// `inner`'s loops by role; validation put the loops over the keys,
    /// `axis`, first, so every other reduction loop is the product's.
    fn roles(&mut self, axis: IterVarId, logit: &TensorExpr, inner: &[LoopId]) -> Roles {
        let key_loops = self.tree.loops_over(axis);
        let read = self.loops_read(logit, &key_loops);
        let keys: Vec<LoopId> =
            inner.iter().copied().take_while(|id| key_loops.contains(id)).collect();
        let rest = &inner[keys.len()..];
        let exists = Condition {
            index: self.tree.axis_index(axis),
            bound: self.extent(self.compute.iter_vars()[axis].extent),
        };
        let elements: Vec<LoopId> = rest
            .iter()
            .copied()
            .filter(|&id| self.tree.loops()[id].kind == LoopKind::Spatial)
            .collect();
        let rows: Vec<LoopId> = elements.iter().copied().filter(|id| read.contains(id)).collect();
        let product: Vec<LoopId> = rest
            .iter()
            .copied()
            .filter(|id| self.tree.loops()[*id].kind == LoopKind::Reduce || rows.contains(id))
            .collect();
        Roles { inner: inner.to_vec(), keys, product, rows, elements, visible: None, exists }
    }

    /// The condition that the current key along `axis` is at or before
    /// `visible`, the compute-level limit.
    pub(super) fn key_visible(&mut self, axis: IterVarId, visible: ExprId) -> Condition {
        let index = self.tree.axis_index(axis);
        let limit = self.translate(visible);
        let one = self.constant(1);
        let bound = self.kernel.exprs.add(limit, one);
        Condition { index, bound: self.simplify(bound) }
    }

    /// `stmt` run only for a visible key, where the softmax sum limits them.
    fn when_visible(roles: &Roles, stmt: Stmt) -> Stmt {
        match roles.visible {
            Some(condition) => Stmt::If { condition, then: Box::new(stmt), otherwise: None },
            None => stmt,
        }
    }

    /// The loops other than `keys` whose variables `logit`'s indices read,
    /// of which the spatial ones are the rows.
    fn loops_read(&mut self, logit: &TensorExpr, keys: &[LoopId]) -> BTreeSet<LoopId> {
        let mut read = BTreeSet::new();
        for index in logit.indices() {
            let translated = self.translate(index);
            let simplified = self.simplify(translated);
            read.extend(
                self.kernel.exprs.vars(simplified).into_iter().map(|var| LoopId::new(var.index())),
            );
        }
        read.retain(|id| !keys.contains(id));
        read
    }

    /// The rows' running values, the product's of `logit`'s product type.
    fn row_state(&mut self, logit: &TensorExpr, rows: &[LoopId]) -> RowState {
        let (size, index) = self.points(rows);
        let product = logit.reduction().map(|product| {
            let dtype = self.reduced_dtype(product);
            self.scratch("product", dtype, MemScope::Local, size)
        });
        let mut running = |name: &str| self.scratch(name, DType::F32, MemScope::Local, size);
        RowState {
            product,
            logit: running("logit"),
            max: running("max"),
            total: running("total"),
            rescale: running("rescale"),
            weight: running("weight"),
            shift: running("shift"),
            index,
        }
    }

    /// The elements' weighted sums.
    fn weighted(&mut self, elements: &[LoopId]) -> Weighted {
        let (size, index) = self.points(elements);
        Weighted { sum: self.scratch("weighted", DType::F32, MemScope::Local, size), index }
    }

    /// The number of points of `loops` and the current one's position
    /// among them, row-major.
    fn points(&mut self, loops: &[LoopId]) -> (u64, ExprId) {
        let extents: Vec<Dim> = loops.iter().map(|&id| self.tree.loops()[id].extent).collect();
        let size = extents.iter().map(|dim| dim.get()).product::<u64>().max(1);
        let vars: Vec<ExprId> =
            loops.iter().map(|&id| self.kernel.exprs.var(VarId::new(id.index()))).collect();
        (size, self.linearize(&vars, &extents))
    }

    /// The guards a nest of `loops` inside the keys checks.
    fn guards_within(&self, roles: &Roles, loops: &[LoopId]) -> Vec<Guard> {
        let guards = self.tree.guards().iter().copied();
        guards.filter(|&guard| Self::is_within(&self.guard_loops(guard), roles, loops)).collect()
    }

    /// `nest`, a step inside the keys around `loops`, run only for a key of
    /// the axis where a guard bounding the keys also reads a loop outside
    /// it, which `guards_within` leaves to the product: fusing the keys with
    /// the depth and splitting the fused loop unevenly makes one.
    fn when_key_exists(&self, roles: &Roles, loops: &[LoopId], nest: Stmt) -> Stmt {
        let unchecked = self.tree.guards().iter().any(|&guard| {
            let read = self.guard_loops(guard);
            read.iter().any(|id| roles.keys.contains(id)) && !Self::is_within(&read, roles, loops)
        });
        if !unchecked {
            return nest;
        }
        Stmt::If { condition: roles.exists, then: Box::new(nest), otherwise: None }
    }

    /// Whether a guard reading `read` can be checked in a nest of `loops`
    /// inside the keys: it reads no loop from the first key loop on but the
    /// keys and `loops`.
    fn is_within(read: &[LoopId], roles: &Roles, loops: &[LoopId]) -> bool {
        read.iter()
            .all(|id| !roles.inner.contains(id) || roles.keys.contains(id) || loops.contains(id))
    }

    /// The loops `guard`'s index reads.
    fn guard_loops(&self, guard: Guard) -> Vec<LoopId> {
        let vars = self.tree.exprs().vars(guard.index);
        vars.iter().map(|var| LoopId::new(var.index())).collect()
    }
}
