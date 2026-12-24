//! Lowers a softmax sum in one pass over its keys, as FlashAttention-2's
//! online softmax does (D111). Each row, a point of the spatial loops
//! inside the keys that the logit reads, keeps its running maximum and its
//! running sum of exponentials; each output element keeps its running
//! weighted sum. A key with a larger logit rescales both sums by
//! `exp(old max - new max)`, and the output is the weighted sum over the
//! sum once every key is in. The keys' innermost unrolled loops make a tile
//! of keys, whose products are taken together, so their loads overlap, and
//! which rescale the sums once, as FlashAttention-2's blocks do (D162). Warps sharing the keys each make a pass over
//! their own and fold their partial sums into the first's (D162).

mod steps;
mod tensor;
mod warps;

use super::context::Lowerer;
use super::guards::largest_at;
use crate::compute::{IterVarId, TensorExpr};
use crate::expr::{ExprId, VarId};
use crate::schedule::{Guard, LoopAnnotation, LoopId, LoopKind};
use crate::stmt::{BufferId, Condition, MemScope, Stmt};
use ptxc_core::{DType, Dim, Idx};
use std::collections::BTreeSet;
use warps::Passes;

/// The loops from the first key loop on, by role.
struct Roles {
    /// Every loop from the first key loop on, and those bound to warps
    /// sharing the keys and their lanes.
    inner: Vec<LoopId>,
    /// The loops over the keys outside a tile's, outermost first.
    keys: Vec<LoopId>,
    /// The loops over a tile's keys, outermost first.
    tile: Vec<LoopId>,
    /// The loops over the logit's product and the spatial loops the logit
    /// reads, in nest order: the product's nest.
    product: Vec<LoopId>,
    /// The spatial loops the logit reads: the rows.
    rows: Vec<LoopId>,
    /// Every spatial loop: the output elements.
    elements: Vec<LoopId>,
    /// The warps sharing the keys, if they are shared.
    warps: Option<KeyWarps>,
    /// That the current key is visible, where the softmax sum limits its
    /// keys (D119).
    visible: Option<Condition>,
    /// That the current key is one of the axis's, not a split's overhang.
    exists: Condition,
}

/// The warps sharing the keys.
#[derive(Clone, Copy)]
struct KeyWarps {
    /// The loop over the keys bound to `threadIdx.y`.
    warp: LoopId,
    /// The loop over the elements bound to `threadIdx.x`.
    lane: LoopId,
}

/// A row's running values, local buffers over the rows' points.
struct RowState {
    /// The logit's product, if it has one, of the product's type, for each
    /// key of the tile.
    product: Option<BufferId>,
    /// Each of the tile's keys' logit.
    logit: BufferId,
    /// Each of the tile's keys' `exp(logit - max)`.
    weight: BufferId,
    /// The largest logit so far.
    max: BufferId,
    /// The largest logit once the tile is in.
    peak: BufferId,
    /// The sum of `exp(logit - max)` so far.
    total: BufferId,
    /// What the tile rescales the sums by.
    rescale: BufferId,
    /// The maximum the tile's exponentials subtract: the new
    /// maximum, or 0 while it is negative infinity.
    shift: BufferId,
    /// The current row's element.
    index: ExprId,
    /// The current row and key's element, in the buffers with one for each
    /// key of the tile.
    key_index: ExprId,
}

impl RowState {
    /// Every buffer, for allocating.
    fn buffers(&self) -> Vec<BufferId> {
        let keys = [self.logit, self.weight];
        let running = [self.max, self.peak, self.total, self.rescale, self.shift];
        self.product.into_iter().chain(keys).chain(running).collect()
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
        let shared = self.key_warps(axis);
        let serial = self.serial_loops();
        let first = serial
            .iter()
            .position(|&id| self.tree.loops()[id].kind == LoopKind::Reduce)
            .unwrap_or(serial.len());
        let (outer, inner) = serial.split_at(first);
        let mut roles = self.roles(axis, logit, (inner, shared));
        roles.visible = visible.map(|visible| self.key_visible(axis, visible));
        let rows = self.row_state(logit, &roles);
        let weighted = self.weighted(&roles.elements);
        let init = self.initialise_sums(&roles, &rows, &weighted);
        let seen = self.tile_seen(&mut roles);
        let per_tile = Stmt::Seq(vec![
            self.product_nest(logit, &roles, &rows),
            self.share_product(logit, &roles, &rows),
            self.row_update(logit, &roles, &rows),
            self.element_update(value, &roles, &rows, &weighted),
        ]);
        let per_tile = match seen {
            Some(condition) => Stmt::If { condition, then: Box::new(per_tile), otherwise: None },
            None => per_tile,
        };
        let keys = self.wrap_serial(&roles.keys, per_tile);
        let write_back = self.write_sum_back(&roles, &rows, &weighted);
        let write_back = match roles.warps {
            Some(warps) => {
                let passes = Passes { roles: &roles, warps, rows: &rows, weighted: &weighted };
                self.merge_warps(passes, write_back)
            }
            None => write_back,
        };
        let body = rows.buffers().into_iter().chain([weighted.sum]).rev().fold(
            Stmt::Seq(vec![init, keys, write_back]),
            |body, buffer| Stmt::Alloc { buffer, body: Box::new(body) },
        );
        let body = match visible {
            Some(visible) => self.wrap_index_loads(visible, body),
            None => body,
        };
        self.wrap_loops(outer, body)
    }

    /// That the tile's first key is visible, where every row inside the keys
    /// shares the limit: past it the whole tile is skipped, its loads with
    /// it. A tile of one key then needs the limit nowhere else, so it is
    /// taken from `roles`.
    fn tile_seen(&mut self, roles: &mut Roles) -> Option<Condition> {
        let limit = roles.visible?;
        let read = self.kernel.exprs.vars(limit.bound);
        let by_row = self
            .serial_among(&roles.rows)
            .into_iter()
            .any(|id| read.contains(&VarId::new(id.index())));
        if by_row {
            return None;
        }
        if roles.tile.is_empty() {
            return roles.visible.take();
        }
        let firsts: Vec<(VarId, i64)> =
            roles.tile.iter().map(|id| (VarId::new(id.index()), 0)).collect();
        let index = largest_at(&mut self.kernel.exprs, limit.index, &firsts)?;
        Some(Condition { index: self.simplify(index), bound: limit.bound })
    }

    /// `body` inside those of `loops` that no axis binds.
    fn wrap_serial(&mut self, loops: &[LoopId], body: Stmt) -> Stmt {
        let serial = self.serial_among(loops);
        self.wrap_loops(&serial, body)
    }

    /// Those of `loops` that no axis binds.
    fn serial_among(&self, loops: &[LoopId]) -> Vec<LoopId> {
        let bound =
            |id: LoopId| matches!(self.tree.loops()[id].annotation, LoopAnnotation::Bound(_));
        loops.iter().copied().filter(|&id| !bound(id)).collect()
    }

    /// The loops by role: `inner`'s, of which validation put those over the
    /// keys, `axis`, first, so every other reduction loop is the product's,
    /// and those `warps` sharing the keys run.
    fn roles(
        &mut self,
        axis: IterVarId,
        logit: &TensorExpr,
        (inner, warps): (&[LoopId], Option<KeyWarps>),
    ) -> Roles {
        let key_loops = self.tree.loops_over(axis);
        let read = self.loops_read(logit, &key_loops);
        let bound = if warps.is_some() { self.thread_loops() } else { Vec::new() };
        let inner = [inner, &bound].concat();
        let (keys, rest): (Vec<LoopId>, Vec<LoopId>) =
            inner.iter().partition(|id| key_loops.contains(id));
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
        let serial_keys = self.serial_among(&keys);
        let (tile, keys) = keys.into_iter().partition(|&id| self.in_key_tile(id, &serial_keys));
        Roles { inner, keys, tile, product, rows, elements, warps, visible: None, exists }
    }

    /// Whether loop `id` is one of a tile's: one of `keys`, the serial key
    /// loops, unrolled as are all those inside it.
    fn in_key_tile(&self, id: LoopId, keys: &[LoopId]) -> bool {
        let unrolled = |id: &LoopId| self.tree.loops()[*id].annotation == LoopAnnotation::Unrolled;
        let from = keys.iter().position(|&key| key == id).unwrap_or(keys.len());
        !keys[from..].is_empty() && keys[from..].iter().all(unrolled)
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
    fn row_state(&mut self, logit: &TensorExpr, roles: &Roles) -> RowState {
        let (size, index) = self.points(&roles.rows);
        let (tile_size, key_index) = self.points(&[&roles.tile[..], &roles.rows].concat());
        let product = logit.reduction().map(|product| {
            let dtype = self.reduced_dtype(product);
            self.scratch("product", dtype, MemScope::Local, tile_size)
        });
        let mut local = |name: &str, size| self.scratch(name, DType::F32, MemScope::Local, size);
        RowState {
            product,
            logit: local("logit", tile_size),
            weight: local("weight", tile_size),
            max: local("max", size),
            peak: local("peak", size),
            total: local("total", size),
            rescale: local("rescale", size),
            shift: local("shift", size),
            index,
            key_index,
        }
    }

    /// The elements' weighted sums.
    fn weighted(&mut self, elements: &[LoopId]) -> Weighted {
        let (size, index) = self.points(elements);
        Weighted { sum: self.scratch("weighted", DType::F32, MemScope::Local, size), index }
    }

    /// The number of points of those of `loops` that no axis binds and the
    /// current one's position among them, row-major.
    fn points(&mut self, loops: &[LoopId]) -> (u64, ExprId) {
        let loops = self.serial_among(loops);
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

    /// Whether a guard bounding the keys also reads a loop outside a nest of
    /// `loops`, so `guards_within` leaves it to the product and the nest
    /// must check that its key exists: fusing the keys with the depth and
    /// splitting the fused loop unevenly makes one.
    fn key_unchecked(&self, roles: &Roles, loops: &[LoopId]) -> bool {
        let is_key = |id: &LoopId| roles.keys.contains(id) || roles.tile.contains(id);
        self.tree.guards().iter().any(|&guard| {
            let read = self.guard_loops(guard);
            read.iter().any(is_key) && !Self::is_within(&read, roles, loops)
        })
    }

    /// Whether a guard reading `read` can be checked in a nest of `loops`
    /// inside the keys: it reads no loop from the first key loop on but the
    /// keys and `loops`.
    fn is_within(read: &[LoopId], roles: &Roles, loops: &[LoopId]) -> bool {
        read.iter().all(|id| {
            let key = roles.keys.contains(id) || roles.tile.contains(id);
            key || !roles.inner.contains(id) || loops.contains(id)
        })
    }

    /// The loops `guard`'s index reads.
    fn guard_loops(&self, guard: Guard) -> Vec<LoopId> {
        let vars = self.tree.exprs().vars(guard.index);
        vars.iter().map(|var| LoopId::new(var.index())).collect()
    }
}
