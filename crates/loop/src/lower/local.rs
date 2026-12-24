//! Lowers the inputs held in registers, as TVM's `cache_read` to `"local"`
//! with `compute_at`: the elements of an input's shared tile that a thread
//! reads in one iteration of a loop, a box over the tile's coordinates
//! spanning the loops inside it that no axis binds. Each iteration first
//! copies the box from the tile, its rows in runs of adjacent elements
//! that a vectorized loop copies as one access where they are 8 or 16
//! aligned bytes, as CUTLASS's SIMT warp iterators load a thread's
//! fragment, and the input's loads read the box instead.

use super::cache::tile_size;
use super::context::Lowerer;
use super::parts::KernelParts;
use crate::compute::{ComputeDef, TensorParamId, VarName};
use crate::expr::{ExprId, Interval, VarId};
use crate::schedule::{CacheId, LocalCache, LoopId, LoopTree, ScheduleError};
use crate::stmt::{BufferId, ForKind, KernelVar, MemScope, Stmt, ValueExpr};
use ptxc_core::Dim;

/// The bytes a vectorized copy moves at once where a row allows, longest
/// first: `ld.shared.v4` and `.v2` of 32-bit words.
const RUN_BYTES: [u64; 2] = [16, 8];

/// An input's elements held in a thread's registers.
#[derive(Clone, Debug)]
pub(super) struct LocalTile {
    pub(super) tensor: TensorParamId,
    pub(super) at: LoopId,
    pub(super) buffer: BufferId,
    /// The shared tile it is copied from.
    shared: CacheId,
    /// The coordinates of its first element.
    origin: Vec<ExprId>,
    extents: Vec<Dim>,
}

/// Each local cache's extents, per coordinate of its input's shared tile,
/// if each coordinate grows affinely over the loops it spans.
pub(crate) fn local_extents(
    compute: &ComputeDef,
    tree: &LoopTree,
) -> Result<Vec<Vec<Dim>>, ScheduleError> {
    let mut parts = KernelParts::of(tree);
    let mut lowerer = Lowerer::new(&mut parts, compute, tree);
    tree.local_caches().iter().map(|&local| lowerer.local_extents(local)).collect()
}

impl Lowerer<'_, '_> {
    /// The extents of `local`'s box: each coordinate of its input's shared
    /// tile over the loops inside `local.at` that no axis binds.
    fn local_extents(&mut self, local: LocalCache) -> Result<Vec<Dim>, ScheduleError> {
        let tree = self.tree;
        let name = &self.compute.inputs()[local.tensor].name;
        let cache = tree.caches().iter().find(|cache| cache.tensor == local.tensor);
        let cache = cache.ok_or_else(|| ScheduleError::LocalUnstaged(name.clone()))?;
        let (_, coordinates) = self.tile_space(cache);
        let spanned = self.unbound_inside(local.at);
        coordinates.into_iter().map(|axis| self.tile_extent(axis, &spanned, name)).collect()
    }

    /// Makes each local cache's register buffer, with the `extents`
    /// validation found, after `stage` made the shared tiles.
    pub(super) fn stage_locals(&mut self, extents: &[Vec<Dim>]) {
        let tree = self.tree;
        for (local, extents) in tree.local_caches().iter().zip(extents) {
            // Validation checked that every local cache's input is staged.
            let Some(shared) = self.shared_tile_of(local.tensor) else { continue };
            let spanned = self.unbound_inside(local.at);
            let coordinates = self.tiles[shared].coordinates.clone();
            let origin = coordinates
                .iter()
                .map(|&coordinate| self.first_point(coordinate, &spanned))
                .collect();
            let input = &self.compute.inputs()[local.tensor];
            let name = format!("{}_local", input.name);
            let held = self.tiles[shared].held;
            let buffer = self.scratch(&name, held.get(), MemScope::Local, tile_size(extents));
            let local = LocalTile {
                tensor: local.tensor,
                at: local.at,
                buffer,
                shared,
                origin,
                extents: extents.clone(),
            };
            self.locals.push(local);
        }
    }

    /// The stage of `tensor`'s shared tile, if it is staged.
    fn shared_tile_of(&self, tensor: TensorParamId) -> Option<CacheId> {
        self.tiles.iter_enumerated().find(|(_, tile)| tile.tensor == tensor).map(|(cache, _)| cache)
    }

    /// A load of `tensor` from its registers, if it is held in them.
    pub(super) fn local_load(&mut self, tensor: TensorParamId) -> Option<ValueExpr> {
        let local = self.locals.iter().find(|local| local.tensor == tensor)?.clone();
        let coordinates = self.tiles[local.shared].coordinates.clone();
        let offsets = self.offsets(&coordinates, &local.origin);
        let index = self.linearize(&offsets, &local.extents);
        Some(ValueExpr::Load { buffer: local.buffer, index })
    }

    /// The register buffers held at `at` that `body` reads.
    pub(super) fn locals_read_in(&self, at: LoopId, body: &Stmt) -> Vec<LocalTile> {
        let read = |local: &&LocalTile| local.at == at && body.reads(local.buffer);
        self.locals.iter().filter(read).cloned().collect()
    }

    /// `body` after copying each of `locals` from its shared tile.
    pub(super) fn copy_locals_before(&mut self, locals: &[LocalTile], body: Stmt) -> Stmt {
        if locals.is_empty() {
            return body;
        }
        let mut steps: Vec<Stmt> = locals.iter().map(|local| self.copy_local(local)).collect();
        steps.push(body);
        Stmt::Seq(steps)
    }

    /// The thread's copy of `local` from its shared tile: an unrolled loop
    /// per coordinate it spans, the innermost split into runs of `run`
    /// adjacent elements, each copied by a vectorized loop.
    fn copy_local(&mut self, local: &LocalTile) -> Stmt {
        let run = self.local_run(local);
        let mut loops = Vec::new();
        let mut offsets = Vec::new();
        let last = local.extents.len().saturating_sub(1);
        for (position, &extent) in local.extents.iter().enumerate() {
            let offset = if position == last {
                self.run_offset(local, (extent, run), &mut loops)
            } else {
                self.copy_loop(local, extent, ForKind::Unrolled, &mut loops)
            };
            offsets.push(offset);
        }
        let copy = self.local_element_copy(local, &offsets);
        loops.into_iter().rev().fold(copy, |body, (var, extent, kind)| Stmt::For {
            var,
            extent,
            kind,
            body: Box::new(body),
        })
    }

    /// The offset along the innermost coordinate, `extent` long, copied in
    /// runs of `run`: `r * run + e`, for the run `r`, unrolled, and the
    /// element `e` in it, vectorized; with runs of one element, one
    /// unrolled loop.
    fn run_offset(
        &mut self,
        local: &LocalTile,
        (extent, run): (Dim, u64),
        loops: &mut Vec<(VarId, Dim, ForKind)>,
    ) -> ExprId {
        if run == 1 {
            return self.copy_loop(local, extent, ForKind::Unrolled, loops);
        }
        let runs = Dim::new(extent.get() / run);
        let first = self.copy_loop(local, runs, ForKind::Unrolled, loops);
        let element = self.copy_loop(local, Dim::new(run), ForKind::Vectorized, loops);
        let length = self.extent(Dim::new(run));
        let scaled = self.kernel.exprs.mul(first, length);
        self.kernel.exprs.add(scaled, element)
    }

    /// A new copy loop over `extent` of `kind`, added to `loops`, and its
    /// variable's expression; a loop of one iteration is left out, its
    /// variable 0.
    fn copy_loop(
        &mut self,
        local: &LocalTile,
        extent: Dim,
        kind: ForKind,
        loops: &mut Vec<(VarId, Dim, ForKind)>,
    ) -> ExprId {
        if extent.get() == 1 {
            return self.constant(0);
        }
        let input = &self.compute.inputs()[local.tensor].name;
        let name = VarName::new(format!("{input}_local_{}", loops.len()));
        let var = self.kernel.vars.push(KernelVar::Loop(name));
        if let Some(range) = Interval::of_loop(extent) {
            self.insert_range(var, range);
        }
        loops.push((var, extent, kind));
        self.kernel.exprs.var(var)
    }

    /// `local`'s element at `offsets` from its origin stored from its
    /// shared tile.
    fn local_element_copy(&mut self, local: &LocalTile, offsets: &[ExprId]) -> Stmt {
        let index = self.linearize(offsets, &local.extents);
        let source = self.shared_position(local, offsets);
        let buffer = self.tiles[local.shared].buffer;
        let value = ValueExpr::Load { buffer, index: source };
        Stmt::Store { buffer: local.buffer, index, value }
    }

    /// The position in `local`'s shared tile of its element at `offsets`.
    fn shared_position(&mut self, local: &LocalTile, offsets: &[ExprId]) -> ExprId {
        let coordinates: Vec<ExprId> = local
            .origin
            .iter()
            .zip(offsets)
            .map(|(&origin, &offset)| {
                let coordinate = self.kernel.exprs.add(origin, offset);
                self.simplify(coordinate)
            })
            .collect();
        let position = self.tile_position_at(local.shared, &coordinates);
        self.simplify(position)
    }

    /// The elements `local`'s copy moves at once: the longest of
    /// `RUN_BYTES` that divides its innermost extent and the shared tile's
    /// rows and whose every run starts aligned in the tile, or 1.
    fn local_run(&mut self, local: &LocalTile) -> u64 {
        let element = self.tiles[local.shared].held.element_size().get();
        let (Some(extent), Some(row)) =
            (local.extents.last(), self.tiles[local.shared].stored.last().copied())
        else {
            return 1;
        };
        let zeros: Vec<ExprId> = local.extents.iter().map(|_| self.constant(0)).collect();
        let first = self.shared_position(local, &zeros);
        let fits = |this: &Self, run: u64| {
            extent.get().is_multiple_of(run)
                && row.get().is_multiple_of(run)
                && this.kernel.exprs.is_multiple_of(first, run)
        };
        RUN_BYTES.iter().map(|bytes| bytes / element).find(|&run| fits(self, run)).unwrap_or(1)
    }
}
