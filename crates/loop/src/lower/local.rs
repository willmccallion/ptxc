//! Lowers the inputs held in registers, as TVM's `cache_read` to `"local"`
//! with `compute_at`: the elements of an input that a thread reads in one
//! iteration of a loop, a box over the coordinates of its tile spanning the
//! loops inside it that no axis binds. Each iteration first copies the box,
//! its rows in runs of adjacent elements that one vector access loads where
//! they are aligned, and the input's loads read the box instead. The copy
//! is from the input's shared tile, as CUTLASS's SIMT warp iterators load a
//! thread's fragment, or, of an input not staged, from the input itself, and
//! then holds what each element is read as (D179).

use super::cache::{TileContents, tile_size};
use super::context::Lowerer;
use super::parts::KernelParts;
use super::reindex::TileSpace;
use crate::compute::{ComputeDef, Scalar, TensorParamId, VarName};
use crate::expr::{ExprId, Interval, VarId};
use crate::schedule::{CacheId, LocalCache, LoopId, LoopTree, ScheduleError, shared_read};
use crate::stmt::{BufferId, ForKind, KernelVar, MemScope, Stmt, ValueExpr};
use ptxc_core::{ByteDType, Dim};

/// The bytes a vectorized copy from a shared tile moves at once where a row
/// allows, longest first: `ld.shared.v4` and `.v2` of 32-bit words.
const SHARED_RUN_BYTES: [u64; 2] = [16, 8];

/// The bytes one load of an input itself moves, longest first: also one
/// word, which holds several elements narrower than it.
const INPUT_RUN_BYTES: [u64; 3] = [16, 8, 4];

const BITS_PER_BYTE: u64 = 8;

/// What an input's registers are copied from.
#[derive(Clone, Debug)]
enum CopiedFrom {
    /// Its shared tile.
    Shared(CacheId),
    /// The input itself, for registers of these contents.
    Input(TileContents),
}

/// An input's elements held in a thread's registers.
#[derive(Clone, Debug)]
pub(super) struct LocalTile {
    pub(super) tensor: TensorParamId,
    pub(super) at: LoopId,
    pub(super) buffer: BufferId,
    from: CopiedFrom,
    /// The coordinates of the element a load reads, over the kernel's
    /// loops.
    coordinates: Vec<ExprId>,
    /// The coordinates of its first element.
    origin: Vec<ExprId>,
    extents: Vec<Dim>,
}

impl LocalTile {
    /// What it holds, if it is copied from its input itself.
    pub(super) const fn own_contents(&self) -> Option<&TileContents> {
        match &self.from {
            CopiedFrom::Shared(_) => None,
            CopiedFrom::Input(contents) => Some(contents),
        }
    }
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

/// `stmt` with the registers of `locals` allocated around it.
pub(super) fn allocate_locals(locals: &[LocalTile], stmt: Stmt) -> Stmt {
    locals
        .iter()
        .rev()
        .fold(stmt, |body, local| Stmt::Alloc { buffer: local.buffer, body: Box::new(body) })
}

impl Lowerer<'_, '_> {
    /// The extents of `local`'s box: each coordinate of its input's tile over
    /// the loops inside `local.at` that no axis binds.
    fn local_extents(&mut self, local: LocalCache) -> Result<Vec<Dim>, ScheduleError> {
        let name = &self.compute.inputs()[local.tensor].name;
        let (index, _) = shared_read(self.compute, local.tensor)?;
        let (_, coordinates) = self.tile_space(local.tensor, &index);
        let spanned = self.unbound_inside(local.at);
        coordinates.into_iter().map(|axis| self.tile_extent(axis, &spanned, name)).collect()
    }

    /// Makes each local cache's register buffer, with the `extents`
    /// validation found, after `stage` made the shared tiles.
    pub(super) fn stage_locals(&mut self, extents: &[Vec<Dim>]) {
        let tree = self.tree;
        for (local, extents) in tree.local_caches().iter().zip(extents) {
            // The schedule checked that the loads share an index.
            let Ok((index, padding)) = shared_read(self.compute, local.tensor) else { continue };
            let (space, coordinates) = self.tile_space(local.tensor, &index);
            let spanned = self.unbound_inside(local.at);
            let origin = coordinates
                .iter()
                .map(|&coordinate| self.first_point(coordinate, &spanned))
                .collect();
            let from = self.copied_from(local.tensor, (space, padding));
            let held = match &from {
                CopiedFrom::Shared(shared) => self.tiles[*shared].contents.held,
                CopiedFrom::Input(contents) => contents.held,
            };
            let name = format!("{}_local", self.compute.inputs()[local.tensor].name);
            let buffer = self.scratch(&name, held.get(), MemScope::Local, tile_size(extents));
            self.locals.push(LocalTile {
                tensor: local.tensor,
                at: local.at,
                buffer,
                from,
                coordinates,
                origin,
                extents: extents.clone(),
            });
        }
    }

    /// What registers holding `tensor` are copied from: its shared tile, if it
    /// is staged, or else the input, as what its elements are read as.
    fn copied_from(
        &self,
        tensor: TensorParamId,
        (space, padding): (TileSpace, Option<Scalar>),
    ) -> CopiedFrom {
        if let Some(shared) = self.shared_tile_of(tensor) {
            return CopiedFrom::Shared(shared);
        }
        let widened = self.compute.register_read(tensor).cloned();
        let own = self.compute.inputs()[tensor].dtype;
        let read = widened.as_ref().map_or(own, |read| self.compute.dtype_of(read));
        let held = ByteDType::holding(read);
        CopiedFrom::Input(TileContents { tensor, space, held, widened, padding })
    }

    /// The stage of `tensor`'s shared tile, if it is staged.
    fn shared_tile_of(&self, tensor: TensorParamId) -> Option<CacheId> {
        self.tiles
            .iter_enumerated()
            .find(|(_, tile)| tile.contents.tensor == tensor)
            .map(|(cache, _)| cache)
    }

    /// A load of `tensor` from its registers, if it is held in them.
    pub(super) fn local_load(&mut self, tensor: TensorParamId) -> Option<ValueExpr> {
        let local = self.locals.iter().find(|local| local.tensor == tensor)?.clone();
        let offsets = self.offsets(&local.coordinates, &local.origin);
        let index = self.linearize(&offsets, &local.extents);
        Some(ValueExpr::Load { buffer: local.buffer, index })
    }

    /// The register buffers held at `at` that `body` reads.
    pub(super) fn locals_read_in(&self, at: LoopId, body: &Stmt) -> Vec<LocalTile> {
        let read = |local: &&LocalTile| local.at == at && body.reads(local.buffer);
        self.locals.iter().filter(read).cloned().collect()
    }

    /// `body` after copying each of `locals`.
    pub(super) fn copy_locals_before(&mut self, locals: &[LocalTile], body: Stmt) -> Stmt {
        if locals.is_empty() {
            return body;
        }
        let mut steps: Vec<Stmt> = locals.iter().map(|local| self.copy_local(local)).collect();
        steps.push(body);
        Stmt::Seq(steps)
    }

    /// The thread's copy of `local`.
    fn copy_local(&mut self, local: &LocalTile) -> Stmt {
        match &local.from {
            CopiedFrom::Shared(shared) => self.copy_from_shared(local, *shared),
            CopiedFrom::Input(contents) => self.copy_from_input(local, contents),
        }
    }

    /// The copy of `local` from its `shared` tile, each run by a vectorized
    /// loop.
    fn copy_from_shared(&mut self, local: &LocalTile, shared: CacheId) -> Stmt {
        let run = self.shared_run(local, shared);
        let (mut loops, mut offsets) = self.run_loops(local, run);
        if let Some(first) = offsets.last_mut() {
            let element = self.copy_loop(local, Dim::new(run), ForKind::Vectorized, &mut loops);
            *first = self.kernel.exprs.add(*first, element);
        }
        let index = self.linearize(&offsets, &local.extents);
        let source = self.shared_position((local, shared), &offsets);
        let value = ValueExpr::Load { buffer: self.tiles[shared].buffer, index: source };
        inside(loops, Stmt::Store { buffer: local.buffer, index, value })
    }

    /// The copy of `local` from its input: each run's bytes, and what else
    /// its elements are read with, loaded into registers, and what `contents`
    /// holds for each computed from them, as a widened tile's fill does; or
    /// one element at a time where no run fits.
    fn copy_from_input(&mut self, local: &LocalTile, contents: &TileContents) -> Stmt {
        let length = self.input_run(local, contents);
        let (loops, offsets) = self.run_loops(local, length);
        let target = self.linearize(&offsets, &local.extents);
        let coordinates = self.places_from(&local.origin, &offsets);
        let place = self.input_place(contents, coordinates, target);
        if length == 1 {
            return inside(loops, self.element_copy(contents, local.buffer, place));
        }
        let registers = self.run_registers(contents, (length, Dim::new(1)));
        let only = self.constant(0);
        let load = self.load_run(contents, (&registers, only), &place);
        let compute = self.each_of_run(contents, length, ForKind::Unrolled, |this, element| {
            let value = this.held_in(contents, (&registers, only), element);
            let index = this.kernel.exprs.add(target, element);
            Stmt::Store { buffer: local.buffer, index, value }
        });
        inside(loops, registers.allocated_around(Stmt::Seq(vec![load, compute])))
    }

    /// Unrolled loops over `local`'s runs of `run` elements adjacent along
    /// its innermost coordinate, and the offset of a run's first element.
    fn run_loops(&mut self, local: &LocalTile, run: u64) -> (CopyLoops, Vec<ExprId>) {
        let mut loops = Vec::new();
        let mut offsets = Vec::new();
        let Some((innermost, outer)) = local.extents.split_last() else { return (loops, offsets) };
        for &extent in outer {
            offsets.push(self.copy_loop(local, extent, ForKind::Unrolled, &mut loops));
        }
        let runs = Dim::new(innermost.get() / run);
        let at = self.copy_loop(local, runs, ForKind::Unrolled, &mut loops);
        offsets.push(self.scaled(at, run));
        (loops, offsets)
    }

    /// A new copy loop over `extent` of `kind`, added to `loops`, and its
    /// variable's expression; a loop of one iteration is left out, its
    /// variable 0.
    fn copy_loop(
        &mut self,
        local: &LocalTile,
        extent: Dim,
        kind: ForKind,
        loops: &mut CopyLoops,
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

    /// The position in `shared`, the tile `local` is copied from, of its
    /// element at `offsets`.
    fn shared_position(
        &mut self,
        (local, shared): (&LocalTile, CacheId),
        offsets: &[ExprId],
    ) -> ExprId {
        let coordinates = self.places_from(&local.origin, offsets);
        let position = self.tile_position_at(shared, &coordinates);
        self.simplify(position)
    }

    /// The elements `local`'s copy from `shared` moves at once: the longest
    /// of `SHARED_RUN_BYTES` that divides its innermost extent and the
    /// tile's rows and whose every run starts aligned in the tile, or 1.
    fn shared_run(&mut self, local: &LocalTile, shared: CacheId) -> u64 {
        let element = self.tiles[shared].contents.held.element_size().get();
        let (Some(extent), Some(row)) =
            (local.extents.last(), self.tiles[shared].stored.last().copied())
        else {
            return 1;
        };
        let zeros: Vec<ExprId> = local.extents.iter().map(|_| self.constant(0)).collect();
        let first = self.shared_position((local, shared), &zeros);
        let fits = |run: &u64| {
            extent.get().is_multiple_of(*run)
                && row.get().is_multiple_of(*run)
                && self.kernel.exprs.is_multiple_of(first, *run)
        };
        SHARED_RUN_BYTES.iter().map(|bytes| bytes / element).find(fits).unwrap_or(1)
    }

    /// The elements `local`'s copy from its input loads at once: the longest
    /// of `INPUT_RUN_BYTES` that divides its innermost extent, starts aligned
    /// and is adjacent in the input; or 1, also where the padding outside the
    /// input is not zero, which a run does not fill, or the input is empty.
    fn input_run(&self, local: &LocalTile, contents: &TileContents) -> u64 {
        let dtype = self.compute.inputs()[contents.tensor].dtype;
        let has_other_padding =
            contents.padding.is_some_and(|padding| padding != Scalar::zero(dtype));
        let (Some(extent), Some(&origin)) = (local.extents.last(), local.origin.last()) else {
            return 1;
        };
        if has_other_padding || self.is_empty(contents.tensor) {
            return 1;
        }
        let fits = |run: &u64| {
            extent.get().is_multiple_of(*run)
                && self.kernel.exprs.is_multiple_of(origin, *run)
                && self.runs_in_input(contents, *run)
        };
        let elements = |bytes: &u64| bytes * BITS_PER_BYTE / dtype.bits().get();
        INPUT_RUN_BYTES.iter().map(elements).find(fits).unwrap_or(1)
    }
}

/// The loops of a copy, outermost first.
type CopyLoops = Vec<(VarId, Dim, ForKind)>;

/// `body` inside `loops`.
fn inside(loops: CopyLoops, body: Stmt) -> Stmt {
    loops.into_iter().rev().fold(body, |body, (var, extent, kind)| Stmt::For {
        var,
        extent,
        kind,
        body: Box::new(body),
    })
}
