//! A thread's copy of a run of a widened tile (D172): the run's bytes
//! loaded into registers as one vector access, each element unpacked and
//! cast there, and the run stored as another, as `cp.async` copies a run of
//! a tile that holds its input's own type.

use super::cache::Tile;
use super::context::Lowerer;
use super::fill::{Run, RunPlace, guarded_by, rounds};
use super::packed::in_memory;
use crate::compute::Scalar;
use crate::expr::ExprId;
use crate::stmt::{BufferId, ForKind, MemScope, Stmt, ValueExpr};
use ptxc_core::float::Overflow;
use ptxc_core::{ByteDType, DType, Dim, ElementCount};

/// The elements a thread widens at once where a tile allows, longest first.
const RUNS: [u64; 2] = [8, 4];

/// The bytes the widest vector store moves.
const VECTOR_BYTES: u64 = 16;

/// The bits the narrowest vector load moves: one register's.
const WORD_BITS: u64 = 32;

/// The elements, `stored` in its input, that a thread may widen at once into
/// a tile that holds `held`, longest first: a run is at least a word there,
/// and at most a vector in the tile.
pub(super) fn widened_runs(stored: DType, held: ByteDType) -> impl Iterator<Item = u64> {
    RUNS.into_iter().filter(move |run| {
        run * stored.bits().get() >= WORD_BITS && run * held.element_size().get() <= VECTOR_BYTES
    })
}

/// The fill of a widened tile in two parts, so other work can run between
/// them: `load` puts each thread's bytes in the registers `bytes`, and
/// `store` widens them into the tile.
pub(super) struct SplitFill {
    pub(super) bytes: BufferId,
    pub(super) load: Stmt,
    pub(super) store: Stmt,
}

/// The `length` elements from `first` in the registers `bytes`: a run on
/// its way into a widened tile.
#[derive(Clone, Copy)]
struct HeldRun {
    bytes: BufferId,
    first: ExprId,
    length: u64,
}

impl Lowerer<'_, '_> {
    /// `tile`'s run of `length` elements at `place` stored from its
    /// source's, widened, or as zeros where it lies outside the input.
    pub(super) fn widened_run_copy(&mut self, tile: &Tile, length: u64, place: RunPlace) -> Stmt {
        let bytes = self.run_bytes(tile, length);
        let held = HeldRun { bytes, first: self.constant(0), length };
        let target = place.target;
        let copy = vec![self.load_run(tile, held, place), self.store_run(tile, held, target)];
        Stmt::Alloc { buffer: bytes, body: Box::new(Stmt::Seq(copy)) }
    }

    /// `fill`'s copies of `tile` in runs of `run`, `length` elements each,
    /// in two parts, a thread's runs of every round held between them.
    pub(super) fn split_fill(
        &mut self,
        tile: &Tile,
        (run, length): (Run, u64),
        start: Option<ExprId>,
    ) -> SplitFill {
        let bytes = self.run_bytes(tile, length * rounds(tile, run).get());
        let each_run = |this: &mut Self, part: fn(&mut Self, &Tile, HeldRun, RunPlace) -> Stmt| {
            this.each_round(tile, run, ForKind::Unrolled, |this, round| {
                let first = this.scaled(round.0, length);
                let held = HeldRun { bytes, first: this.simplify(first), length };
                this.fill_round(tile, round, (run, start), |this, place| {
                    part(this, tile, held, place)
                })
            })
        };
        let load = each_run(self, Self::load_run);
        let store =
            each_run(self, |this, tile, held, place| this.store_run(tile, held, place.target));
        SplitFill { bytes, load, store }
    }

    /// Registers for `size` elements of `tile`'s input, packed as there.
    fn run_bytes(&mut self, tile: &Tile, size: u64) -> BufferId {
        let input = &self.compute.inputs()[tile.tensor];
        let name = format!("{}_bytes", input.name);
        let (dtype, size) = in_memory(input.dtype, ElementCount::new(size));
        self.scratch(&name, dtype.get(), MemScope::Local, size.get())
    }

    /// `held` loaded from `place`'s source, or zeros where it lies outside
    /// the input.
    fn load_run(&mut self, tile: &Tile, held: HeldRun, place: RunPlace) -> Stmt {
        let RunPlace { source: (source, position), in_input, .. } = place;
        let stored = self.compute.inputs()[tile.tensor].dtype;
        let (dtype, length) = in_memory(stored, ElementCount::new(held.length));
        let [first, position] = [held.first, position].map(|at| self.packed_index(stored, at));
        let mut steps = Vec::new();
        if !in_input.is_empty() {
            let zero = ValueExpr::Const(Scalar::zero(dtype.get()));
            steps.push(self.each_of_run(tile, length.get(), ForKind::Vectorized, |this, at| {
                let index = this.kernel.exprs.add(first, at);
                Stmt::Store { buffer: held.bytes, index, value: zero }
            }));
        }
        let load = self.each_of_run(tile, length.get(), ForKind::Vectorized, |this, at| {
            let index = this.kernel.exprs.add(first, at);
            let from = this.kernel.exprs.add(position, at);
            let value = ValueExpr::Load { buffer: source, index: from };
            Stmt::Store { buffer: held.bytes, index, value }
        });
        steps.push(guarded_by(in_input, load));
        Stmt::Seq(steps)
    }

    /// `held` widened and stored in `tile`'s buffer from `target`.
    fn store_run(&mut self, tile: &Tile, held: HeldRun, target: ExprId) -> Stmt {
        let name = format!("{}_wide", self.compute.inputs()[tile.tensor].name);
        let wide = self.scratch(&name, tile.held.get(), MemScope::Local, held.length);
        let stored = self.compute.inputs()[tile.tensor].dtype;
        let widen = self.each_of_run(tile, held.length, ForKind::Unrolled, |this, at| {
            let index = this.kernel.exprs.add(held.first, at);
            let element = this.packed_element((held.bytes, stored), index);
            let value = this.widened(tile, element);
            Stmt::Store { buffer: wide, index: at, value }
        });
        let store = self.each_of_run(tile, held.length, ForKind::Vectorized, |this, at| {
            let index = this.kernel.exprs.add(target, at);
            let value = ValueExpr::Load { buffer: wide, index: at };
            Stmt::Store { buffer: tile.buffer, index, value }
        });
        Stmt::Alloc { buffer: wide, body: Box::new(Stmt::Seq(vec![widen, store])) }
    }

    /// `body` of each of `length` elements, in a loop of `kind`.
    fn each_of_run(
        &mut self,
        tile: &Tile,
        length: u64,
        kind: ForKind,
        body: impl FnOnce(&mut Self, ExprId) -> Stmt,
    ) -> Stmt {
        let extent = Dim::new(length);
        let (var, at) = self.fill_var(tile.tensor, "run", extent);
        let body = Box::new(body(self, at));
        Stmt::For { var, extent, kind, body }
    }

    /// `element` of `tile`'s input, in whole bytes, in the type the tile
    /// holds.
    pub(super) fn widened(&self, tile: &Tile, element: ValueExpr) -> ValueExpr {
        if tile.held == ByteDType::holding(self.compute.inputs()[tile.tensor].dtype) {
            return element;
        }
        let value = Box::new(element);
        ValueExpr::Cast { to: tile.held.get(), overflow: Overflow::Saturate, value }
    }
}
