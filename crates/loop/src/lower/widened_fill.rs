//! A thread's copy of a run of a widened tile (D172, D177): the run's bytes,
//! and what else its elements are read with, such as their block's scale,
//! loaded into registers, each element's value computed there, and the run
//! stored as one vector access, as `cp.async` copies a run of a tile that
//! holds its input's own elements.

use super::cache::Tile;
use super::context::Lowerer;
use super::fill::{Run, RunPlace, rounds};
use super::run_registers::RunRegisters;
use crate::expr::ExprId;
use crate::stmt::{BufferId, ForKind, MemScope, Stmt, ValueExpr};
use ptxc_core::{ByteDType, DType, Dim};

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
/// them: `load` puts what each thread reads in the `registers`, and `store`
/// widens it into the tile.
pub(super) struct SplitFill {
    pub(super) registers: Vec<BufferId>,
    pub(super) load: Stmt,
    pub(super) store: Stmt,
}

impl Lowerer<'_, '_> {
    /// `tile`'s run of `length` elements at `place` stored from its
    /// input's, widened, or as zeros where it lies outside the input.
    pub(super) fn widened_run_copy(&mut self, tile: &Tile, length: u64, place: &RunPlace) -> Stmt {
        let registers = self.run_registers(&tile.contents, (length, Dim::new(1)));
        let only = self.constant(0);
        let copy = vec![
            self.load_run(&tile.contents, (&registers, only), place),
            self.store_run(tile, (&registers, only), place),
        ];
        registers
            .buffers()
            .into_iter()
            .rev()
            .fold(Stmt::Seq(copy), |body, buffer| Stmt::Alloc { buffer, body: Box::new(body) })
    }

    /// `fill`'s copies of `tile` in runs of `run`, `length` elements each,
    /// in two parts, a thread's runs of every round held between them.
    pub(super) fn split_fill(
        &mut self,
        tile: &Tile,
        (run, length): (Run, u64),
        start: Option<ExprId>,
    ) -> SplitFill {
        let registers = self.run_registers(&tile.contents, (length, rounds(tile, run)));
        let mut each_run =
            |part: fn(&mut Self, &Tile, (&RunRegisters, ExprId), &RunPlace) -> Stmt| {
                self.each_round(tile, run, ForKind::Unrolled, |this, round| {
                    this.fill_round(tile, round, (run, start), |this, place| {
                        part(this, tile, (&registers, round.0), &place)
                    })
                })
            };
        let load = each_run(|this, tile, run, place| this.load_run(&tile.contents, run, place));
        let store = each_run(Self::store_run);
        SplitFill { registers: registers.buffers(), load, store }
    }

    /// `registers`' run `at` widened and stored in `tile`'s buffer at
    /// `place`.
    fn store_run(
        &mut self,
        tile: &Tile,
        (registers, at): (&RunRegisters, ExprId),
        place: &RunPlace,
    ) -> Stmt {
        let name = format!("{}_wide", self.compute.inputs()[tile.contents.tensor].name);
        let wide = self.scratch(&name, tile.contents.held.get(), MemScope::Local, registers.length);
        let widen = self.each_of_run(
            &tile.contents,
            registers.length,
            ForKind::Unrolled,
            |this, element| {
                let value = this.held_in(&tile.contents, (registers, at), element);
                Stmt::Store { buffer: wide, index: element, value }
            },
        );
        let store =
            self.each_of_run(&tile.contents, registers.length, ForKind::Vectorized, |this, at| {
                let index = this.kernel.exprs.add(place.target, at);
                let value = ValueExpr::Load { buffer: wide, index: at };
                Stmt::Store { buffer: tile.buffer, index, value }
            });
        Stmt::Alloc { buffer: wide, body: Box::new(Stmt::Seq(vec![widen, store])) }
    }
}
