//! A thread's copy of a run of a widened tile (D172, D177): the run's bytes,
//! and what else its elements are read with, such as their block's scale,
//! loaded into registers, each element's value computed there, and the run
//! stored as one vector access, as `cp.async` copies a run of a tile that
//! holds its input's own elements.

use super::cache::Tile;
use super::context::Lowerer;
use super::fill::{Run, RunPlace, guarded_by, rounds};
use super::packed::in_memory;
use super::run_registers::{BesideRegisters, RunRegisters};
use crate::compute::{Scalar, TensorExpr, TensorParamId};
use crate::expr::ExprId;
use crate::stmt::{BufferId, ForKind, MemScope, Stmt, ValueExpr};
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
/// them: `load` puts what each thread reads in the `registers`, and `store`
/// widens it into the tile.
pub(super) struct SplitFill {
    pub(super) registers: Vec<BufferId>,
    pub(super) load: Stmt,
    pub(super) store: Stmt,
}

impl Lowerer<'_, '_> {
    /// `tile`'s run of `length` elements at `place` stored from its
    /// source's, widened, or as zeros where it lies outside the input.
    pub(super) fn widened_run_copy(&mut self, tile: &Tile, length: u64, place: &RunPlace) -> Stmt {
        let registers = self.run_registers(tile, (length, Dim::new(1)));
        let only = self.constant(0);
        let copy = vec![
            self.load_run(tile, (&registers, only), place),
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
        let registers = self.run_registers(tile, (length, rounds(tile, run)));
        let mut each_run =
            |part: fn(&mut Self, &Tile, (&RunRegisters, ExprId), &RunPlace) -> Stmt| {
                self.each_round(tile, run, ForKind::Unrolled, |this, round| {
                    this.fill_round(tile, round, (run, start), |this, place| {
                        part(this, tile, (&registers, round.0), &place)
                    })
                })
            };
        let load = each_run(Self::load_run);
        let store = each_run(Self::store_run);
        SplitFill { registers: registers.buffers(), load, store }
    }

    /// What `tile`, widened or not, holds for its input's `element` at
    /// `coordinates`.
    pub(super) fn held_value(
        &mut self,
        tile: &Tile,
        coordinates: &[ExprId],
        element: &ValueExpr,
    ) -> ValueExpr {
        let Some(widened) = &tile.widened else { return element.clone() };
        self.read_with(widened, &mut |this, load| match load {
            TensorExpr::Load { tensor, index, .. } if *tensor != tile.tensor => {
                this.beside(tile, coordinates, (*tensor, index))
            }
            _ => element.clone(),
        })
    }

    /// `read`, what a widened tile holds for an element, with what `load`
    /// gives for each of its loads.
    fn read_with(
        &mut self,
        read: &TensorExpr,
        load: &mut dyn FnMut(&mut Self, &TensorExpr) -> ValueExpr,
    ) -> ValueExpr {
        let value = self.operation(read, &mut |this, operand| this.read_with(operand, load));
        value.unwrap_or_else(|| load(self, read))
    }

    /// What `tensor`, another input than `tile`'s, holds at `index` for the
    /// tile's element at `coordinates`, which place it.
    fn beside(
        &mut self,
        tile: &Tile,
        coordinates: &[ExprId],
        (tensor, index): (TensorParamId, &[ExprId]),
    ) -> ValueExpr {
        let axes = self.axes_at(tile, coordinates);
        let position = self.input_position_at(tensor, index, &axes);
        self.input_element(tensor, position)
    }

    /// The run at `place` loaded into `registers`' run `at`, or zeros where
    /// it lies outside the input.
    fn load_run(
        &mut self,
        tile: &Tile,
        (registers, at): (&RunRegisters, ExprId),
        place: &RunPlace,
    ) -> Stmt {
        let mut steps = Vec::new();
        if !place.in_input.is_empty() {
            steps.extend(self.clear_run(tile, (registers, at)));
        }
        let mut loads = vec![self.load_bytes(tile, (registers, at), place)];
        for beside in &registers.beside {
            loads.push(self.load_beside(tile, (beside, at), place));
        }
        steps.push(guarded_by(place.in_input.clone(), Stmt::Seq(loads)));
        Stmt::Seq(steps)
    }

    /// Zeros in `registers`' run `at`.
    fn clear_run(&mut self, tile: &Tile, (registers, at): (&RunRegisters, ExprId)) -> Vec<Stmt> {
        let stored = self.compute.inputs()[tile.tensor].dtype;
        let (dtype, length) = in_memory(stored, ElementCount::new(registers.length));
        let mut runs = vec![(registers.bytes, dtype.get(), length.get(), ForKind::Vectorized)];
        runs.extend(registers.beside.iter().map(|beside| {
            let dtype = self.kernel.buffers[beside.buffer].dtype;
            (beside.buffer, dtype.get(), beside.per_run, ForKind::Unrolled)
        }));
        let clear = |(buffer, dtype, length, kind)| {
            let first = self.scaled(at, length);
            self.each_of_run(tile, length, kind, |this, element| {
                let index = this.kernel.exprs.add(first, element);
                Stmt::Store { buffer, index, value: ValueExpr::Const(Scalar::zero(dtype)) }
            })
        };
        runs.into_iter().map(clear).collect()
    }

    /// The bytes of the run at `place` loaded into `registers`' run `at`.
    fn load_bytes(
        &mut self,
        tile: &Tile,
        (registers, at): (&RunRegisters, ExprId),
        place: &RunPlace,
    ) -> Stmt {
        let (source, position) = place.source;
        let stored = self.compute.inputs()[tile.tensor].dtype;
        let (_, length) = in_memory(stored, ElementCount::new(registers.length));
        let first = self.scaled(at, length.get());
        let position = self.packed_index(stored, position);
        self.each_of_run(tile, length.get(), ForKind::Vectorized, |this, at| {
            let index = this.kernel.exprs.add(first, at);
            let from = this.kernel.exprs.add(position, at);
            let value = ValueExpr::Load { buffer: source, index: from };
            Stmt::Store { buffer: registers.bytes, index, value }
        })
    }

    /// What the run at `place` is read with loaded into `beside`'s run `at`.
    fn load_beside(
        &mut self,
        tile: &Tile,
        (beside, at): (&BesideRegisters, ExprId),
        place: &RunPlace,
    ) -> Stmt {
        let first = self.scaled(at, beside.per_run);
        self.each_of_run(tile, beside.per_run, ForKind::Unrolled, |this, at| {
            let mut coordinates = place.coordinates.clone();
            if let Some(last) = coordinates.last_mut() {
                *last = this.kernel.exprs.add(*last, at);
            }
            let index = this.kernel.exprs.add(first, at);
            let value = this.beside(tile, &coordinates, (beside.tensor, &beside.index));
            Stmt::Store { buffer: beside.buffer, index, value }
        })
    }

    /// `registers`' run `at` widened and stored in `tile`'s buffer at
    /// `place`.
    fn store_run(
        &mut self,
        tile: &Tile,
        (registers, at): (&RunRegisters, ExprId),
        place: &RunPlace,
    ) -> Stmt {
        let name = format!("{}_wide", self.compute.inputs()[tile.tensor].name);
        let wide = self.scratch(&name, tile.held.get(), MemScope::Local, registers.length);
        let widen = self.each_of_run(tile, registers.length, ForKind::Unrolled, |this, element| {
            let value = this.held_in(tile, (registers, at), element);
            Stmt::Store { buffer: wide, index: element, value }
        });
        let store = self.each_of_run(tile, registers.length, ForKind::Vectorized, |this, at| {
            let index = this.kernel.exprs.add(place.target, at);
            let value = ValueExpr::Load { buffer: wide, index: at };
            Stmt::Store { buffer: tile.buffer, index, value }
        });
        Stmt::Alloc { buffer: wide, body: Box::new(Stmt::Seq(vec![widen, store])) }
    }

    /// What `tile` holds for the `element`th of `registers`' run `at`.
    fn held_in(
        &mut self,
        tile: &Tile,
        (registers, at): (&RunRegisters, ExprId),
        element: ExprId,
    ) -> ValueExpr {
        let stored = self.compute.inputs()[tile.tensor].dtype;
        let first = self.scaled(at, registers.length);
        let index = self.kernel.exprs.add(first, element);
        let own = self.packed_element((registers.bytes, stored), index);
        let Some(widened) = &tile.widened else { return own };
        self.read_with(widened, &mut |this, load| {
            let Some(beside) = registers.beside.iter().find(|beside| beside.holds(load)) else {
                return own.clone();
            };
            let first = this.scaled(at, beside.per_run);
            let index =
                if beside.per_run == 1 { first } else { this.kernel.exprs.add(first, element) };
            ValueExpr::Load { buffer: beside.buffer, index }
        })
    }

    /// `body` of each of `length` elements, in a loop of `kind`, or with no
    /// loop for one.
    fn each_of_run(
        &mut self,
        tile: &Tile,
        length: u64,
        kind: ForKind,
        body: impl FnOnce(&mut Self, ExprId) -> Stmt,
    ) -> Stmt {
        if length == 1 {
            let only = self.constant(0);
            return body(self, only);
        }
        let extent = Dim::new(length);
        let (var, at) = self.fill_var(tile.tensor, "run", extent);
        let body = Box::new(body(self, at));
        Stmt::For { var, extent, kind, body }
    }
}
