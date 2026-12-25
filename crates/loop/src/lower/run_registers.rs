//! The registers a thread keeps runs of an input's elements in on their way
//! into a tile that holds what each is read as (D177): their bytes and what
//! else they are read with, such as their block's scale, and the values
//! computed from them there.

use super::cache::TileContents;
use super::context::Lowerer;
use super::fill::{RunPlace, guarded_by};
use super::packed::in_memory;
use super::reindex::TileSpace;
use crate::compute::{Scalar, TensorExpr, TensorParamId};
use crate::expr::{Expr, ExprId, VarId};
use crate::stmt::{BufferId, ForKind, MemScope, Stmt, ValueExpr};
use ptxc_core::{ByteDType, Dim, ElementCount};

/// The registers a thread's runs of `length` elements each wait in, on
/// their way into a widened tile.
pub(super) struct RunRegisters {
    pub(super) length: u64,
    /// The input's elements, packed as there.
    pub(super) bytes: BufferId,
    pub(super) beside: Vec<BesideRegisters>,
}

/// The registers of what a run's elements are read with from another input.
pub(super) struct BesideRegisters {
    pub(super) tensor: TensorParamId,
    pub(super) index: Vec<ExprId>,
    pub(super) buffer: BufferId,
    /// The elements of each run: one it shares, or one for each of its own.
    pub(super) per_run: u64,
}

impl BesideRegisters {
    /// Whether these hold what `load` reads.
    pub(super) fn holds(&self, load: &TensorExpr) -> bool {
        let TensorExpr::Load { tensor, index, .. } = load else { return false };
        (*tensor, index) == (self.tensor, &self.index)
    }
}

impl RunRegisters {
    /// Every buffer of them.
    pub(super) fn buffers(&self) -> Vec<BufferId> {
        let beside = self.beside.iter().map(|beside| beside.buffer);
        std::iter::once(self.bytes).chain(beside).collect()
    }

    /// `body` with them allocated around it.
    pub(super) fn allocated_around(&self, body: Stmt) -> Stmt {
        let buffers = self.buffers().into_iter().rev();
        buffers.fold(body, |body, buffer| Stmt::Alloc { buffer, body: Box::new(body) })
    }
}

impl Lowerer<'_, '_> {
    /// Registers for `runs` runs of `length` elements of `contents`' input,
    /// and for what each is read with.
    pub(super) fn run_registers(
        &mut self,
        contents: &TileContents,
        (length, runs): (u64, Dim),
    ) -> RunRegisters {
        let input = &self.compute.inputs()[contents.tensor];
        let name = format!("{}_bytes", input.name);
        let (dtype, size) = in_memory(input.dtype, ElementCount::new(length * runs.get()));
        let bytes = self.scratch(&name, dtype.get(), MemScope::Local, size.get());
        let mut beside = Vec::new();
        for load in contents.widened.iter().flat_map(TensorExpr::loads) {
            if let TensorExpr::Load { tensor, index, .. } = load
                && *tensor != contents.tensor
            {
                beside.push(self.beside_registers(contents, (*tensor, index), (length, runs)));
            }
        }
        RunRegisters { length, bytes, beside }
    }

    /// Registers for what `tensor` holds at `index` for `runs` runs of
    /// `length` elements of `contents`' input.
    fn beside_registers(
        &mut self,
        contents: &TileContents,
        (tensor, index): (TensorParamId, &[ExprId]),
        (length, runs): (u64, Dim),
    ) -> BesideRegisters {
        let per_run = if self.is_shared_by_run(contents, index, length) { 1 } else { length };
        let input = &self.compute.inputs()[tensor];
        let (name, dtype) = (format!("{}_run", input.name), ByteDType::holding(input.dtype));
        let buffer = self.scratch(&name, dtype.get(), MemScope::Local, per_run * runs.get());
        BesideRegisters { tensor, index: index.to_vec(), buffer, per_run }
    }

    /// Whether `index` reads one element for every one of an aligned run of
    /// `length` of `contents`': each part of it leaves the axis the run goes
    /// along out, or counts blocks along it that hold whole runs.
    fn is_shared_by_run(&self, contents: &TileContents, index: &[ExprId], length: u64) -> bool {
        let Some(along) = self.run_axis(contents) else { return false };
        let exprs = self.compute.exprs();
        index.iter().all(|&part| {
            let counts_blocks = match exprs.get(part) {
                Expr::FloorDiv(index, block) => {
                    exprs.get(index) == Expr::Var(along) && exprs.is_multiple_of(block, length)
                }
                _ => false,
            };
            counts_blocks || !exprs.vars(part).contains(&along)
        })
    }

    /// The variable of the axis `contents`' runs go along, its last.
    fn run_axis(&self, contents: &TileContents) -> Option<VarId> {
        let axis = match &contents.space {
            TileSpace::Input { index } => self.compute.lone_axis(*index.last()?)?,
            TileSpace::Iteration { groups, .. } => *groups.last()?.last()?,
        };
        self.compute.axis_var(axis)
    }

    /// What a tile of `contents`, widened or not, holds for the input's
    /// `element` at `coordinates`.
    pub(super) fn held_value(
        &mut self,
        contents: &TileContents,
        coordinates: &[ExprId],
        element: &ValueExpr,
    ) -> ValueExpr {
        let Some(widened) = &contents.widened else { return element.clone() };
        self.read_with(widened, &mut |this, load| match load {
            TensorExpr::Load { tensor, index, .. } if *tensor != contents.tensor => {
                this.beside(contents, coordinates, (*tensor, index))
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

    /// What `tensor`, another input than `contents`', holds at `index` for the
    /// tile's element at `coordinates`, which place it.
    fn beside(
        &mut self,
        contents: &TileContents,
        coordinates: &[ExprId],
        (tensor, index): (TensorParamId, &[ExprId]),
    ) -> ValueExpr {
        let axes = self.axes_at(contents, coordinates);
        let position = self.input_position_at(tensor, index, &axes);
        self.input_element(tensor, position)
    }

    /// The run at `place` loaded into `registers`' run `at`, or zeros where
    /// it lies outside the input.
    pub(super) fn load_run(
        &mut self,
        contents: &TileContents,
        (registers, at): (&RunRegisters, ExprId),
        place: &RunPlace,
    ) -> Stmt {
        let mut steps = Vec::new();
        if !place.in_input.is_empty() {
            steps.extend(self.clear_run(contents, (registers, at)));
        }
        let mut loads = vec![self.load_bytes(contents, (registers, at), place)];
        for beside in &registers.beside {
            loads.push(self.load_beside(contents, (beside, at), place));
        }
        steps.push(guarded_by(place.in_input.clone(), Stmt::Seq(loads)));
        Stmt::Seq(steps)
    }

    /// Zeros in `registers`' run `at`.
    fn clear_run(
        &mut self,
        contents: &TileContents,
        (registers, at): (&RunRegisters, ExprId),
    ) -> Vec<Stmt> {
        let stored = self.compute.inputs()[contents.tensor].dtype;
        let (dtype, length) = in_memory(stored, ElementCount::new(registers.length));
        let mut runs = vec![(registers.bytes, dtype.get(), length.get(), ForKind::Vectorized)];
        runs.extend(registers.beside.iter().map(|beside| {
            let dtype = self.kernel.buffers[beside.buffer].dtype;
            (beside.buffer, dtype.get(), beside.per_run, ForKind::Unrolled)
        }));
        let clear = |(buffer, dtype, length, kind)| {
            let first = self.scaled(at, length);
            self.each_of_run(contents, length, kind, |this, element| {
                let index = this.kernel.exprs.add(first, element);
                Stmt::Store { buffer, index, value: ValueExpr::Const(Scalar::zero(dtype)) }
            })
        };
        runs.into_iter().map(clear).collect()
    }

    /// The bytes of the run at `place` loaded into `registers`' run `at`.
    fn load_bytes(
        &mut self,
        contents: &TileContents,
        (registers, at): (&RunRegisters, ExprId),
        place: &RunPlace,
    ) -> Stmt {
        let (buffer, position) = place.from;
        let stored = self.compute.inputs()[contents.tensor].dtype;
        let (_, length) = in_memory(stored, ElementCount::new(registers.length));
        let first = self.scaled(at, length.get());
        let position = self.packed_index(stored, position);
        self.each_of_run(contents, length.get(), ForKind::Vectorized, |this, at| {
            let index = this.kernel.exprs.add(first, at);
            let from = this.kernel.exprs.add(position, at);
            let value = ValueExpr::Load { buffer, index: from };
            Stmt::Store { buffer: registers.bytes, index, value }
        })
    }

    /// What the run at `place` is read with loaded into `beside`'s run `at`.
    fn load_beside(
        &mut self,
        contents: &TileContents,
        (beside, at): (&BesideRegisters, ExprId),
        place: &RunPlace,
    ) -> Stmt {
        let first = self.scaled(at, beside.per_run);
        self.each_of_run(contents, beside.per_run, ForKind::Unrolled, |this, at| {
            let mut coordinates = place.coordinates.clone();
            if let Some(last) = coordinates.last_mut() {
                *last = this.kernel.exprs.add(*last, at);
            }
            let index = this.kernel.exprs.add(first, at);
            let value = this.beside(contents, &coordinates, (beside.tensor, &beside.index));
            Stmt::Store { buffer: beside.buffer, index, value }
        })
    }

    /// What a tile of `contents` holds for the `element`th of `registers`' run
    /// `at`.
    pub(super) fn held_in(
        &mut self,
        contents: &TileContents,
        (registers, at): (&RunRegisters, ExprId),
        element: ExprId,
    ) -> ValueExpr {
        let stored = self.compute.inputs()[contents.tensor].dtype;
        let first = self.scaled(at, registers.length);
        let index = self.kernel.exprs.add(first, element);
        let own = self.packed_element((registers.bytes, stored), index);
        let Some(widened) = &contents.widened else { return own };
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
    pub(super) fn each_of_run(
        &mut self,
        contents: &TileContents,
        length: u64,
        kind: ForKind,
        body: impl FnOnce(&mut Self, ExprId) -> Stmt,
    ) -> Stmt {
        if length == 1 {
            let only = self.constant(0);
            return body(self, only);
        }
        let extent = Dim::new(length);
        let (var, at) = self.fill_var(contents.tensor, "run", extent);
        let body = Box::new(body(self, at));
        Stmt::For { var, extent, kind, body }
    }
}
