//! The registers a thread keeps runs of a widened tile's elements in on
//! their way from the input: their bytes and what each is read with.

use super::cache::Tile;
use super::context::Lowerer;
use super::packed::in_memory;
use super::reindex::TileSpace;
use crate::compute::{TensorExpr, TensorParamId};
use crate::expr::{Expr, ExprId, VarId};
use crate::stmt::{BufferId, MemScope};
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
}

impl Lowerer<'_, '_> {
    /// Registers for `runs` runs of `length` elements of `tile`'s input,
    /// and for what each is read with.
    pub(super) fn run_registers(
        &mut self,
        tile: &Tile,
        (length, runs): (u64, Dim),
    ) -> RunRegisters {
        let input = &self.compute.inputs()[tile.tensor];
        let name = format!("{}_bytes", input.name);
        let (dtype, size) = in_memory(input.dtype, ElementCount::new(length * runs.get()));
        let bytes = self.scratch(&name, dtype.get(), MemScope::Local, size.get());
        let mut beside = Vec::new();
        for load in tile.widened.iter().flat_map(TensorExpr::loads) {
            if let TensorExpr::Load { tensor, index, .. } = load
                && *tensor != tile.tensor
            {
                beside.push(self.beside_registers(tile, (*tensor, index), (length, runs)));
            }
        }
        RunRegisters { length, bytes, beside }
    }

    /// Registers for what `tensor` holds at `index` for `runs` runs of
    /// `length` elements of `tile`'s input.
    fn beside_registers(
        &mut self,
        tile: &Tile,
        (tensor, index): (TensorParamId, &[ExprId]),
        (length, runs): (u64, Dim),
    ) -> BesideRegisters {
        let per_run = if self.is_shared_by_run(tile, index, length) { 1 } else { length };
        let input = &self.compute.inputs()[tensor];
        let (name, dtype) = (format!("{}_run", input.name), ByteDType::holding(input.dtype));
        let buffer = self.scratch(&name, dtype.get(), MemScope::Local, per_run * runs.get());
        BesideRegisters { tensor, index: index.to_vec(), buffer, per_run }
    }

    /// Whether `index` reads one element for every one of an aligned run of
    /// `length` of `tile`'s: each part of it leaves the axis the run goes
    /// along out, or counts blocks along it that hold whole runs.
    fn is_shared_by_run(&self, tile: &Tile, index: &[ExprId], length: u64) -> bool {
        let Some(along) = self.run_axis(tile) else { return false };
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

    /// The variable of the axis `tile`'s runs go along, its last.
    fn run_axis(&self, tile: &Tile) -> Option<VarId> {
        let axis = match &tile.space {
            TileSpace::Input { index } => self.compute.lone_axis(*index.last()?)?,
            TileSpace::Iteration { groups, .. } => *groups.last()?.last()?,
        };
        self.compute.axis_var(axis)
    }
}
