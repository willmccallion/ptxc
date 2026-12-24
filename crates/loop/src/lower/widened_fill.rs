//! A thread's copy of a run of a widened tile (D172): the run's bytes
//! loaded into registers as one vector access, each cast there, and the
//! run stored as another, as `cp.async` copies a run of a tile that holds
//! its input's own type.

use super::cache::Tile;
use super::context::Lowerer;
use super::fill::guarded_by;
use crate::compute::Scalar;
use crate::expr::ExprId;
use crate::stmt::{BufferId, Condition, ForKind, MemScope, Stmt, ValueExpr};
use ptxc_core::float::Overflow;
use ptxc_core::{DType, Dim};

/// The elements a thread widens at once where a tile allows, longest first:
/// 8 or 4 bytes of its input.
const RUNS: [u64; 2] = [8, 4];

/// The bytes the widest vector store moves.
const VECTOR_BYTES: u64 = 16;

/// The elements a thread may widen at once into a tile that holds `held`,
/// longest first.
pub(super) fn widened_runs(held: DType) -> impl Iterator<Item = u64> {
    RUNS.into_iter().filter(move |run| run * held.element_size().get() <= VECTOR_BYTES)
}

impl Lowerer<'_, '_> {
    /// `tile`'s run of `length` elements from `place` stored from
    /// `source`'s, widened, where every one of `in_input` holds, and as
    /// zeros where one fails.
    pub(super) fn widened_run_copy(
        &mut self,
        tile: &Tile,
        length: u64,
        (place, (source, position)): (ExprId, (BufferId, ExprId)),
        in_input: Vec<Condition>,
    ) -> Stmt {
        let input = &self.compute.inputs()[tile.tensor];
        let (name, stored) = (input.name.clone(), input.dtype);
        let bytes = self.scratch(&format!("{name}_bytes"), stored, MemScope::Local, length);
        let wide = self.scratch(&format!("{name}_wide"), tile.held, MemScope::Local, length);
        let mut steps = Vec::new();
        if !in_input.is_empty() {
            let zero = ValueExpr::Const(Scalar::zero(stored));
            steps.push(self.each_of_run(tile, length, ForKind::Vectorized, |_, at| Stmt::Store {
                buffer: bytes,
                index: at,
                value: zero,
            }));
        }
        let load = self.each_of_run(tile, length, ForKind::Vectorized, |this, at| {
            let index = this.kernel.exprs.add(position, at);
            let value = ValueExpr::Load { buffer: source, index };
            Stmt::Store { buffer: bytes, index: at, value }
        });
        steps.push(guarded_by(in_input, load));
        steps.push(self.each_of_run(tile, length, ForKind::Unrolled, |this, at| {
            let value = this.widened(tile, ValueExpr::Load { buffer: bytes, index: at });
            Stmt::Store { buffer: wide, index: at, value }
        }));
        steps.push(self.each_of_run(tile, length, ForKind::Vectorized, |this, at| {
            let index = this.kernel.exprs.add(place, at);
            let value = ValueExpr::Load { buffer: wide, index: at };
            Stmt::Store { buffer: tile.buffer, index, value }
        }));
        [wide, bytes]
            .into_iter()
            .fold(Stmt::Seq(steps), |body, buffer| Stmt::Alloc { buffer, body: Box::new(body) })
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

    /// `element` of `tile`'s input in the type the tile holds.
    pub(super) fn widened(&self, tile: &Tile, element: ValueExpr) -> ValueExpr {
        if tile.held == self.compute.inputs()[tile.tensor].dtype {
            return element;
        }
        let value = Box::new(element);
        ValueExpr::Cast { to: tile.held, overflow: Overflow::Saturate, value }
    }
}
