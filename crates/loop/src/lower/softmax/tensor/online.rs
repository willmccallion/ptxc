//! The online softmax between a tensorized softmax sum's two products: each
//! row's maximum, the rescale its growth makes, the exponentials, and the
//! row's running sum, all in registers (D115).

use super::{Fragments, Steps};
use crate::compute::{BinaryOp, InfSign, ReduceOp, Scalar, UnaryOp, VarName};
use crate::expr::VarId;
use crate::lower::combine::identity;
use crate::lower::context::Lowerer;
use crate::schedule::TensorizedSoftmax;
use crate::stmt::{BufferId, FragmentTile, KernelVar, Stmt, ValueExpr};
use ptxc_core::{DType, Dim, Idx};

/// A warp's per-row values, one-column fragments of the tile's rows.
pub(super) struct RowState {
    /// The largest logit so far.
    max: FragmentTile,
    /// The largest before the current keys.
    previous: FragmentTile,
    /// What the exponentials subtract: the maximum, or 0 while it is
    /// negative infinity, so keys hidden so far weigh nothing.
    shift: FragmentTile,
    /// What the current keys rescale the sums by.
    rescale: FragmentTile,
    /// The sum of exponentials so far.
    pub(super) total: FragmentTile,
    /// The variables an update of these fragments binds.
    place: [VarId; 2],
}

impl RowState {
    pub(super) fn buffers(&self) -> [BufferId; 5] {
        [self.max, self.previous, self.shift, self.rescale, self.total].map(|tile| tile.buffer)
    }
}

const fn aligned(tile: FragmentTile) -> ValueExpr {
    ValueExpr::Aligned(tile)
}

fn binary(op: BinaryOp, lhs: ValueExpr, rhs: ValueExpr) -> ValueExpr {
    ValueExpr::Binary(op, Box::new(lhs), Box::new(rhs))
}

/// `e^value` by the GPU's approximate exponential: the weights and rescale
/// a tensorized softmax sum packs into f16 need no more (D137).
fn exp(value: ValueExpr) -> ValueExpr {
    ValueExpr::Unary(UnaryOp::FastExp, Box::new(value))
}

const fn zero() -> Scalar {
    Scalar::zero(DType::F32)
}

impl Lowerer<'_, '_> {
    /// One-column f32 fragments of the tile's rows.
    pub(super) fn warp_rows(&mut self, tile: &TensorizedSoftmax) -> RowState {
        let rows = tile.tile.instruction.shape.m;
        let fragment = |this: &mut Self, name: &str| {
            let buffer = this.fragment_buffer((name, DType::F32), [rows, Dim::new(1)], 1);
            FragmentTile { buffer, tile: this.constant(0) }
        };
        let place =
            ["row", "one"].map(|name| self.kernel.vars.push(KernelVar::Loop(VarName::new(name))));
        RowState {
            max: fragment(self, "max"),
            previous: fragment(self, "previous"),
            shift: fragment(self, "shift"),
            rescale: fragment(self, "rescale"),
            total: fragment(self, "total"),
            place,
        }
    }

    /// The maximum at the lowest f32, as a maximum starts, and the sum and
    /// the output tiles at 0.
    pub(super) fn initial_state(
        &mut self,
        rows: &RowState,
        fragments: &Fragments,
        steps: &Steps,
    ) -> Stmt {
        let lowest = identity(ReduceOp::Max, DType::F32);
        let output = Stmt::FragmentFill { fragment: fragments.output, value: zero() };
        Stmt::Seq(vec![
            Stmt::FragmentFill { fragment: rows.max, value: lowest },
            Stmt::FragmentFill { fragment: rows.total, value: zero() },
            self.wrap_loops(&steps.elements, output),
        ])
    }

    /// The current keys' scores folded into the rows: the maximum grown,
    /// the sum and the output rescaled by `exp(previous - new maximum)`,
    /// the scores exponentiated and added to the sum.
    pub(super) fn online_softmax(
        &mut self,
        rows: &RowState,
        fragments: &Fragments,
        steps: &Steps,
    ) -> Stmt {
        let update = |fragment, value| {
            let [row, column] = rows.place;
            Stmt::FragmentUpdate { fragment, row, column, value }
        };
        let unbounded =
            ValueExpr::Unary(UnaryOp::IsInf(InfSign::Negative), Box::new(aligned(rows.max)));
        let shift = ValueExpr::Select {
            condition: Box::new(unbounded),
            then: Box::new(ValueExpr::Const(zero())),
            otherwise: Box::new(aligned(rows.max)),
        };
        let rescale = exp(binary(BinaryOp::Sub, aligned(rows.previous), aligned(rows.shift)));
        let element = |tile: FragmentTile| ValueExpr::Element(tile.buffer);
        let block: Vec<_> = steps.block.into_iter().collect();
        let each_score =
            |this: &mut Self, stmts: Vec<Stmt>| this.wrap_loops(&block, Stmt::Seq(stmts));
        let mut stmts = vec![update(rows.previous, aligned(rows.max))];
        let maxima = fragments
            .scores
            .iter()
            .map(|&scores| reduce(ReduceOp::Max, scores, rows.max))
            .collect();
        stmts.push(each_score(self, maxima));
        stmts.extend([update(rows.shift, shift), update(rows.rescale, rescale)]);
        let mut weights = Vec::new();
        for &scores in &fragments.scores {
            let [row, column] = self.element_place();
            let weight = exp(binary(BinaryOp::Sub, element(scores), aligned(rows.shift)));
            weights.push(Stmt::FragmentUpdate { fragment: scores, row, column, value: weight });
        }
        stmts.push(each_score(self, weights));
        let total = binary(BinaryOp::Mul, element(rows.total), aligned(rows.rescale));
        stmts.push(update(rows.total, total));
        let sums = fragments
            .scores
            .iter()
            .map(|&scores| reduce(ReduceOp::Sum, scores, rows.total))
            .collect();
        stmts.push(each_score(self, sums));
        let output = fragments.output;
        let rescaled = binary(BinaryOp::Mul, element(output), aligned(rows.rescale));
        let [row, column] = self.element_place();
        let rescaled = Stmt::FragmentUpdate { fragment: output, row, column, value: rescaled };
        stmts.push(self.wrap_loops(&steps.elements, rescaled));
        Stmt::Seq(stmts)
    }

    /// Fresh variables for an element's row and column, which an update
    /// binds and its value need not read.
    fn element_place(&mut self) -> [VarId; 2] {
        ["at_row", "at_column"]
            .map(|name| self.kernel.vars.push(KernelVar::Loop(VarName::new(name))))
    }

    /// The output stored from each output tile over its row's sum.
    pub(super) fn tensor_write_back(
        &mut self,
        tile: &TensorizedSoftmax,
        rows: &RowState,
        fragments: &Fragments,
        steps: &Steps,
    ) -> Stmt {
        let [m, n, _] = tile.tile.loops.map(|id| VarId::new(id.index()));
        let output = fragments.output;
        let result = binary(BinaryOp::Div, ValueExpr::Element(output.buffer), aligned(rows.total));
        let store = self.store_output(&result);
        let each =
            Stmt::FragmentEach { fragment: output, row: m, column: n, body: Box::new(store) };
        self.wrap_loops(&steps.elements, each)
    }
}

const fn reduce(op: ReduceOp, source: FragmentTile, rows: FragmentTile) -> Stmt {
    Stmt::FragmentReduceRows { op, source, rows }
}
