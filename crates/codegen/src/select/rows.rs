//! `FragmentReduceRows`: each lane combines its elements of a row, then
//! the four lanes holding the row combine theirs by two butterfly
//! shuffles, as FlashAttention-2's kernels reduce a row of scores, so every
//! lane holding the row ends with the same value.

use super::lanes::{GROUP_LANES, LaneLayout};
use super::values::Held;
use super::{CodegenError, Selector};
use crate::ast::ShuffleMode;
use ptxc_core::DType;
use ptxc_loop::{BinaryOp, FragmentTile, ReduceOp};

impl Selector<'_> {
    /// `rows[r] = op(rows[r], op over the columns of source[r, ..])`.
    pub(super) fn reduce_rows(
        &mut self,
        op: ReduceOp,
        [source, rows]: [FragmentTile; 2],
    ) -> Result<(), CodegenError> {
        let source_layout = self.fragment(source.buffer)?.layout();
        let rows_layout = self.fragment(rows.buffer)?.layout();
        let dtype = self.kernel.buffers()[source.buffer].dtype.get();
        for block in 0..rows_layout.elements() {
            let row = rows_layout.place(block)[0].offset;
            let partial = self.lane_partial(op, (source, source_layout), row)?;
            let partial = self.group_combined(op, partial, dtype)?;
            let slot = self.slot(rows, block)?;
            let running = self.load_at(dtype, &slot)?;
            let combined = self.combine(op, (running, partial), dtype)?;
            self.store_at(dtype, &slot, combined)?;
        }
        Ok(())
    }

    /// The lane's elements of `source`'s row at offset `row` from its group,
    /// combined.
    fn lane_partial(
        &mut self,
        op: ReduceOp,
        (source, layout): (FragmentTile, LaneLayout),
        row: u64,
    ) -> Result<Held, CodegenError> {
        let dtype = self.kernel.buffers()[source.buffer].dtype.get();
        let mut partial = None;
        for element in
            (0..layout.elements()).filter(|&element| layout.place(element)[0].offset == row)
        {
            let slot = self.slot(source, element)?;
            let value = self.load_at(dtype, &slot)?;
            partial = Some(match partial {
                Some(partial) => self.combine(op, (partial, value), dtype)?,
                None => value,
            });
        }
        partial.ok_or(CodegenError::Unsupported { op: "a row reduction of an empty row" })
    }

    /// `partial` combined with the group's other lanes', by butterflies
    /// over lanes 1, then 2 apart.
    fn group_combined(
        &mut self,
        op: ReduceOp,
        mut partial: Held,
        dtype: DType,
    ) -> Result<Held, CodegenError> {
        let mut distance = 1;
        while u64::from(distance) < GROUP_LANES {
            let other = self.shuffled(partial, ShuffleMode::Butterfly, distance);
            partial = self.combine(op, (partial, other), dtype)?;
            distance *= 2;
        }
        Ok(partial)
    }

    /// `a` and `b` combined by `op`.
    fn combine(
        &mut self,
        op: ReduceOp,
        (a, b): (Held, Held),
        dtype: DType,
    ) -> Result<Held, CodegenError> {
        let pairwise = match op {
            ReduceOp::Sum => BinaryOp::Add,
            ReduceOp::Prod => BinaryOp::Mul,
            ReduceOp::Max => BinaryOp::Max,
            ReduceOp::Min => BinaryOp::Min,
        };
        self.binary(pairwise, (a, b), dtype)
    }
}
