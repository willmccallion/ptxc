//! `FragmentUpdate` and `FragmentPack`, once per warp, and the aligned
//! elements an update or a `FragmentEach` reads beside its own.

use super::RunError;
use super::grid::Block;
use super::value::{Value, round};
use crate::expr::VarId;
use crate::stmt::{FragmentTile, ValueExpr};
use ptxc_core::float::Overflow;

impl Block<'_, '_> {
    /// Sets each element of each warp's tile of `fragment` to `value`,
    /// evaluated in the warp's first lane with `row` and `column` bound.
    pub(super) fn update(
        &mut self,
        fragment: FragmentTile,
        [row_var, column_var]: [VarId; 2],
        value: &ValueExpr,
        active: &[usize],
    ) -> Result<(), RunError> {
        self.each_warp(active, |block, lead| {
            let placed = block.placed(fragment, lead)?;
            for (row, column) in placed.elements() {
                let as_index = |value: u64| i64::try_from(value).map_err(|_| RunError::Index);
                block.set_var(lead, row_var, as_index(row)?);
                block.set_var(lead, column_var, as_index(column)?);
                block.elements.push(placed.element(row, column)?);
                let updated = block.value(value, lead);
                let _done = block.elements.pop();
                block.store(placed.buffer, placed.position(row, column)?, updated?, lead)?;
            }
            Ok(())
        })
    }

    /// `target[r, c] = source[tile + c / n][r, c % n]` for each warp,
    /// rounded to `target`'s type.
    pub(super) fn pack(
        &mut self,
        [source, target]: [FragmentTile; 2],
        active: &[usize],
    ) -> Result<(), RunError> {
        let dtype = self.grid.kernel.buffers()[target.buffer].dtype;
        self.each_warp(active, |block, lead| {
            let (first, target) = (block.placed(source, lead)?, block.placed(target, lead)?);
            let width = first.shape.columns.get();
            for (row, column) in target.elements() {
                let tile = first.after(column / width)?;
                let value = block.load(tile.buffer, tile.position(row, column % width)?, lead)?;
                let packed = round(value.float(), dtype, Overflow::NonFinite);
                block.store(target.buffer, target.position(row, column)?, packed, lead)?;
            }
            Ok(())
        })
    }

    /// The element of `tile` at the row of the element the innermost
    /// `FragmentEach` or `FragmentUpdate` is at, and at its column where
    /// the tile has more than one.
    pub(super) fn aligned(&mut self, tile: FragmentTile, thread: usize) -> Result<Value, RunError> {
        let at = *self.elements.last().ok_or(RunError::Index)?;
        let placed = self.placed(tile, thread)?;
        let column = if placed.shape.columns.get() == 1 { 0 } else { at.column };
        if at.row >= placed.shape.rows.get() || column >= placed.shape.columns.get() {
            return Err(RunError::Index);
        }
        self.load(placed.buffer, placed.position(at.row, column)?, thread)
    }
}
