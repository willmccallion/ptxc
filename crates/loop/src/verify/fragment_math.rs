//! Checks the statements that compute on fragments in registers: a row
//! reduction, an element-wise update, a pack of accumulators into a
//! multiplicand, and the aligned elements an update or loop reads.

use super::{Scope, VerifyError, same_type};
use crate::expr::{Interval, VarId};
use crate::stmt::{FragmentShape, FragmentTile, MemScope, ValueExpr};
use ptxc_core::{DType, Dim};

impl Scope<'_> {
    /// `rows` combines each row of `source`: a one-column fragment of as
    /// many rows and the same type.
    pub(super) fn reduce_rows(&self, [source, rows]: [FragmentTile; 2]) -> Result<(), VerifyError> {
        self.whole_warps()?;
        let reduced = self.fragment(source)?;
        self.shaped(rows, FragmentShape { rows: reduced.rows, columns: Dim::new(1) })?;
        same_type("a row reduction", self.dtype(source), self.dtype(rows))
    }

    /// Each element of `fragment` set to `value`, of its type: `row` and
    /// `column` bound within the tile and the element readable.
    pub(super) fn update(
        &self,
        fragment: FragmentTile,
        [row, column]: [VarId; 2],
        value: &ValueExpr,
    ) -> Result<(), VerifyError> {
        self.whole_warps()?;
        let shape = self.fragment(fragment)?;
        let mut inner = self.clone();
        for (var, extent) in [(row, shape.rows), (column, shape.columns)] {
            let _new = inner.bound.insert(var);
            if let Some(range) = Interval::of_loop(extent) {
                inner.facts.insert_range(var, range);
            }
        }
        inner.elements.push(fragment.buffer);
        same_type("a fragment update", self.dtype(fragment), inner.value(value)?)
    }

    /// `target`, `m × k`, packed from `source`'s `m × n` tiles: as many
    /// rows, `k` a multiple of `n`, every tile packed inside `source`'s
    /// buffer, and both of float types.
    pub(super) fn pack(&self, [source, target]: [FragmentTile; 2]) -> Result<(), VerifyError> {
        self.whole_warps()?;
        let (from, to) = (self.fragment(source)?, self.fragment(target)?);
        let width = from.columns.get();
        if to.rows != from.rows || width == 0 || !to.columns.get().is_multiple_of(width) {
            let name = self.kernel.buffers()[target.buffer].name.clone();
            let expected = FragmentShape { rows: from.rows, columns: to.columns };
            return Err(VerifyError::FragmentShape { fragment: name, expected, actual: to });
        }
        self.tiles_fit(source, to.columns.get() / width)?;
        for fragment in [source, target] {
            let dtype = self.dtype(fragment);
            if !dtype.is_float() {
                let place = "a fragment pack".to_owned();
                return Err(VerifyError::WrongType { place, expected: DType::F32, actual: dtype });
            }
        }
        Ok(())
    }

    /// Fails unless `count` tiles from `first` lie inside its buffer.
    fn tiles_fit(&self, first: FragmentTile, count: u64) -> Result<(), VerifyError> {
        let found = &self.kernel.buffers()[first.buffer];
        let shape = self.fragment(first)?;
        let tiles = found.size.get() / (shape.rows.get() * shape.columns.get()).max(1);
        let start = self.facts.bounds(self.kernel.exprs(), first.tile);
        let fits = start.zip(i64::try_from(count).ok()).zip(i64::try_from(tiles).ok()).is_some_and(
            |((start, count), tiles)| {
                start.max().checked_add(count).is_some_and(|end| end <= tiles)
            },
        );
        if fits { Ok(()) } else { Err(VerifyError::OutOfBounds(found.name.clone())) }
    }

    /// Fails unless `fragment` holds `expected` tiles.
    fn shaped(&self, fragment: FragmentTile, expected: FragmentShape) -> Result<(), VerifyError> {
        let actual = self.fragment(fragment)?;
        if actual == expected {
            return Ok(());
        }
        let name = self.kernel.buffers()[fragment.buffer].name.clone();
        Err(VerifyError::FragmentShape { fragment: name, expected, actual })
    }

    /// The type of `tile`'s element beside the one the innermost loop or
    /// update is at: a tile of as many rows, and as many columns or one.
    pub(super) fn aligned(&self, tile: FragmentTile) -> Result<DType, VerifyError> {
        let found = &self.kernel.buffers()[tile.buffer];
        let Some(&at) = self.elements.last() else {
            return Err(VerifyError::ElementOutsideEach(found.name.clone()));
        };
        let MemScope::Fragment(beside) = self.kernel.buffers()[at].scope else {
            return Err(VerifyError::NotFragment(self.kernel.buffers()[at].name.clone()));
        };
        let actual = self.fragment(tile)?;
        let columns_align = actual.columns == beside.columns || actual.columns.get() == 1;
        if actual.rows != beside.rows || !columns_align {
            let fragment = found.name.clone();
            return Err(VerifyError::FragmentShape { fragment, expected: beside, actual });
        }
        Ok(found.dtype.get())
    }
}
