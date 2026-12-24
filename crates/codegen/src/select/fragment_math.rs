//! Selects computing on fragments in registers (D114): an update element by
//! element, the elements aligned with the one being updated or visited,
//! and a pack of accumulator tiles into a multiplicand. Each lane works on
//! its own elements: an aligned element and a packed one must lie in the
//! same lane as the element they go with, which the layouts give for an
//! accumulator's rows and for `m16n8` accumulators packed into an `m16k16`
//! multiplicand; any other pairing is refused.

use super::lanes::LaneLayout;
use super::memory::Place;
use super::values::Held;
use super::{CodegenError, Selector};
use ptxc_loop::{Expr, FragmentTile, Interval, MemScope, ValueExpr, VarId};

/// The element a `FragmentEach` or `FragmentUpdate` is at: its tile's lane
/// layout and its number in the lane.
#[derive(Clone, Copy)]
pub(super) struct ElementPlace {
    layout: LaneLayout,
    element: u64,
}

impl Selector<'_> {
    /// Binds `row` and `column` to the lane's `element` of `fragment` under
    /// `layout`, and the element's value; where it is.
    pub(super) fn enter_element(
        &mut self,
        fragment: FragmentTile,
        [row, column]: [VarId; 2],
        (layout, element): (LaneLayout, u64),
    ) -> Result<Place, CodegenError> {
        let [at_row, at_column] = self.lane_place(layout, element)?;
        let _row = self.vars.insert(row, at_row);
        let _column = self.vars.insert(column, at_column);
        let slot = self.slot(fragment, element)?;
        let dtype = self.kernel.buffers()[fragment.buffer].dtype.get();
        let value = self.load_at(dtype, &slot)?;
        let _previous = self.elements.insert(fragment.buffer, value);
        self.places.push(ElementPlace { layout, element });
        Ok(slot)
    }

    /// Leaves the element `enter_element` entered.
    pub(super) fn leave_element(&mut self, fragment: FragmentTile) {
        let _last = self.elements.remove(&fragment.buffer);
        let _place = self.places.pop();
    }

    /// Records the ranges of `fragment`'s rows and columns for `row` and
    /// `column`.
    pub(super) fn bound_within(&mut self, fragment: FragmentTile, [row, column]: [VarId; 2]) {
        if let MemScope::Fragment(shape) = self.kernel.buffers()[fragment.buffer].scope {
            for (var, extent) in [(row, shape.rows), (column, shape.columns)] {
                if let Some(range) = Interval::of_loop(extent) {
                    self.ranges.insert(var, range);
                }
            }
        }
    }

    /// Sets each of the lane's elements of `fragment`'s tile to `value`.
    pub(super) fn update_fragment(
        &mut self,
        fragment: FragmentTile,
        place: [VarId; 2],
        value: &ValueExpr,
    ) -> Result<(), CodegenError> {
        let layout = self.fragment(fragment.buffer)?.layout();
        let dtype = self.kernel.buffers()[fragment.buffer].dtype.get();
        self.bound_within(fragment, place);
        for element in 0..layout.elements() {
            let slot = self.enter_element(fragment, place, (layout, element))?;
            let outer = self.known.clone();
            let updated = self.value(value)?;
            self.known.leave_element(outer);
            self.store_at(dtype, &slot, updated)?;
            self.leave_element(fragment);
            self.known.forget_reads_of(fragment.buffer);
        }
        Ok(())
    }

    /// The lane's element of `tile` beside the element being updated or
    /// visited: at its row, and at its column where `tile` has more than
    /// one.
    pub(super) fn aligned(&mut self, tile: FragmentTile) -> Result<Held, CodegenError> {
        let at = *self.places.last().ok_or(CodegenError::Unbound)?;
        let [row, column] = at.layout.place(at.element);
        let layout = self.fragment(tile.buffer)?.layout();
        let found = &self.kernel.buffers()[tile.buffer];
        let one_column =
            matches!(found.scope, MemScope::Fragment(shape) if shape.columns.get() == 1);
        let dtype = found.dtype.get();
        let beside = (0..layout.elements()).find(|&element| {
            let [other_row, other_column] = layout.place(element);
            other_row == row && (one_column || other_column == column)
        });
        let element =
            beside.ok_or(CodegenError::Unsupported { op: "an aligned element in another lane" })?;
        let slot = self.slot(tile, element)?;
        self.load_at(dtype, &slot)
    }

    /// `target`'s elements from `source`'s tiles side by side, from
    /// `source.tile` on, each converted to `target`'s type.
    pub(super) fn pack(
        &mut self,
        source: FragmentTile,
        target: FragmentTile,
    ) -> Result<(), CodegenError> {
        let (from, to) =
            (self.fragment(source.buffer)?.layout(), self.fragment(target.buffer)?.layout());
        let buffers = self.kernel.buffers();
        let (from_dtype, to_dtype) =
            (buffers[source.buffer].dtype.get(), buffers[target.buffer].dtype.get());
        let MemScope::Fragment(shape) = buffers[source.buffer].scope else {
            return Err(CodegenError::Unsupported { op: "a pack of no fragment" });
        };
        let Expr::Const(first) = self.kernel.exprs().get(source.tile) else {
            return Err(CodegenError::Unsupported { op: "a pack from a computed tile" });
        };
        let width = shape.columns.get();
        for element in 0..to.elements() {
            let [row, column] = to.place(element);
            let tile = first
                .checked_add(
                    i64::try_from(column.offset / width).map_err(|_| CodegenError::TooLarge)?,
                )
                .ok_or(CodegenError::TooLarge)?;
            let within = super::lanes::LaneCoordinate { offset: column.offset % width, ..column };
            let matching =
                (0..from.elements()).find(|&candidate| from.place(candidate) == [row, within]);
            let candidate =
                matching.ok_or(CodegenError::Unsupported { op: "a pack across lanes" })?;
            let from_slot = self.slot_of_tile(source.buffer, tile, candidate)?;
            let value = self.load_at(from_dtype, &from_slot)?;
            let to_slot = self.slot(target, element)?;
            self.store_at(to_dtype, &to_slot, value)?;
        }
        self.known.forget_reads_of(target.buffer);
        Ok(())
    }
}
