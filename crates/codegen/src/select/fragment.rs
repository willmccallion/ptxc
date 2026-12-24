//! Selects fragment statements element by element. Each lane keeps its
//! elements of a fragment's tiles in a local array, a tile's elements
//! together in the lane layout's order, which ptxas keeps in registers
//! where every tile index is a constant.

use super::lanes::{GROUP_LANES, LaneCoordinate, LaneLayout, Role, Spread};
use super::memory::{Place, Storage, place_in};
use super::position::Ranked;
use super::{CodegenError, Selector};
use crate::ast::{
    Address, B64, BinaryOp, Compare, CvtMode, PtxType, Reg, Signedness, Space, Special, Value,
};
use ptxc_loop::{
    BufferId, Expr, FragmentTile, Scalar, Stmt, TileAccess, TileOrder, ValueExpr, VarId,
};
use ptxc_target::MmaInstruction;

/// A fragment as the kernel's `mma`s use it.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) struct Fragment {
    pub(super) role: Role,
    pub(super) instruction: MmaInstruction,
}

impl Fragment {
    pub(super) const fn layout(self) -> LaneLayout {
        LaneLayout::of(self.role, self.instruction)
    }
}

/// The lane's index within its warp, its group (`laneid / 4`) and its
/// position in the group, as `s64`.
#[derive(Clone, Copy, Debug)]
pub(super) struct Lane {
    pub(super) index: Reg<B64>,
    group: Reg<B64>,
    thread: Reg<B64>,
}

pub(super) fn signed(value: u64) -> Result<i64, CodegenError> {
    i64::try_from(value).map_err(|_| CodegenError::TooLarge)
}

impl Selector<'_> {
    /// Reads the lane's index, group and position, once at the start.
    pub(super) fn lane_indices(&mut self) -> Result<(), CodegenError> {
        let index = self.builder.special(Special::LaneId);
        let index: Reg<B64> =
            self.builder.convert(CvtMode::Plain, (PtxType::S64, PtxType::U32), index.into());
        let bits = Signedness::Bits;
        let shift = Value::<B64>::int(i64::from(GROUP_LANES.trailing_zeros()));
        let group = self.index_op(BinaryOp::Shr, bits, index.into(), shift);
        let mask = Value::<B64>::int(signed(GROUP_LANES - 1)?);
        let thread = self.index_op(BinaryOp::And, bits, index.into(), mask);
        self.lane = Some(Lane { index, group, thread });
        Ok(())
    }

    pub(super) fn lane(&self) -> Result<Lane, CodegenError> {
        self.lane.ok_or(CodegenError::Unbound)
    }

    pub(super) fn fragment(&self, buffer: BufferId) -> Result<Fragment, CodegenError> {
        let found = self.fragments.get(&buffer).copied();
        found.ok_or(CodegenError::Unsupported { op: "a fragment no mma uses" })
    }

    /// Where the lane's `element` of `fragment`'s tile is.
    pub(super) fn slot(
        &mut self,
        fragment: FragmentTile,
        element: u64,
    ) -> Result<Place, CodegenError> {
        if let Expr::Const(tile) = self.kernel.exprs().get(fragment.tile) {
            return self.slot_of_tile(fragment.buffer, tile, element);
        }
        let size = self.kernel.buffers()[fragment.buffer].dtype.element_size().get();
        let tile_bytes = signed(self.fragment(fragment.buffer)?.layout().elements() * size)?;
        let element_offset = signed(element * size)?;
        let storage = self.storage.get(&fragment.buffer).ok_or(CodegenError::Unbound)?;
        let Storage::Array { name, .. } = storage.clone() else {
            return Err(CodegenError::Unsupported { op: "a computed index into registers" });
        };
        let tile = self.index(fragment.tile)?;
        let signedness = Signedness::Signed;
        let scaled =
            self.index_op(BinaryOp::Mul, signedness, tile.into(), Value::<B64>::int(tile_bytes));
        let base = self.builder.address_of(&name);
        let at = self.index_op(BinaryOp::Add, signedness, base.into(), scaled.into());
        Ok(Place::Memory(Space::Local, Address::Reg { base: at.id(), offset: element_offset }))
    }

    /// Where the lane's `element` of tile `tile` of `buffer` is.
    pub(super) fn slot_of_tile(
        &self,
        buffer: BufferId,
        tile: i64,
        element: u64,
    ) -> Result<Place, CodegenError> {
        let size = self.kernel.buffers()[buffer].dtype.element_size().get();
        let tile_bytes = signed(self.fragment(buffer)?.layout().elements() * size)?;
        let storage = self.storage.get(&buffer).ok_or(CodegenError::Unbound)?;
        let tile_offset = tile.checked_mul(tile_bytes).ok_or(CodegenError::TooLarge)?;
        let offset =
            tile_offset.checked_add(signed(element * size)?).ok_or(CodegenError::TooLarge)?;
        place_in(storage, offset)
    }

    /// `coordinate` for this lane, from numbered operations, so the elements
    /// at one coordinate share its register and what is computed from it.
    fn lane_coordinate(&mut self, coordinate: LaneCoordinate) -> Result<Reg<B64>, CodegenError> {
        let lane = self.lane()?;
        let offset = Value::<B64>::int(signed(coordinate.offset)?);
        let signedness = Signedness::Signed;
        let mut terms = Vec::new();
        for (part, coefficient) in
            [(lane.group, coordinate.group), (lane.thread, coordinate.thread)]
        {
            if coefficient == 0 {
                continue;
            }
            let factor = Value::<B64>::int(signed(coefficient)?);
            terms.push(self.index_op(BinaryOp::Mul, signedness, part.into(), factor));
        }
        let sum = terms
            .into_iter()
            .reduce(|sum, term| self.index_op(BinaryOp::Add, signedness, sum.into(), term.into()));
        Ok(match sum {
            Some(sum) if coordinate.offset == 0 => sum,
            Some(sum) => self.index_op(BinaryOp::Add, signedness, sum.into(), offset),
            None => self.builder.mov(PtxType::S64, offset),
        })
    }

    /// The row and column of this lane's `element` under `layout`.
    pub(super) fn lane_place(
        &mut self,
        layout: LaneLayout,
        element: u64,
    ) -> Result<[Reg<B64>; 2], CodegenError> {
        let [row, column] = layout.place(element);
        Ok([self.lane_coordinate(row)?, self.lane_coordinate(column)?])
    }

    /// The address in `source` of the tile's element at `row` and
    /// `column`, where `at` places the tile.
    pub(super) fn tile_address(
        &mut self,
        source: BufferId,
        at: TileAccess,
        place: [Reg<B64>; 2],
    ) -> Result<(Space, Address), CodegenError> {
        let within = self.within_tile(at, place)?;
        let within = Ranked { rank: 0, value: within };
        let position = self.position_with(source, at.origin, Some(within), |_| true)?;
        self.address_at(source, position)
    }

    /// How far the tile's element at `row` and `column` is from its origin
    /// in the buffer `at` places the tile in.
    pub(super) fn within_tile(
        &mut self,
        at: TileAccess,
        [row, column]: [Reg<B64>; 2],
    ) -> Result<Reg<B64>, CodegenError> {
        let (outer, inner) = match at.order {
            TileOrder::RowMajor => (row, column),
            TileOrder::Transposed => (column, row),
        };
        let stride = Value::<B64>::int(signed(at.stride.get())?);
        let signedness = Signedness::Signed;
        let scaled = self.index_op(BinaryOp::Mul, signedness, outer.into(), stride);
        Ok(self.index_op(BinaryOp::Add, signedness, scaled.into(), inner.into()))
    }

    /// Sets each of the lane's elements of `fragment`'s tile to `value`.
    pub(super) fn fill_fragment(
        &mut self,
        fragment: FragmentTile,
        value: Scalar,
    ) -> Result<(), CodegenError> {
        let held = self.value(&ValueExpr::Const(value))?;
        let dtype = self.kernel.buffers()[fragment.buffer].dtype.get();
        for element in 0..self.fragment(fragment.buffer)?.layout().elements() {
            let slot = self.slot(fragment, element)?;
            self.store_at(dtype, &slot, held)?;
        }
        Ok(())
    }

    /// Loads the lane's elements of `fragment`'s tile one by one from
    /// `source`, where `at` places the tile.
    pub(super) fn load_elements(
        &mut self,
        fragment: FragmentTile,
        (source, at): (BufferId, TileAccess),
    ) -> Result<(), CodegenError> {
        let layout = self.fragment(fragment.buffer)?.layout();
        let dtype = self.kernel.buffers()[fragment.buffer].dtype.get();
        for element in 0..layout.elements() {
            let place = self.lane_place(layout, element)?;
            let (space, addr) = self.tile_address(source, at, place)?;
            let value = self
                .load_at(self.kernel.buffers()[source].dtype.get(), &Place::Memory(space, addr))?;
            let slot = self.slot(fragment, element)?;
            self.store_at(dtype, &slot, value)?;
        }
        Ok(())
    }

    /// Runs `body` for each of the lane's elements of `fragment`'s tile,
    /// `row` and `column` bound to its place and `Element` to its value;
    /// of an element every lane of a group holds, in the group's first
    /// lane alone, as each element's body runs once.
    pub(super) fn each_element(
        &mut self,
        fragment: FragmentTile,
        [row, column]: [VarId; 2],
        body: &Stmt,
    ) -> Result<(), CodegenError> {
        let layout = self.fragment(fragment.buffer)?.layout();
        self.bound_within(fragment, [row, column]);
        let skip = (layout.spread == Spread::Copied).then(|| self.builder.label());
        if let Some(skip) = skip {
            let thread = self.lane()?.thread;
            let zero = Value::<B64>::int(0);
            let other =
                self.builder.compare_int(Compare::Ne, Signedness::Signed, thread.into(), zero);
            self.builder.branch(skip, Some((other, true)));
        }
        let outside = self.known.clone();
        for element in 0..layout.elements() {
            let _slot = self.enter_element(fragment, [row, column], (layout, element))?;
            let outer = self.known.clone();
            self.statement(body)?;
            self.known.leave_element(outer);
            self.leave_element(fragment);
        }
        if let Some(skip) = skip {
            self.builder.place(skip);
            self.known.leave(outside);
        }
        Ok(())
    }
}
