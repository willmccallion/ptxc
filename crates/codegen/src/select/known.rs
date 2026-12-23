//! Block-local value numbering: registers that already hold an index, an
//! element's address or a value, reused rather than computed again.
//!
//! Index expressions read only variables, so what they hold stays valid
//! for the rest of the block. A value may load from memory, so a store
//! forgets the values that load the buffer stored to, and a barrier or a
//! wait for asynchronous copies, after which other threads' stores or the
//! copies are visible, forgets every value. Entries made inside a loop or
//! branch body do not dominate the code after it, and a loop's later
//! iterations may see memory its body stored, so bodies are scoped. The
//! bodies of a fragment's elements always run, one after another, so only
//! what they know by expression is scoped: the operations they number stay.

use super::memory::Place;
use super::values::Held;
use crate::ast::{B64, BinaryOp, Operand, Reg, Signedness};
use ptxc_loop::{BufferId, ExprId, ValueExpr};
use std::collections::HashMap;

/// An index computation, by what it computes from its operands.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub(super) enum IndexOp {
    /// `a op b` on 64-bit values, as `signedness` reads them.
    Binary { op: BinaryOp, signedness: Signedness, operands: [Operand; 2] },
    /// `op`, `Div` or `Rem`, of a value known to fit in 32 bits by a
    /// positive constant, unsigned.
    Narrow { op: BinaryOp, dividend: Operand, divisor: i32 },
    /// The `part` of `operands[0]` divided by `operands[1]`, floored.
    Floored { part: FlooredPart, operands: [Operand; 2] },
}

/// The quotient or the remainder of a floored division.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub(super) enum FlooredPart {
    Quotient,
    Remainder,
}

impl IndexOp {
    /// The operands it reads.
    pub(super) const fn operands(&self) -> &[Operand] {
        match self {
            Self::Binary { operands, .. } | Self::Floored { operands, .. } => operands,
            Self::Narrow { dividend, .. } => std::slice::from_ref(dividend),
        }
    }
}

/// What earlier instructions of the current block left in registers.
#[derive(Clone, Default)]
pub(super) struct Known {
    indices: HashMap<ExprId, Reg<B64>>,
    ops: HashMap<IndexOp, Reg<B64>>,
    arrays: HashMap<String, Reg<B64>>,
    addresses: HashMap<(BufferId, ExprId), Place>,
    values: HashMap<ValueExpr, Held>,
}

impl Known {
    pub(super) fn index(&self, id: ExprId) -> Option<Reg<B64>> {
        self.indices.get(&id).copied()
    }

    pub(super) fn remember_index(&mut self, id: ExprId, held: Reg<B64>) {
        let _previous = self.indices.insert(id, held);
    }

    pub(super) fn op(&self, op: &IndexOp) -> Option<Reg<B64>> {
        self.ops.get(op).copied()
    }

    pub(super) fn remember_op(&mut self, op: IndexOp, held: Reg<B64>) {
        let _previous = self.ops.insert(op, held);
    }

    pub(super) fn array(&self, name: &str) -> Option<Reg<B64>> {
        self.arrays.get(name).copied()
    }

    pub(super) fn remember_array(&mut self, name: &str, held: Reg<B64>) {
        let _previous = self.arrays.insert(name.to_owned(), held);
    }

    pub(super) fn address(&self, buffer: BufferId, index: ExprId) -> Option<Place> {
        self.addresses.get(&(buffer, index)).cloned()
    }

    pub(super) fn remember_address(&mut self, buffer: BufferId, index: ExprId, at: Place) {
        let _previous = self.addresses.insert((buffer, index), at);
    }

    pub(super) fn value(&self, expr: &ValueExpr) -> Option<Held> {
        self.values.get(expr).copied()
    }

    pub(super) fn remember_value(&mut self, expr: &ValueExpr, held: Held) {
        let _previous = self.values.insert(expr.clone(), held);
    }

    /// Forgets the values that load from `buffer`, after a store to it.
    pub(super) fn forget_reads_of(&mut self, buffer: BufferId) {
        self.values.retain(|expr, _| !expr.reads(buffer));
    }

    /// Forgets where `buffer`'s elements are and every value that loads
    /// from it, as an `Alloc` gives it new storage.
    pub(super) fn forget_buffer(&mut self, buffer: BufferId) {
        self.addresses.retain(|&(held, _), _| held != buffer);
        self.forget_reads_of(buffer);
    }

    /// Forgets every value, after any memory may have changed.
    pub(super) fn forget_values(&mut self) {
        self.values.clear();
    }

    /// Returns to `outer`, what was known before a loop or branch body,
    /// less any value the body may have stored over.
    pub(super) fn leave(&mut self, outer: Self) {
        *self = outer;
        self.forget_values();
    }

    /// Returns to `outer` after the body of one of a fragment's elements,
    /// keeping the operations it numbered and the arrays it addressed:
    /// those registers hold the same values for the rest of the block. What
    /// it knew by expression goes, as the next element binds the fragment's
    /// row and column afresh, and so does every value.
    pub(super) fn leave_element(&mut self, outer: Self) {
        let (ops, arrays) = (std::mem::take(&mut self.ops), std::mem::take(&mut self.arrays));
        *self = outer;
        self.ops = ops;
        self.arrays = arrays;
        self.forget_values();
    }
}

#[cfg(test)]
mod tests {
    use super::{FlooredPart, IndexOp, Known};
    use crate::ast::{Address, B64, BinaryOp, F32, Operand, Reg, Signedness, Space};
    use crate::select::memory::Place;
    use crate::select::values::Held;
    use ptxc_core::Idx;
    use ptxc_loop::{BufferId, ExprArena, ExprId, ValueExpr};

    fn load(buffer: usize) -> ValueExpr {
        ValueExpr::Load { buffer: BufferId::new(buffer), index: ExprArena::new().constant(0) }
    }

    fn holds(known: &Known, expr: &ValueExpr, index: u32) -> bool {
        matches!(known.value(expr), Some(Held::Float(reg)) if reg == Reg::<F32>::new(index))
    }

    fn knowing(indices: &[ExprId], values: &[(ValueExpr, u32)]) -> Known {
        let mut known = Known::default();
        for (n, &id) in (0..).zip(indices) {
            known.remember_index(id, Reg::new(n));
        }
        for (expr, index) in values {
            known.remember_value(expr, Held::Float(Reg::new(*index)));
        }
        known
    }

    #[test]
    fn what_is_remembered_is_found_and_nothing_else() {
        let (first, second) = (ExprId::new(0), ExprId::new(1));
        let at =
            Place::Memory(Space::Global, Address::Reg { base: Reg::<B64>::new(5).id(), offset: 0 });
        let mut known = knowing(&[first], &[(load(0), 7)]);

        known.remember_address(BufferId::new(2), first, at.clone());

        assert_eq!(known.index(first), Some(Reg::new(0)));
        assert_eq!(known.index(second), None);
        assert_eq!(known.address(BufferId::new(2), first), Some(at));
        assert_eq!(known.address(BufferId::new(3), first), None);
        assert!(holds(&known, &load(0), 7));
        assert!(known.value(&load(1)).is_none());
    }

    #[test]
    fn a_store_forgets_only_the_values_that_read_its_buffer() {
        let index = ExprId::new(0);
        let mut known = knowing(&[index], &[(load(0), 1), (load(1), 2)]);

        known.forget_reads_of(BufferId::new(0));

        assert!(known.value(&load(0)).is_none());
        assert!(holds(&known, &load(1), 2));
        assert_eq!(known.index(index), Some(Reg::new(0)));
    }

    #[test]
    fn a_buffer_allocated_anew_forgets_its_places_and_values_and_no_other_s() {
        let index = ExprId::new(0);
        let mut known = knowing(&[index], &[(load(0), 1), (load(1), 2)]);
        let at =
            Place::Memory(Space::Shared, Address::Reg { base: Reg::<B64>::new(9).id(), offset: 0 });
        known.remember_address(BufferId::new(0), index, at.clone());
        known.remember_address(BufferId::new(1), index, at.clone());

        known.forget_buffer(BufferId::new(0));

        assert_eq!(known.address(BufferId::new(0), index), None);
        assert_eq!(known.address(BufferId::new(1), index), Some(at));
        assert!(known.value(&load(0)).is_none());
        assert!(holds(&known, &load(1), 2));
    }

    #[test]
    fn forgetting_values_keeps_indices() {
        let index = ExprId::new(0);
        let mut known = knowing(&[index], &[(load(0), 1), (load(1), 2)]);

        known.forget_values();

        assert!(known.value(&load(0)).is_none() && known.value(&load(1)).is_none());
        assert_eq!(known.index(index), Some(Reg::new(0)));
    }

    #[test]
    fn leaving_a_body_drops_what_it_learned_and_every_value() {
        let (before, inside) = (ExprId::new(0), ExprId::new(1));
        let mut known = knowing(&[before], &[(load(0), 1)]);
        let outer = known.clone();
        known.remember_index(inside, Reg::new(9));
        known.remember_op(scaled(2), Reg::new(10));

        known.leave(outer);

        assert_eq!(known.index(before), Some(Reg::new(0)));
        assert_eq!(known.index(inside), None);
        assert_eq!(known.op(&scaled(2)), None);
        assert!(known.value(&load(0)).is_none());
    }

    #[test]
    fn leaving_an_element_keeps_its_operations_but_not_its_indices_or_values() {
        let (before, inside) = (ExprId::new(0), ExprId::new(1));
        let mut known = knowing(&[before], &[(load(0), 1)]);
        let outer = known.clone();
        known.remember_index(inside, Reg::new(9));
        known.remember_op(scaled(2), Reg::new(10));
        known.remember_array("tile", Reg::new(11));

        known.leave_element(outer);

        assert_eq!([known.index(before), known.index(inside)], [Some(Reg::new(0)), None]);
        assert_eq!(known.op(&scaled(2)), Some(Reg::new(10)));
        assert_eq!(known.array("tile"), Some(Reg::new(11)));
        assert!(known.value(&load(0)).is_none());
    }

    /// Register 0 as an operand.
    fn register() -> Operand {
        Operand::Reg(Reg::<B64>::new(0).id())
    }

    /// Register 0 times `factor`.
    fn scaled(factor: i64) -> IndexOp {
        let operands = [register(), Operand::Int(factor)];
        IndexOp::Binary { op: BinaryOp::Mul, signedness: Signedness::Signed, operands }
    }

    #[test]
    fn an_operation_is_found_by_its_operator_signedness_and_operands() {
        let mut known = Known::default();
        let unsigned = IndexOp::Binary {
            op: BinaryOp::Mul,
            signedness: Signedness::Unsigned,
            operands: [register(), Operand::Int(4)],
        };

        known.remember_op(scaled(4), Reg::new(3));

        assert_eq!(known.op(&scaled(4)), Some(Reg::new(3)));
        assert_eq!([known.op(&scaled(8)), known.op(&unsigned)], [None, None]);
    }

    #[test]
    fn divisions_of_one_register_are_told_apart_by_kind_part_and_divisor() {
        let mut known = Known::default();
        let narrow = |op, divisor| IndexOp::Narrow { op, dividend: register(), divisor };
        let floored = |part| IndexOp::Floored { part, operands: [register(), Operand::Int(7)] };

        known.remember_op(narrow(BinaryOp::Div, 7), Reg::new(1));
        known.remember_op(floored(FlooredPart::Quotient), Reg::new(2));

        assert_eq!(known.op(&narrow(BinaryOp::Div, 7)), Some(Reg::new(1)));
        assert_eq!(known.op(&floored(FlooredPart::Quotient)), Some(Reg::new(2)));
        let others =
            [narrow(BinaryOp::Rem, 7), narrow(BinaryOp::Div, 9), floored(FlooredPart::Remainder)];
        assert_eq!(others.map(|op| known.op(&op)), [None; 3]);
    }

    #[test]
    fn an_operation_reads_its_operands() {
        let narrow = IndexOp::Narrow { op: BinaryOp::Div, dividend: register(), divisor: 7 };

        assert_eq!(scaled(2).operands(), [register(), Operand::Int(2)]);
        assert_eq!(narrow.operands(), [register()]);
    }
}
