//! Inputs whose elements share bytes, two 4-bit integers in each: a kernel's
//! buffer holds the pairs as `i8`s, and a load takes one half of its pair,
//! as MLIR's narrow-type emulation rewrites an access to a narrow memref.

use super::context::Lowerer;
use crate::compute::TensorParamId;
use crate::expr::ExprId;
use crate::stmt::{BufferId, ValueExpr};
use ptxc_core::{ByteDType, DType, ElementCount};

/// The 4-bit integers a byte holds.
const INT4S_PER_BYTE: u64 = 2;

/// The type and size of the buffer that holds `count` elements of `dtype`,
/// packed as in a kernel's input.
pub(super) const fn in_memory(dtype: DType, count: ElementCount) -> (ByteDType, ElementCount) {
    if let Some(whole) = ByteDType::new(dtype) {
        return (whole, count);
    }
    (ByteDType::holding(dtype), ElementCount::new(count.get().div_ceil(INT4S_PER_BYTE)))
}

impl Lowerer<'_, '_> {
    /// The element of `tensor` at flat `position`, in whole bytes. A region
    /// of an earlier stage's output is never packed, as no kernel writes
    /// 4-bit integers.
    pub(super) fn input_element(&mut self, tensor: TensorParamId, position: ExprId) -> ValueExpr {
        let stored = self.compute.inputs()[tensor].dtype;
        self.packed_element((self.input_buffer(tensor), stored), position)
    }

    /// The element at `position` of those of type `stored` that `buffer`,
    /// one `in_memory` describes, holds, in whole bytes.
    pub(super) fn packed_element(
        &mut self,
        (buffer, stored): (BufferId, DType),
        position: ExprId,
    ) -> ValueExpr {
        let load = ValueExpr::Load { buffer, index: self.packed_index(stored, position) };
        if ByteDType::new(stored).is_some() {
            return load;
        }
        let two = self.kernel.exprs.constant(INT4S_PER_BYTE.cast_signed());
        let half = self.kernel.exprs.floor_mod(position, two);
        ValueExpr::Int4 { pair: Box::new(load), half: self.simplify(half) }
    }

    /// The index, in a buffer `in_memory` describes, of what holds the
    /// element of type `stored` at `position`: itself, or its pair.
    pub(super) fn packed_index(&mut self, stored: DType, position: ExprId) -> ExprId {
        if ByteDType::new(stored).is_some() {
            return position;
        }
        let two = self.kernel.exprs.constant(INT4S_PER_BYTE.cast_signed());
        let pair = self.kernel.exprs.floor_div(position, two);
        self.simplify(pair)
    }
}
