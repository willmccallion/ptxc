//! Inputs whose elements share bytes, two 4-bit integers in each: a kernel's
//! buffer holds the pairs as `i8`s, and a load takes one half of its pair,
//! as MLIR's narrow-type emulation rewrites an access to a narrow memref.

use super::context::Lowerer;
use crate::compute::TensorParamId;
use crate::expr::ExprId;
use crate::stmt::ValueExpr;
use ptxc_core::{ByteDType, DType, ElementCount};

/// The 4-bit integers a byte holds.
const INT4S_PER_BYTE: u64 = 2;

/// The type and size of the buffer that holds `count` elements of `dtype`.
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
        let buffer = self.input_buffer(tensor);
        if ByteDType::new(self.compute.inputs()[tensor].dtype).is_some() {
            return ValueExpr::Load { buffer, index: position };
        }
        let two = self.kernel.exprs.constant(INT4S_PER_BYTE.cast_signed());
        let byte = self.kernel.exprs.floor_div(position, two);
        let half = self.kernel.exprs.floor_mod(position, two);
        let [index, half] = [byte, half].map(|id| self.simplify(id));
        ValueExpr::Int4 { pair: Box::new(ValueExpr::Load { buffer, index }), half }
    }
}
