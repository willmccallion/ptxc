//! Unpacks a 4-bit integer from the byte it shares.

use super::values::Held;
use super::{CodegenError, Selector};
use crate::ast::{B32, B64, BinaryOp, CvtMode, PtxType, Reg, Signedness, Value};
use ptxc_loop::{Expr, ExprId, ValueExpr};

/// The bits above a 4-bit integer in the low bits of a 32-bit register.
const BITS_ABOVE: i32 = 28;

impl Selector<'_> {
    /// The 4-bit integer in `half` of `pair`, an `i8` held sign-extended:
    /// shifted down from the high half, and sign-extended from the low.
    pub(super) fn int4(&mut self, pair: &ValueExpr, half: ExprId) -> Result<Held, CodegenError> {
        let Held::Int32(pair) = self.value(pair)? else {
            return Err(CodegenError::Unsupported { op: "a 4-bit integer outside an i8" });
        };
        Ok(Held::Int32(match self.kernel.exprs().get(half) {
            Expr::Const(0) => self.low_half(pair),
            Expr::Const(_) => self.sign_shifted_right(pair, Value::<B32>::int(4)),
            _ => {
                let distance = self.half_distance(half)?;
                let shifted = self.sign_shifted_right(pair, distance.into());
                self.low_half(shifted)
            }
        }))
    }

    /// The bits `half` starts at: four times it.
    fn half_distance(&mut self, half: ExprId) -> Result<Reg<B32>, CodegenError> {
        let half: Reg<B64> = self.index(half)?;
        let b = &mut self.builder;
        let half: Reg<B32> = b.convert(CvtMode::Plain, (PtxType::U32, PtxType::U64), half.into());
        Ok(b.int(BinaryOp::Shl, Signedness::Bits, half.into(), Value::<B32>::int(2)))
    }

    /// The low 4 bits of `bits`, sign-extended.
    fn low_half(&mut self, bits: Reg<B32>) -> Reg<B32> {
        let above = Value::<B32>::int(BITS_ABOVE);
        let high = self.builder.int(BinaryOp::Shl, Signedness::Bits, bits.into(), above);
        self.sign_shifted_right(high, above)
    }

    /// `bits` shifted right by `distance`, its sign bit filling in.
    fn sign_shifted_right(&mut self, bits: Reg<B32>, distance: Value<B32>) -> Reg<B32> {
        self.builder.int(BinaryOp::Shr, Signedness::Signed, bits.into(), distance)
    }
}
