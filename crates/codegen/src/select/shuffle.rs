//! Values moved between a warp's lanes by `shfl.sync`, as `Shuffle`
//! and row reductions move them: a 32-bit value as it is, an f32 as its
//! bits, a 64-bit integer as two halves, and a predicate as 0 or 1.

use super::values::Held;
use super::{CodegenError, Selector};
use crate::ast::{
    B32, B64, BinaryOp, Compare, CvtMode, PtxType, Reg, ShuffleMode, Signedness, Value,
};
use ptxc_loop::{BufferId, ExprId, LanePartner};

impl Selector<'_> {
    /// `target[target_index]` set to the `source[source_index]` of the
    /// lane's `partner`.
    pub(super) fn shuffle(
        &mut self,
        (target, source): ((BufferId, ExprId), (BufferId, ExprId)),
        partner: LanePartner,
    ) -> Result<(), CodegenError> {
        let value = self.load(source.0, source.1)?;
        let (mode, offset) = match partner {
            LanePartner::Above(offset) => (ShuffleMode::Down, offset),
            LanePartner::Across(offset) => (ShuffleMode::Butterfly, offset),
        };
        let shuffled = self.shuffled(value, mode, offset.get());
        self.store(target.0, target.1, shuffled)?;
        self.known.forget_reads_of(target.0);
        Ok(())
    }

    /// `value` from the lane `mode` and `offset` pick.
    pub(super) fn shuffled(&mut self, value: Held, mode: ShuffleMode, offset: u32) -> Held {
        let b = &mut self.builder;
        match value {
            Held::Int32(bits) => Held::Int32(b.shuffle(bits, mode, offset)),
            Held::Float(float) => {
                let bits: Reg<B32> = b.reinterpret(PtxType::B32, float);
                let moved = b.shuffle(bits, mode, offset);
                Held::Float(b.reinterpret(PtxType::B32, moved))
            }
            Held::Int64(wide) => Held::Int64(self.shuffled_wide(wide, mode, offset)),
            Held::Bool(flag) => {
                let (one, zero) = (Value::<B32>::int(1), Value::<B32>::int(0));
                let bits = b.select(PtxType::B32, one, zero, flag);
                let moved = b.shuffle(bits, mode, offset);
                Held::Bool(b.compare_int(Compare::Ne, Signedness::Bits, moved.into(), zero))
            }
        }
    }

    /// The 64 bits of `wide` from the lane `mode` and `offset` pick, as two
    /// halves.
    fn shuffled_wide(&mut self, wide: Reg<B64>, mode: ShuffleMode, offset: u32) -> Reg<B64> {
        let b = &mut self.builder;
        let shift = Value::<B64>::int(32);
        let high = b.int(BinaryOp::Shr, Signedness::Unsigned, wide.into(), shift);
        let halves = [wide, high].map(|half| {
            let narrow: Reg<B32> =
                b.convert(CvtMode::Plain, (PtxType::U32, PtxType::U64), half.into());
            let moved = b.shuffle(narrow, mode, offset);
            b.convert::<B32, B64>(CvtMode::Plain, (PtxType::U64, PtxType::U32), moved.into())
        });
        let [low, high] = halves;
        let high = b.int(BinaryOp::Shl, Signedness::Bits, high.into(), shift);
        b.int(BinaryOp::Or, Signedness::Bits, high.into(), low.into())
    }
}
