//! The integer sum a quantized product of 8-bit operands accumulates:
//! zero-centered products summed exactly in `i64`, or, where every zero
//! point is 0, the operands' products summed in `i32`, the plain product of
//! two loads that the tensor-core rules recognise, as `MatMulInteger`'s
//! product is (D61, D127).

use crate::builder::Operand;
use crate::compose::{mul, sub};
use crate::precision::convert;
use ptxc_core::{DType, Granularity, QuantParams};
use ptxc_loop::{Scalar, TensorExpr};

/// The longest sum `i32` holds exactly: 2^31 over the largest product of
/// two 8-bit values, 128 by 128.
const I32_EXACT_DEPTH: u64 = (1 << 31) / (128 * 128);

/// How a quantized product's terms are formed and summed.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) enum IntegerSum {
    /// Every zero point is 0 and the sum is short enough: the operands
    /// widened to `i32` and multiplied, summed in `i32`.
    Plain,
    /// Each operand centered on its zero points in `i64`, summed in `i64`.
    Centered,
}

impl IntegerSum {
    /// The sum for operands on grids `a` and `b`, summed over `depth`
    /// terms.
    pub(super) fn of(a: &QuantParams, b: &QuantParams, depth: u64) -> Self {
        if is_symmetric(a) && is_symmetric(b) && depth <= I32_EXACT_DEPTH {
            Self::Plain
        } else {
            Self::Centered
        }
    }

    /// The type the terms are summed in.
    pub(super) const fn dtype(self) -> DType {
        match self {
            Self::Plain => DType::I32,
            Self::Centered => DType::I64,
        }
    }

    /// One term: `lhs` times `rhs`, each centered on its zero point if the
    /// sum centres them.
    pub(super) fn term(
        self,
        (lhs, lhs_zero): (&Operand, TensorExpr),
        (rhs, rhs_zero): (&Operand, TensorExpr),
    ) -> TensorExpr {
        match self {
            Self::Plain => mul(widened(lhs), widened(rhs)),
            Self::Centered => mul(centered(lhs, lhs_zero), centered(rhs, rhs_zero)),
        }
    }

    /// The sum of no terms, as an empty convolution window gives.
    pub(super) fn zero(self) -> TensorExpr {
        match self {
            Self::Plain => convert(TensorExpr::Const(Scalar::i64(0)), DType::I64, DType::I32),
            Self::Centered => TensorExpr::Const(Scalar::i64(0)),
        }
    }
}

/// Whether every zero point of `params` is 0.
fn is_symmetric(params: &QuantParams) -> bool {
    match params.granularity() {
        Granularity::PerTensor(map) => map.zero_point.get() == 0,
        Granularity::PerAxis { maps, .. } => maps.iter().all(|map| map.zero_point.get() == 0),
    }
}

/// `x` widened to `i32`.
fn widened(x: &Operand) -> TensorExpr {
    convert(x.expr.clone(), x.dtype, DType::I32)
}

/// `x - zero_point`, the zero point `i32`, exactly, in `i64`.
pub(super) fn centered(x: &Operand, zero_point: TensorExpr) -> TensorExpr {
    sub(convert(x.expr.clone(), x.dtype, DType::I64), convert(zero_point, DType::I32, DType::I64))
}

#[cfg(test)]
#[allow(clippy::unwrap_used, reason = "test code: a panic is a test failure")]
mod tests {
    use super::{I32_EXACT_DEPTH, IntegerSum};
    use ptxc_core::{Affine, Axis, Granularity, QuantDType, QuantParams, Scale, ZeroPoint};

    fn map(zero_point: i32) -> Affine {
        Affine { scale: Scale::new(0.1), zero_point: ZeroPoint::new(zero_point) }
    }

    fn per_tensor(zero_point: i32) -> QuantParams {
        QuantParams::new(QuantDType::I8, Granularity::PerTensor(map(zero_point))).unwrap()
    }

    fn per_channel(zero_points: &[i32]) -> QuantParams {
        let maps = zero_points.iter().copied().map(map).collect();
        QuantParams::new(QuantDType::I8, Granularity::PerAxis { axis: Axis::new(0), maps }).unwrap()
    }

    #[test]
    fn symmetric_operands_sum_plain_products_in_i32() {
        let sum = IntegerSum::of(&per_tensor(0), &per_channel(&[0, 0, 0]), 3072);

        assert_eq!(sum, IntegerSum::Plain);
    }

    #[test]
    fn any_nonzero_zero_point_centers_the_operands() {
        assert_eq!(IntegerSum::of(&per_tensor(3), &per_tensor(0), 64), IntegerSum::Centered);
        assert_eq!(
            IntegerSum::of(&per_tensor(0), &per_channel(&[0, -1, 0]), 64),
            IntegerSum::Centered
        );
    }

    #[test]
    fn a_sum_longer_than_i32_holds_exactly_is_centered_in_i64() {
        let (a, b) = (per_tensor(0), per_tensor(0));

        // 2^31 over the largest product, 128 by 128.
        assert_eq!(I32_EXACT_DEPTH, 131_072);
        assert_eq!(IntegerSum::of(&a, &b, I32_EXACT_DEPTH), IntegerSum::Plain);
        assert_eq!(IntegerSum::of(&a, &b, I32_EXACT_DEPTH + 1), IntegerSum::Centered);
    }
}
