//! Requantizing a quantized product's exact sum onto its output grid.

use super::quant::{Map, on_grid, round};
use crate::builder::{GroupBuilder, StageBuilder};
use crate::compose::{div, f32, mul};
use crate::precision::convert;
use crate::stage::{Binding, TableId};
use ptxc_core::{Affine, DType, Granularity, HostTensor, QuantParams};
use ptxc_loop::{ExprId, TensorExpr};

/// Which operand's scale varies along an axis.
#[derive(Clone, Copy)]
pub(super) enum Varying {
    A,
    B,
}

/// Where the multiplier `a_scale * b_scale / y_scale` comes from. When at
/// most one scale varies, the host computes it in the epilogue's f32 order,
/// so it is bit-identical and each element reads a constant or one table
/// entry instead of dividing (D140).
pub(super) enum Multipliers {
    Single(f32),
    /// One multiplier per index along the varying operand's axis.
    Table {
        table: TableId,
        varying: Varying,
    },
    /// Both operands' scales vary, so their table would be a whole matrix:
    /// the epilogue computes each multiplier.
    Device,
}

impl Multipliers {
    /// The multipliers of operands quantized by `a` and `b` and a result by
    /// `y`, as a table in `group` if one operand's scale varies.
    pub(super) fn of(group: &mut GroupBuilder<'_>, [a, b, y]: [&QuantParams; 3]) -> Self {
        let Granularity::PerTensor(y) = y.granularity() else { return Self::Device };
        match (a.granularity(), b.granularity()) {
            (Granularity::PerTensor(a), Granularity::PerTensor(b)) => {
                Self::Single(multiplier(*a, *b, *y))
            }
            (Granularity::PerAxis { maps, .. }, Granularity::PerTensor(b)) => {
                let multipliers = maps.iter().map(|a| multiplier(*a, *b, *y)).collect();
                Self::table(group, multipliers, Varying::A)
            }
            (Granularity::PerTensor(a), Granularity::PerAxis { maps, .. }) => {
                let multipliers = maps.iter().map(|b| multiplier(*a, *b, *y)).collect();
                Self::table(group, multipliers, Varying::B)
            }
            (Granularity::PerAxis { .. }, Granularity::PerAxis { .. }) => Self::Device,
        }
    }

    fn table(group: &mut GroupBuilder<'_>, multipliers: Vec<f32>, varying: Varying) -> Self {
        Self::Table { table: group.table(HostTensor::vector(multipliers.into())), varying }
    }

    /// The multiplier of the element whose varying indices along `a`'s and
    /// `b`'s axes are `indices`, from the maps there when the device
    /// computes it.
    pub(super) fn at(
        &self,
        stage: &mut StageBuilder<'_>,
        [a_index, b_index]: [Option<ExprId>; 2],
        [a, b, y]: [&Map; 3],
    ) -> Option<TensorExpr> {
        Some(match *self {
            Self::Single(multiplier) => f32(multiplier),
            Self::Table { table, varying } => {
                let index = match varying {
                    Varying::A => a_index,
                    Varying::B => b_index,
                }?;
                stage.load(Binding::Table(table), vec![index]).expr
            }
            Self::Device => div(mul(a.scale.clone(), b.scale.clone()), y.scale.clone()),
        })
    }
}

/// `a_scale * b_scale / y_scale` in f32, as the epilogue would compute it.
fn multiplier(a: Affine, b: Affine, y: Affine) -> f32 {
    a.scale.get() * b.scale.get() / y.scale.get()
}

/// An exact integer sum, of `sum_dtype`, rescaled onto the output grid of
/// `dtype` by an f32 `multiplier`, then rounded and shifted by
/// `zero_point`.
pub(super) fn requantized(
    (sum, sum_dtype): (TensorExpr, DType),
    multiplier: TensorExpr,
    zero_point: TensorExpr,
    dtype: DType,
) -> Option<TensorExpr> {
    // NOTE: the reference multiplies the sum by the multiplier in f64; ptxc
    // uses f32, as GPU epilogues do, so a rounding tie can land one step
    // apart once the sum passes 2^24.
    let scaled = mul(convert(sum, sum_dtype, DType::F32), multiplier);
    on_grid(round(scaled), zero_point, dtype)
}
