//! `FragmentReduceRows`: each row of a warp's tile combined into a
//! one-column fragment, once per warp.

use super::RunError;
use super::grid::Block;
use super::ops::binary;
use super::value::{Value, round, wrap};
use crate::compute::{BinaryOp, ReduceOp};
use crate::stmt::FragmentTile;
use ptxc_core::DType;
use ptxc_core::float::Overflow;

impl Block<'_, '_> {
    /// `rows[r] = op(rows[r], op over the columns of source[r, ..])` for
    /// each warp.
    pub(super) fn reduce_rows(
        &mut self,
        op: ReduceOp,
        tiles: [FragmentTile; 2],
        active: &[usize],
    ) -> Result<(), RunError> {
        self.each_warp(active, |block, lead| block.reduce_warp_rows(op, tiles, lead))
    }

    fn reduce_warp_rows(
        &mut self,
        op: ReduceOp,
        [source, rows]: [FragmentTile; 2],
        lead: usize,
    ) -> Result<(), RunError> {
        let (source, rows) = (self.placed(source, lead)?, self.placed(rows, lead)?);
        let dtype = self.grid.kernel.buffers()[source.buffer].dtype.get();
        for row in 0..source.shape.rows.get() {
            let own = rows.position(row, 0)?;
            let mut values = vec![self.load(rows.buffer, own, lead)?];
            for column in 0..source.shape.columns.get() {
                values.push(self.load(source.buffer, source.position(row, column)?, lead)?);
            }
            self.store(rows.buffer, own, combined(op, &values, dtype)?, lead)?;
        }
        Ok(())
    }
}

/// `values` combined by `op`: a sum exactly, rounded once for a float and
/// wrapped for an integer, as `Mma` sums; the others in order.
fn combined(op: ReduceOp, values: &[Value], dtype: DType) -> Result<Value, RunError> {
    let pairwise = match op {
        ReduceOp::Sum if dtype.is_float() => {
            let sum: f64 = values.iter().map(|value| value.float()).sum();
            return Ok(round(sum, dtype, Overflow::NonFinite));
        }
        ReduceOp::Sum => {
            let sum = values.iter().fold(0_i128, |sum, value| sum + i128::from(value.int()));
            return Ok(wrap(sum, dtype));
        }
        ReduceOp::Prod => BinaryOp::Mul,
        ReduceOp::Max => BinaryOp::Max,
        ReduceOp::Min => BinaryOp::Min,
    };
    let mut rest = values.iter().copied();
    let first = rest.next().ok_or(RunError::Index)?;
    rest.try_fold(first, |combined, value| binary(pairwise, combined, value, dtype))
}

#[cfg(test)]
mod tests {
    use super::combined;
    use crate::compute::ReduceOp;
    use crate::interp::value::Value;
    use ptxc_core::DType;

    #[test]
    fn a_float_sum_is_rounded_once() {
        let tiny = Value::Float(2.0_f64.powi(-24));
        let floats = [Value::Float(1.0), tiny, tiny];

        let sum = combined(ReduceOp::Sum, &floats, DType::F32).unwrap();

        assert_eq!(sum, Value::Float(1.0 + 2.0_f64.powi(-23)));
    }

    #[test]
    fn an_integer_sum_is_exact_then_wraps_to_its_type() {
        let i32s = [Value::Int(i64::from(i32::MAX)), Value::Int(1), Value::Int(2)];
        let half = Value::Int(1 << 62);
        let i64s = [half, half, Value::Int(1)];

        let wrapped = |values: &[Value], dtype| combined(ReduceOp::Sum, values, dtype).unwrap();

        assert_eq!(wrapped(&i32s, DType::I32), Value::Int(i64::from(i32::MIN) + 2));
        assert_eq!(wrapped(&i64s, DType::I64), Value::Int(i64::MIN + 1));
        let largest = combined(ReduceOp::Max, &i32s, DType::I32).unwrap();
        assert_eq!(largest, Value::Int(i64::from(i32::MAX)));
    }
}
