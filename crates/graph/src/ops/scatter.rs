//! Writing into a tensor at positions known only at run time, and its type
//! rule.

use super::{TypeError, check_axis, exact_operands, require_dtype, require_rank};
use crate::tensor_type::{Layout, TensorType};
use ptxc_core::{Axis, DType, Rank};

/// What an update that reaches the end of the cache does.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum ScatterMode {
    /// It must not pass the end.
    Linear,
    /// It goes on from the start.
    Circular,
}

/// ONNX `TensorScatter(cache, update, write_indices)`: the cache with the
/// update written along `axis`, each sample's from its own index. The
/// importer gives omitted indices as zeros.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct TensorScatterAttrs {
    /// The sequence axis.
    pub axis: Axis,
    /// What passing the end of the cache does.
    pub mode: ScatterMode,
}

impl TensorScatterAttrs {
    pub(super) fn infer(self, operands: &[&TensorType]) -> Result<Vec<TensorType>, TypeError> {
        let [cache, update, starts] = exact_operands(operands)?;
        require_dtype(cache.dtype(), update)?;
        check_axis(cache.shape(), self.axis)?;
        if self.axis.index() == 0 {
            return Err(TypeError::ScatteredBatch);
        }
        require_rank(update.shape(), cache.shape().rank())?;
        let pairs = cache.shape().dims().iter().zip(update.shape().dims());
        for (axis, (&expected, &actual)) in cache.shape().rank().axes().zip(pairs) {
            let fits = if axis == self.axis { actual <= expected } else { actual == expected };
            if !fits {
                return Err(TypeError::DimMismatch { axis, expected, actual });
            }
        }
        require_dtype(DType::I64, starts)?;
        require_rank(starts.shape(), Rank::new(1))?;
        let (expected, actual) = (cache.shape().dims()[0], starts.shape().dims()[0]);
        if actual != expected {
            return Err(TypeError::DimMismatch { axis: Axis::new(0), expected, actual });
        }
        Ok(vec![TensorType::new(cache.dtype(), cache.shape().clone(), Layout::RowMajor)])
    }
}
