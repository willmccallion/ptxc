//! The wider type a tensor's elements are read in.

use super::{ComputeDef, TensorExpr, TensorParamId};
use ptxc_core::DType;

impl ComputeDef {
    /// The float type every load of `tensor`, of 4- or 8-bit integers, is cast to
    /// as it is read, which holds each of them exactly; `None` if `tensor`
    /// is of another type, is not read, or is read otherwise.
    pub fn widened_dtype(&self, tensor: TensorParamId) -> Option<DType> {
        let input = self.inputs().get(tensor)?;
        if !matches!(input.dtype, DType::I4 | DType::I8 | DType::U8) {
            return None;
        }
        let mut casts = Vec::new();
        for output in self.outputs() {
            collect_casts(&output.expr, tensor, None, &mut casts);
        }
        let first = (*casts.first()?)?;
        let is_exact = matches!(first, DType::F16 | DType::Bf16 | DType::F32);
        (is_exact && casts.iter().all(|&cast| cast == Some(first))).then_some(first)
    }
}

/// What each load of `tensor` in `expr`, itself cast to `cast` if it is
/// cast, is cast to.
fn collect_casts(
    expr: &TensorExpr,
    tensor: TensorParamId,
    cast: Option<DType>,
    casts: &mut Vec<Option<DType>>,
) {
    if matches!(expr, TensorExpr::Load { tensor: read, .. } if *read == tensor) {
        casts.push(cast);
    }
    let to = if let TensorExpr::Cast { to, .. } = expr { Some(*to) } else { None };
    for operand in expr.operands() {
        collect_casts(operand, tensor, to, casts);
    }
}
