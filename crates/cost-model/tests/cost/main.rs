//! Cost models through their public API: the features of hand-built
//! kernels, Kendall's τ, and the roofline's predictions.

#![allow(clippy::unwrap_used, clippy::panic, reason = "test code: a panic is a test failure")]

mod dataset;
mod features;
mod learned;
mod roofline;

use ptxc_core::{DType, Dim, Shape};
use ptxc_loop::{
    BinaryOp, ComputeBuilder, ComputeDef, ComputeName, LoweredKernel, ReduceOp, TensorExpr,
    TensorName, VarName,
};
use ptxc_target::{SmVersion, Target, preset};
use std::sync::Arc;

pub(crate) fn target() -> Target {
    preset(SmVersion::SM_89).unwrap()
}

fn shape(dims: &[u64]) -> Shape {
    Shape::new(dims.iter().copied().map(Dim::new).collect()).unwrap()
}

/// `y[i] = x[i] + z[i]` over `length` f32 elements.
pub(crate) fn add(length: u64) -> Arc<ComputeDef> {
    let mut compute = ComputeBuilder::new(ComputeName::new("add"));
    let x = compute.input(TensorName::new("x"), DType::F32, shape(&[length]));
    let z = compute.input(TensorName::new("z"), DType::F32, shape(&[length]));
    let (_, i) = compute.spatial(VarName::new("i"), Dim::new(length));
    let sum = TensorExpr::Binary(
        BinaryOp::Add,
        Box::new(TensorExpr::load(x, vec![i])),
        Box::new(TensorExpr::load(z, vec![i])),
    );
    compute.output(TensorName::new("y"), sum);
    Arc::new(compute.finish().unwrap())
}

/// `out[i, j] = sum over k of a[i, k] * b[k, j]` on `dtype` operands,
/// summed in f32.
pub(crate) fn matmul(dtype: DType, [rows, columns, depth]: [u64; 3]) -> Arc<ComputeDef> {
    let mut compute = ComputeBuilder::new(ComputeName::new("matmul"));
    let lhs = compute.input(TensorName::new("a"), dtype, shape(&[rows, depth]));
    let rhs = compute.input(TensorName::new("b"), dtype, shape(&[depth, columns]));
    let (_, i) = compute.spatial(VarName::new("i"), Dim::new(rows));
    let (_, j) = compute.spatial(VarName::new("j"), Dim::new(columns));
    let (k_axis, k) = compute.reduce_axis(VarName::new("k"), Dim::new(depth));
    let widened = |tensor, index| TensorExpr::Cast {
        to: DType::F32,
        overflow: ptxc_core::float::Overflow::Saturate,
        value: Box::new(TensorExpr::load(tensor, index)),
    };
    let body = TensorExpr::Binary(
        BinaryOp::Mul,
        Box::new(widened(lhs, vec![i, k])),
        Box::new(widened(rhs, vec![k, j])),
    );
    let sum = TensorExpr::Reduce { op: ReduceOp::Sum, axes: vec![k_axis], body: Box::new(body) };
    compute.output(TensorName::new("out"), sum);
    Arc::new(compute.finish().unwrap())
}

/// `compute` under its default schedule.
pub(crate) fn lowered(compute: &Arc<ComputeDef>) -> LoweredKernel {
    ptxc_schedule::default_schedule(Arc::clone(compute), &target()).unwrap().lower()
}
