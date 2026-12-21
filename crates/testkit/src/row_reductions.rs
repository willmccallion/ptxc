//! Row reductions of a 3 × 300 input: the compute, and its schedule with a
//! warp's lanes sharing each row's reduction, which combine by shuffles.
//!
//! NOTE: test code shared as a library. A builder handed a case it cannot
//! build has a bug, so it panics rather than returning an error (D52).

#![expect(
    clippy::unwrap_used,
    clippy::missing_panics_doc,
    reason = "test builders panic on cases they build wrong (D52)"
)]

use ptxc_core::{DType, Dim, Shape};
use ptxc_loop::{
    ComputeBuilder, ComputeDef, ComputeName, IterVarId, LoweredKernel, Primitive, Schedule,
    SplitFactor, TensorExpr, TensorName, ThreadAxis, VarName,
};
use ptxc_target::{SmVersion, preset};
use std::sync::Arc;

/// `y[row] = reduce(k, x[row, k])` over a 3 × 300 input of `dtype`.
pub fn rows(dtype: DType, reduce: impl FnOnce(IterVarId, TensorExpr) -> TensorExpr) -> ComputeDef {
    let mut compute = ComputeBuilder::new(ComputeName::new("rows"));
    let dims = [3, 300].map(Dim::new).to_vec();
    let x = compute.input(TensorName::new("x"), dtype, Shape::new(dims).unwrap());
    let (_, row) = compute.spatial(VarName::new("row"), Dim::new(3));
    let (axis, k) = compute.reduce_axis(VarName::new("k"), Dim::new(300));
    compute.output(TensorName::new("y"), reduce(axis, TensorExpr::load(x, vec![row, k])));
    compute.finish().unwrap()
}

/// Where a warp-shared row reduction's rows run.
#[derive(Clone, Copy, Debug)]
pub enum Rows {
    /// Over blocks.
    OverBlocks,
    /// Unrolled inside the reduction, each lane holding every row's partial.
    InsideReduction,
}

/// `compute`, a row reduction, its reduction split into 32 lanes on
/// `threadIdx.x`, which combine by shuffles, and its rows where `rows`
/// says, lowered for `sm_89`.
pub fn warp_rows(compute: ComputeDef, rows: Rows) -> LoweredKernel {
    let mut schedule = Schedule::new(Arc::new(compute));
    let nest = schedule.loops().nest().to_vec();
    let lanes = schedule.split(nest[1], vec![SplitFactor::new(32).unwrap()]).unwrap();
    schedule.apply(Primitive::Bind { loop_: lanes[1], axis: ThreadAxis::ThreadX }).unwrap();
    match rows {
        Rows::OverBlocks => {
            schedule.apply(Primitive::Bind { loop_: nest[0], axis: ThreadAxis::BlockX }).unwrap();
        }
        Rows::InsideReduction => {
            schedule.apply(Primitive::Reorder { order: vec![lanes[0], nest[0]] }).unwrap();
            schedule.apply(Primitive::Unroll { loop_: nest[0] }).unwrap();
        }
    }
    schedule.validate(&preset(SmVersion::SM_89).unwrap()).unwrap().lower()
}
