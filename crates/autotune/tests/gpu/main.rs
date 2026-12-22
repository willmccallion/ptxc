//! Measuring on the GPU: a candidate is timed only once its outputs match
//! its workload's default schedule. Compiled only with `--features gpu`;
//! without a GPU these fail rather than skip.

#![cfg(feature = "gpu")]
#![allow(clippy::unwrap_used, clippy::panic, reason = "test code: a panic is a test failure")]

use ptxc_autotune::{Candidate, GpuMeasurer, MeasureError, Measurer, Timing};
use ptxc_core::{DType, Dim, Shape};
use ptxc_cuda::{DeviceOrdinal, Driver};
use ptxc_loop::{
    BinaryOp, ComputeBuilder, ComputeDef, ComputeName, ReduceOp, TensorExpr, TensorName, VarName,
};
use ptxc_schedule::{Point, Workload, default_sketch};
use ptxc_target::{SmVersion, Target, preset};
use ptxc_testkit::chains::centring;
use std::num::NonZeroU32;
use std::sync::Arc;

fn target() -> Target {
    preset(SmVersion::SM_89).unwrap()
}

fn measurer() -> GpuMeasurer {
    let device = Driver::load().unwrap().device(DeviceOrdinal::new(0)).unwrap();
    let timing = Timing { warmups: 1, repeats: NonZeroU32::new(5).unwrap() };
    GpuMeasurer::new(device.primary_context(), target(), timing).unwrap()
}

fn shape(dims: &[u64]) -> Shape {
    Shape::new(dims.iter().copied().map(Dim::new).collect()).unwrap()
}

/// `out[i, j] = sum over k of a[i, k] op b[k, j]`, f32.
fn product(op: BinaryOp, [rows, columns, depth]: [u64; 3]) -> Arc<ComputeDef> {
    let mut compute = ComputeBuilder::new(ComputeName::new("product"));
    let lhs = compute.input(TensorName::new("a"), DType::F32, shape(&[rows, depth]));
    let rhs = compute.input(TensorName::new("b"), DType::F32, shape(&[depth, columns]));
    let (_, i) = compute.spatial(VarName::new("i"), Dim::new(rows));
    let (_, j) = compute.spatial(VarName::new("j"), Dim::new(columns));
    let (k_axis, k) = compute.reduce_axis(VarName::new("k"), Dim::new(depth));
    let body = TensorExpr::Binary(
        op,
        Box::new(TensorExpr::load(lhs, vec![i, k])),
        Box::new(TensorExpr::load(rhs, vec![k, j])),
    );
    let sum = TensorExpr::Reduce { op: ReduceOp::Sum, axes: vec![k_axis], body: Box::new(body) };
    compute.output(TensorName::new("out"), sum);
    Arc::new(compute.finish().unwrap())
}

#[test]
fn a_correct_candidate_is_timed() {
    // A point of the product's sketch other than its default: 8 by 8
    // threads of 2 by 2 outputs, 16 deep, two stages.
    let workload = product(BinaryOp::Mul, [100, 70, 90]);
    let sketch = default_sketch(&workload, &target());
    let point = Point::new(vec![8, 8, 2, 2, 16, 2]);
    let kernel = sketch.sketched(&point, &target()).unwrap().kernel;

    let measured = measurer().measure(&[Candidate { workload: Workload::Stage(workload), kernel }]);

    let [Ok(latency)] = measured.as_slice() else { panic!("{measured:?}") };
    assert!(latency.get() > 0.0 && latency.get().is_finite(), "{latency:?}");
}

#[test]
fn a_candidate_computing_something_else_is_rejected_before_it_is_timed() {
    // The kernel sums `a + b` where the workload sums `a * b`.
    let workload = product(BinaryOp::Mul, [64, 64, 32]);
    let planted = product(BinaryOp::Add, [64, 64, 32]);
    let kernel = ptxc_schedule::default_schedule(planted, &target()).unwrap().lower();

    let measured = measurer().measure(&[Candidate { workload: Workload::Stage(workload), kernel }]);

    assert!(matches!(measured.as_slice(), [Err(MeasureError::Wrong(_))]), "{measured:?}");
}

#[test]
fn a_chain_s_candidate_is_checked_against_its_default_and_timed() {
    // A warp a row and two rows a block, where the default gives each row
    // a block of 128 threads.
    let workload = Workload::Chain(centring([64, 768]));
    let sketch = workload.sketches(&target()).swap_remove(0);
    let kernel = sketch.sketched(&Point::new(vec![32, 2]), &target()).unwrap().kernel;

    let measured = measurer().measure(&[Candidate { workload, kernel }]);

    let [Ok(latency)] = measured.as_slice() else { panic!("{measured:?}") };
    assert!(latency.get() > 0.0 && latency.get().is_finite(), "{latency:?}");
}
