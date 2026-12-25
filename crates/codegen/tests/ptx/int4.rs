//! 4-bit integers unpacked from the bytes they share: shifted by a distance
//! computed from the element's position, or, where unrolling fixes the half,
//! by a constant one.

use crate::ptxas::assemble;
use crate::{emitted, target};
use ptxc_codegen::generate;
use ptxc_core::float::Overflow;
use ptxc_core::{DType, Dim, Shape};
use ptxc_loop::{
    ComputeBuilder, ComputeName, Primitive, ReduceOp, Schedule, TensorExpr, TensorName, VarName,
};
use ptxc_testkit::golden;
use std::sync::Arc;

fn shape(dims: &[u64]) -> Shape {
    Shape::new(dims.iter().copied().map(Dim::new).collect()).unwrap()
}

fn as_i32(value: TensorExpr) -> TensorExpr {
    TensorExpr::Cast { to: DType::I32, overflow: Overflow::Saturate, value: Box::new(value) }
}

#[test]
fn an_element_whose_half_varies_shifts_by_four_times_it() {
    let mut compute = ComputeBuilder::new(ComputeName::new("unpack"));
    let x = compute.input(TensorName::new("x"), DType::I4, shape(&[37]));
    let (_, i) = compute.spatial(VarName::new("i"), Dim::new(37));
    compute.output(TensorName::new("y"), as_i32(TensorExpr::load(x, vec![i])));

    let module = emitted(Arc::new(compute.finish().unwrap()));

    assemble(&module);
    golden::check("int4_varying_half.ptx", &module.to_string()).unwrap();
}

#[test]
fn a_pair_an_unrolled_loop_reads_loads_once_and_shifts_by_constants() {
    let mut compute = ComputeBuilder::new(ComputeName::new("pair_sums"));
    let x = compute.input(TensorName::new("x"), DType::I4, shape(&[8, 2]));
    let (_, i) = compute.spatial(VarName::new("i"), Dim::new(8));
    let (k_axis, k) = compute.reduce_axis(VarName::new("k"), Dim::new(2));
    let body = Box::new(as_i32(TensorExpr::load(x, vec![i, k])));
    let sum = TensorExpr::Reduce { op: ReduceOp::Sum, axes: vec![k_axis], body };
    compute.output(TensorName::new("y"), sum);
    let mut schedule = Schedule::new(Arc::new(compute.finish().unwrap()));
    let reduction = schedule.loops().nest()[1];
    schedule.apply(Primitive::Unroll { loop_: reduction }).unwrap();
    let kernel = schedule.validate(&target()).unwrap().lower();

    let module = generate(&kernel, &target()).unwrap();

    assemble(&module);
    golden::check("int4_unrolled_pair.ptx", &module.to_string()).unwrap();
}
