//! An input's elements held in registers: each run of them one load, of 4,
//! 8 or 16 bytes, whatever their width.

use crate::ptxas::assemble;
use crate::target;
use ptxc_codegen::generate;
use ptxc_core::float::Overflow;
use ptxc_core::{DType, Dim, Idx, Shape};
use ptxc_loop::{
    ComputeBuilder, ComputeName, Primitive, Schedule, SplitFactor, TensorExpr, TensorName, VarName,
};
use std::sync::Arc;

/// The loads from global memory in the PTX of an `i32` copy of `x`, `width`
/// elements of `dtype` held at a time in each of its 4 steps.
fn loads(dtype: DType, width: u64) -> Vec<String> {
    let mut compute = ComputeBuilder::new(ComputeName::new("copy"));
    let extent = Dim::new(4 * width);
    let x = compute.input(TensorName::new("x"), dtype, Shape::new(vec![extent]).unwrap());
    let (_, i) = compute.spatial(VarName::new("i"), extent);
    let value = Box::new(TensorExpr::load(x, vec![i]));
    let copied = TensorExpr::Cast { to: DType::I32, overflow: Overflow::Saturate, value };
    compute.output(TensorName::new("y"), copied);
    let mut schedule = Schedule::new(Arc::new(compute.finish().unwrap()));
    let whole = schedule.loops().nest()[0];
    let parts = schedule.split(whole, vec![SplitFactor::new(width).unwrap()]).unwrap();
    schedule.apply(Primitive::Unroll { loop_: parts[1] }).unwrap();
    schedule.apply(Primitive::CacheLocal { tensor: Idx::new(0), at: parts[0] }).unwrap();
    let kernel = schedule.validate(&target()).unwrap().lower();
    let module = generate(&kernel, &target()).unwrap();
    assemble(&module);
    let text = module.to_string();
    let instructions = text.lines().filter_map(|line| line.split_whitespace().next());
    instructions.filter(|name| name.starts_with("ld.global")).map(str::to_owned).collect()
}

#[test]
fn a_run_of_elements_is_one_load() {
    let runs = [(DType::I4, [8, 16, 32]), (DType::I8, [4, 8, 16]), (DType::Bf16, [2, 4, 8])];
    for (dtype, [word, pair, four]) in runs {
        assert_eq!(loads(dtype, word), ["ld.global.b32"], "{dtype:?}");
        assert_eq!(loads(dtype, pair), ["ld.global.v2.b32"], "{dtype:?}");
        assert_eq!(loads(dtype, four), ["ld.global.v4.b32"], "{dtype:?}");
    }
}
