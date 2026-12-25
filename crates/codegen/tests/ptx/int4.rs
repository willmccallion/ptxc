//! 4-bit integers unpacked from the bytes they share: shifted by a distance
//! computed from the element's position, or, where unrolling fixes the half,
//! by a constant one.

use crate::ptxas::assemble;
use crate::{emitted, target};
use ptxc_codegen::generate;
use ptxc_core::float::Overflow;
use ptxc_core::{DType, Dim, Idx, Shape};
use ptxc_loop::{
    ComputeBuilder, ComputeName, Primitive, ReduceOp, Schedule, TensorExpr, TensorName, TileOrder,
    VarName,
};
use ptxc_target::MmaShape;
use ptxc_testkit::golden;
use ptxc_testkit::scaled_weights::{ScaledProduct, Scales};
use ptxc_testkit::tensorized::{ONE_TILE, Operands, stored_product, tensorized};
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

/// A bf16 product by 4-bit weights, their depth stored innermost.
#[test]
fn a_thread_loads_eight_weights_as_a_word_and_stores_them_as_one_vector() {
    let extents = [64, 64, 64];
    let shape = MmaShape { m: Dim::new(16), n: Dim::new(8), k: Dim::new(16) };
    let instruction = target().mma_instruction(shape, DType::Bf16, DType::F32).unwrap();
    let operands = Operands::matmul(extents, TileOrder::Transposed);
    let compute = stored_product(instruction, [DType::Bf16, DType::I4], extents, operands);
    let mut schedule = tensorized(&compute, ONE_TILE, instruction);
    schedule.apply(Primitive::Widen { tensor: Idx::new(1) }).unwrap();
    let kernel = schedule.validate(&target()).unwrap().lower();

    let module = generate(&kernel, &target()).unwrap();

    assemble(&module);
    let text = module.to_string();
    assert!(text.contains("ld.global.b32") && text.contains("st.shared.v4.b32"), "{text}");
    assert!(!text.contains("ld.global.s8") && !text.contains("ld.local.s8"), "{text}");
}

/// One bf16 row times int4 weights, each block of 32 with a bf16 scale.
#[test]
fn a_lane_loads_eight_weights_of_a_row_their_scale_and_what_they_multiply_in_three() {
    let product = ScaledProduct {
        float: DType::Bf16,
        weights: DType::I4,
        extents: [1, 96, 1024],
        order: TileOrder::Transposed,
        scales: Scales::Blocks(32),
    };

    let module = emitted(product.compute());

    assemble(&module);
    let text = module.to_string();
    let instructions = text.lines().filter_map(|line| line.split_whitespace().next());
    let loads: Vec<&str> = instructions.filter(|name| name.starts_with("ld.global")).collect();
    assert_eq!(loads, ["ld.global.v4.b32", "ld.global.b32", "ld.global.b16"], "{text}");
}
