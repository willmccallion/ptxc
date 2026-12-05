//! Unrolled loops expanded before selection, so a scratch array they index
//! takes constant offsets, which ptxas keeps in registers. Whether ptxas
//! would unroll a rolled loop itself is its own heuristic, so only the
//! offsets ptxc emits are compared.

use crate::target;
use ptxc_codegen::generate;
use ptxc_core::{ByteSize, DType, Dim, Shape};
use ptxc_loop::{
    BinaryOp, ComputeBuilder, ComputeName, Primitive, ReduceOp, Schedule, SplitFactor, TensorExpr,
    TensorName, ThreadAxis, VarName,
};
use std::sync::Arc;

/// How a step's loops run.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Step {
    /// Serially.
    Rolled,
    /// Unrolled.
    Unrolled,
    /// Unrolled, each element of the depth first copying the thread's
    /// operands into registers.
    Held,
}

/// The PTX of a 256 by 256 by 256 f32 matmul scheduled as the SIMT
/// rule schedules one: the block rows and columns fused onto `blockIdx.x`,
/// blocks of 16 by 16 threads each accumulating a 4 by 4 tile, and the
/// reduction in steps of 8 with both operands staged in shared memory; the
/// step's loops run as `step` says.
fn module(step: Step) -> String {
    let shape = |dims: [u64; 2]| Shape::new(dims.map(Dim::new).to_vec()).unwrap();
    let mut compute = ComputeBuilder::new(ComputeName::new("matmul"));
    let lhs = compute.input(TensorName::new("a"), DType::F32, shape([256, 256]));
    let rhs = compute.input(TensorName::new("b"), DType::F32, shape([256, 256]));
    let (_, row) = compute.spatial(VarName::new("i"), Dim::new(256));
    let (_, column) = compute.spatial(VarName::new("j"), Dim::new(256));
    let (k_axis, k) = compute.reduce_axis(VarName::new("k"), Dim::new(256));
    let load = |tensor, index| Box::new(TensorExpr::load(tensor, index));
    let body =
        TensorExpr::Binary(BinaryOp::Mul, load(lhs, vec![row, k]), load(rhs, vec![k, column]));
    let sum = TensorExpr::Reduce { op: ReduceOp::Sum, axes: vec![k_axis], body: Box::new(body) };
    compute.output(TensorName::new("out"), sum);
    let mut schedule = Schedule::new(Arc::new(compute.finish().unwrap()));
    let nest = schedule.loops().nest().to_vec();
    let factors = |values: &[u64]| values.iter().map(|&f| SplitFactor::new(f).unwrap()).collect();
    let rows = schedule.split(nest[0], factors(&[16, 4])).unwrap();
    let columns = schedule.split(nest[1], factors(&[16, 4])).unwrap();
    let steps = schedule.split(nest[2], factors(&[8])).unwrap();
    let order =
        vec![rows[0], columns[0], rows[1], columns[1], steps[0], steps[1], rows[2], columns[2]];
    schedule.apply(Primitive::Reorder { order }).unwrap();
    let grid = schedule.fuse(vec![rows[0], columns[0]]).unwrap();
    let binds = [
        (grid, ThreadAxis::BlockX),
        (rows[1], ThreadAxis::ThreadY),
        (columns[1], ThreadAxis::ThreadX),
    ];
    for (loop_, axis) in binds {
        schedule.apply(Primitive::Bind { loop_, axis }).unwrap();
    }
    for tensor in [lhs, rhs] {
        schedule.apply(Primitive::CacheRead { tensor, at: steps[0] }).unwrap();
    }
    if step == Step::Held {
        for tensor in [lhs, rhs] {
            schedule.apply(Primitive::CacheLocal { tensor, at: steps[1] }).unwrap();
        }
    }
    if step != Step::Rolled {
        for loop_ in [steps[1], rows[2], columns[2]] {
            schedule.apply(Primitive::Unroll { loop_ }).unwrap();
        }
    }
    let kernel = schedule.validate(&target()).unwrap().lower();
    generate(&kernel, &target()).unwrap().to_string()
}

/// Whether every local-memory access in `module` is at a constant offset
/// into its array rather than through a computed address.
fn local_offsets_are_constant(module: &str) -> bool {
    let local =
        module.lines().filter(|line| line.contains("ld.local") || line.contains("st.local"));
    local.into_iter().all(|line| line.contains("[local_"))
}

#[test]
fn an_accumulator_indexed_by_an_unrolled_loop_needs_no_stack_frame() {
    let (unrolled, rolled) = (module(Step::Unrolled), module(Step::Rolled));

    let frame = ptxc_testkit::ptxas::stack_frame(&unrolled, &target().sm().to_string()).unwrap();

    assert!(local_offsets_are_constant(&unrolled));
    assert!(!local_offsets_are_constant(&rolled));
    assert_eq!(frame, ByteSize::new(0));
}

/// A thread's 4 adjacent columns of `b`, 16 aligned bytes, load as one
/// vector straight into the registers holding them; its rows of `a`, a
/// row of the tile apart, load one at a time.
#[test]
fn operands_held_in_registers_load_into_them_without_a_stack_frame() {
    let held = module(Step::Held);

    let frame = ptxc_testkit::ptxas::stack_frame(&held, &target().sm().to_string()).unwrap();

    assert_eq!(held.matches("ld.shared.v4.b32").count(), 8, "{held}");
    assert!(!held.contains(".local"), "{held}");
    assert_eq!(frame, ByteSize::new(0));
}
