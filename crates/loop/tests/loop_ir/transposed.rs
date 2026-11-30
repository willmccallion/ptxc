//! A transposed operand staged depth by columns, as the CUDA-core rule
//! stages one (#189): filled along its input's rows, down its tile's
//! columns, and with its tile's rows padded.

use crate::compute_build::{load, shape};
use crate::interp::{ints, run_default, tensor};
use crate::lower::lower;
use crate::schedule_support::open;
use ptxc_core::{DType, Dim, Idx};
use ptxc_loop::{
    BufferId, ComputeBuilder, ComputeDef, ComputeName, ExprId, IterVarId, KernelVar, LoweredKernel,
    Open, Primitive, ReduceOp, RowPadding, Schedule, SplitFactor, Stmt, TensorExpr, TensorName,
    TensorParamId, ThreadAxis, ValueExpr, VarId, VarName, run,
};
use std::sync::Arc;

/// `out[i, j] = sum over k of a[i, k] * b[j, k]` on `i32` over `extents`,
/// `b` stored transposed, and its depth axis and column axis.
fn by_transposed([rows, columns, depth]: [u64; 3]) -> (Arc<ComputeDef>, [IterVarId; 2]) {
    let mut compute = ComputeBuilder::new(ComputeName::new("by_transposed"));
    let left = compute.input(TensorName::new("a"), DType::I32, shape(&[rows, depth]));
    let right = compute.input(TensorName::new("b"), DType::I32, shape(&[columns, depth]));
    let (_, i) = compute.spatial(VarName::new("i"), Dim::new(rows));
    let (j_axis, j) = compute.spatial(VarName::new("j"), Dim::new(columns));
    let (k_axis, k) = compute.reduce_axis(VarName::new("k"), Dim::new(depth));
    let product = TensorExpr::Binary(
        ptxc_loop::BinaryOp::Mul,
        Box::new(load(left, &[i, k])),
        Box::new(load(right, &[j, k])),
    );
    let sum = TensorExpr::Reduce { op: ReduceOp::Sum, axes: vec![k_axis], body: Box::new(product) };
    compute.output(TensorName::new("out"), sum);
    (Arc::new(compute.finish().unwrap()), [k_axis, j_axis])
}

/// The transposed operand of an 8 by 8 by 8 `by_transposed`, staged depth by
/// columns in 4 by 4 tiles, as the CUDA-core rule stages one, for blocks
/// of 4 by 4 threads.
fn staged_by_depth() -> (Arc<ComputeDef>, Schedule<Open>) {
    let (compute, [k, j]) = by_transposed([8, 8, 8]);
    let (mut schedule, nest) = open(&compute);
    let by = |factor| vec![SplitFactor::new(factor).unwrap()];
    let rows = schedule.split(nest[0], by(4)).unwrap();
    let columns = schedule.split(nest[1], by(4)).unwrap();
    let steps = schedule.split(nest[2], by(4)).unwrap();
    let order = vec![rows[0], columns[0], rows[1], columns[1]];
    schedule.apply(Primitive::Reorder { order }).unwrap();
    for (loop_, axis) in [(rows[1], ThreadAxis::ThreadY), (columns[1], ThreadAxis::ThreadX)] {
        schedule.apply(Primitive::Bind { loop_, axis }).unwrap();
    }
    let right = TensorParamId::new(1);
    schedule.apply(Primitive::Reindex { tensor: right, groups: vec![vec![k], vec![j]] }).unwrap();
    schedule.apply(Primitive::CacheRead { tensor: right, at: steps[0] }).unwrap();
    (compute, schedule)
}

/// `kernel`, a lowered `staged_by_depth`, computes what the serial
/// schedule does on operands counting up from distinct starts.
fn agrees_by_depth(compute: &Arc<ComputeDef>, kernel: &LoweredKernel) {
    let counting = |start: i32| (start..start + 64).collect::<Vec<_>>();
    let inputs = [tensor(&[8, 8], counting(1)), tensor(&[8, 8], counting(-40))];
    let expected = run_default(compute, &inputs).unwrap();
    assert_eq!(ints(&run(kernel, &inputs).unwrap()[0]), ints(&expected[0]));
}

/// The places in its tile and its input of the first element copied from
/// `input`, for the thread at `x` on `threadIdx.x` with every other
/// variable 0.
fn first_copy(kernel: &LoweredKernel, input: BufferId, x: i64) -> [i64; 2] {
    let indices = copied_from(kernel.body(), input).unwrap();
    let values = |var: VarId| {
        Some(match kernel.vars()[var] {
            KernelVar::Thread { axis: ThreadAxis::ThreadX, .. } => x,
            _ => 0,
        })
    };
    indices.map(|index| kernel.exprs().evaluate(index, &values).unwrap())
}

/// The indices written and read by the first copy from `input` in `stmt`.
fn copied_from(stmt: &Stmt, input: BufferId) -> Option<[ExprId; 2]> {
    match stmt {
        Stmt::Store { index, value: ValueExpr::Load { buffer, index: read }, .. }
            if *buffer == input =>
        {
            Some([*index, *read])
        }
        Stmt::AsyncCopy { target_index, source, source_index, .. } if *source == input => {
            Some([*target_index, *source_index])
        }
        Stmt::Seq(steps) => steps.iter().find_map(|step| copied_from(step, input)),
        Stmt::For { body, .. } | Stmt::Alloc { body, .. } => copied_from(body, input),
        Stmt::If { then, .. } => copied_from(then, input),
        _ => None,
    }
}

#[test]
fn a_transposed_operand_staged_depth_by_columns_fills_along_its_rows() {
    let (compute, schedule) = staged_by_depth();

    let kernel = lower(schedule);

    let input = kernel.params()[1].buffer;
    let [[_, first], [_, second]] = [0, 1].map(|x| first_copy(&kernel, input, x));
    assert_eq!(second - first, 1);
    agrees_by_depth(&compute, &kernel);
}

#[test]
fn a_transposed_operand_with_padded_rows_fills_each_row_past_the_last_ones_padding() {
    let (compute, mut schedule) = staged_by_depth();
    let padding = RowPadding::new(4).unwrap();
    schedule.apply(Primitive::PadRows { tensor: TensorParamId::new(1), padding }).unwrap();

    let kernel = lower(schedule);

    let input = kernel.params()[1].buffer;
    let [[first, _], [second, _]] = [0, 1].map(|x| first_copy(&kernel, input, x));
    assert_eq!(second - first, 4 + 4);
    assert_eq!(kernel.smem().get(), 4 * (4 + 4) * 4);
    agrees_by_depth(&compute, &kernel);
}
