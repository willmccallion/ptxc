//! Matrix products tiled on CUDA cores, f32 having no `mma`: the kernel
//! the rule builds, and that it computes exactly what the serial schedule
//! does.

use crate::{launch_dims, scheduled, shape};
use proptest::prelude::*;
use ptxc_core::float::Overflow;
use ptxc_core::{DType, Dim, HostTensor};
use ptxc_loop::{
    BinaryOp, ComputeBuilder, ComputeDef, ComputeName, ExprId, ReduceOp, Schedule, TensorExpr,
    TensorName, VarName, print_schedule, run,
};
use ptxc_schedule::default_schedule;
use ptxc_target::{SmVersion, preset};
use ptxc_testkit::golden;
use ptxc_testkit::tensorized::exact_inputs;
use std::sync::Arc;

/// How a product's operands are stored and broadcast.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Layout {
    /// `a` is stored `[k, m]` rather than `[m, k]`.
    pub(crate) a_transposed: bool,
    /// `b` is stored `[n, k]` rather than `[k, n]`.
    pub(crate) b_transposed: bool,
    /// `a` has no batch axis, and is read at the same matrix for every
    /// batch.
    pub(crate) a_broadcast: bool,
}

/// `out[batch, i, j] = sum over k of a[.., i, k] * b[batch, k, j]` on
/// `dtype` operands widened to f32, laid out as `layout` says.
pub(crate) fn product(
    dtype: DType,
    [batch, rows, columns, depth]: [u64; 4],
    layout: Layout,
) -> Arc<ComputeDef> {
    let mut compute = ComputeBuilder::new(ComputeName::new("product"));
    let oriented = |transposed: bool, [rows, columns]: [u64; 2]| {
        if transposed { [columns, rows] } else { [rows, columns] }
    };
    let a_matrix = oriented(layout.a_transposed, [rows, depth]);
    let b_matrix = oriented(layout.b_transposed, [depth, columns]);
    let a_dims =
        if layout.a_broadcast { a_matrix.to_vec() } else { [&[batch], &a_matrix[..]].concat() };
    let b_dims = [&[batch], &b_matrix[..]].concat();
    let lhs_input = compute.input(TensorName::new("a"), dtype, shape(&a_dims));
    let rhs_input = compute.input(TensorName::new("b"), dtype, shape(&b_dims));
    let (_, batch_axis) = compute.spatial(VarName::new("batch"), Dim::new(batch));
    let (_, row) = compute.spatial(VarName::new("i"), Dim::new(rows));
    let (_, column) = compute.spatial(VarName::new("j"), Dim::new(columns));
    let (k_axis, k) = compute.reduce_axis(VarName::new("k"), Dim::new(depth));
    let index = |batched: bool, transposed: bool, [row, column]: [ExprId; 2]| -> Vec<ExprId> {
        let matrix = if transposed { [column, row] } else { [row, column] };
        if batched { [&[batch_axis], &matrix[..]].concat() } else { matrix.to_vec() }
    };
    let widened = |tensor, index| TensorExpr::Cast {
        to: DType::F32,
        overflow: Overflow::Saturate,
        value: Box::new(TensorExpr::load(tensor, index)),
    };
    let lhs = widened(lhs_input, index(!layout.a_broadcast, layout.a_transposed, [row, k]));
    let rhs = widened(rhs_input, index(true, layout.b_transposed, [k, column]));
    let body = TensorExpr::Binary(BinaryOp::Mul, Box::new(lhs), Box::new(rhs));
    let sum = TensorExpr::Reduce { op: ReduceOp::Sum, axes: vec![k_axis], body: Box::new(body) };
    compute.output(TensorName::new("out"), sum);
    Arc::new(compute.finish().unwrap())
}

pub(crate) const PLAIN: Layout =
    Layout { a_transposed: false, b_transposed: false, a_broadcast: false };

/// The inputs of `compute`, an f32 product, from `values` in turn.
pub(crate) fn inputs(compute: &ComputeDef, values: &[f32]) -> Vec<HostTensor> {
    let mut remaining = values.iter().copied().cycle();
    compute
        .inputs()
        .iter()
        .map(|input| {
            let count = usize::try_from(input.shape.element_count().get()).unwrap();
            let data: Vec<f32> = remaining.by_ref().take(count).collect();
            HostTensor::new(input.shape.clone(), data.into()).unwrap()
        })
        .collect()
}

/// The bits of `compute`'s outputs under the default schedule and the
/// serial one.
pub(crate) fn tiled_and_serial(
    compute: &Arc<ComputeDef>,
    inputs: &[HostTensor],
) -> [Vec<Vec<u8>>; 2] {
    let target = preset(SmVersion::SM_89).unwrap();
    let tiled = default_schedule(Arc::clone(compute), &target).unwrap().lower();
    let serial = Schedule::new(Arc::clone(compute)).validate(&target).unwrap().lower();
    let bits = |outputs: Vec<HostTensor>| -> Vec<Vec<u8>> {
        outputs.iter().map(|output| output.data().to_le_bytes()).collect()
    };
    [bits(run(&tiled, inputs).unwrap()), bits(run(&serial, inputs).unwrap())]
}

#[test]
fn a_product_gives_blocks_of_16_by_16_threads_a_64_by_64_tile_each() {
    let compute = product(DType::F32, [2, 70, 45, 20], Layout { a_transposed: true, ..PLAIN });
    let target = preset(SmVersion::SM_89).unwrap();
    let kernel = default_schedule(Arc::clone(&compute), &target).unwrap().lower();

    let (text, launch) = scheduled(compute);

    assert_eq!(launch_dims(launch), ([4, 1, 1], [16, 16, 1]));
    // Three stages of both 64 by 32 f32 slices.
    assert_eq!(kernel.smem().get(), 3 * 2 * 64 * 32 * 4);
    golden::check("matmul_simt.txt", &text).unwrap();
}

/// A right operand stored depth innermost is staged depth by columns, as
/// the threads read it, and filled along its rows, its tile's rows padded
/// by 4 words (#189); one stored depth outermost already is staged so.
#[test]
fn on_cuda_cores_a_transposed_right_operand_is_staged_depth_by_columns_in_padded_rows() {
    let target = preset(SmVersion::SM_89).unwrap();
    let printed = |layout| {
        let compute = product(DType::F32, [2, 64, 64, 32], layout);
        print_schedule(&default_schedule(compute, &target).unwrap())
    };

    let transposed = printed(Layout { b_transposed: true, ..PLAIN });
    let plain = printed(PLAIN);

    assert!(transposed.contains("reindex b [batch] [k] [j]"), "{transposed}");
    assert!(transposed.contains("pad_rows b 4"), "{transposed}");
    assert!(!plain.contains("reindex") && !plain.contains("pad_rows"), "{plain}");
}

/// An output of at most 16 rows takes a tile as tall as covers them, a
/// thread summing up to 4 of them, 128 columns wide; one of 17 takes the
/// 64 by 64 tile (#180).
#[test]
fn on_cuda_cores_an_output_of_few_rows_takes_a_tile_as_tall_as_they_are() {
    let blocks_and_threads = |rows| {
        let (_, launch) = scheduled(product(DType::F32, [1, rows, 256, 64], PLAIN));
        launch_dims(launch)
    };

    let launches = [1, 3, 4, 12, 16, 17].map(blocks_and_threads);

    let expected = [
        ([2, 1, 1], [32, 1, 1]),
        ([2, 1, 1], [32, 1, 1]),
        ([2, 1, 1], [32, 1, 1]),
        ([2, 1, 1], [32, 4, 1]),
        ([2, 1, 1], [32, 4, 1]),
        ([4, 1, 1], [16, 16, 1]),
    ];
    assert_eq!(launches, expected);
}

#[test]
fn a_product_of_few_rows_matches_the_serial_schedule() {
    // Small integers, whose sums are exact in any order: the warp rule
    // these transposed products take sums its lanes' partials in a tree.
    for rows in [1, 3, 16] {
        let compute =
            product(DType::F32, [2, rows, 150, 70], Layout { b_transposed: true, ..PLAIN });

        let [tiled, serial] = tiled_and_serial(&compute, &exact_inputs(&compute));

        assert_eq!(tiled, serial, "{rows} rows");
    }
}

/// A transposed right operand's tile, its rows padded, takes more than a
/// third of a block's shared memory with the left's, so the steps pipeline
/// over two stages rather than three.
#[test]
fn on_cuda_cores_padded_rows_count_against_the_stages_that_fit() {
    let target = preset(SmVersion::SM_89).unwrap();
    let compute = product(DType::F32, [1, 64, 64, 64], Layout { b_transposed: true, ..PLAIN });

    let kernel = default_schedule(compute, &target).unwrap().lower();

    // `a`'s 64 by 32 slice, and `b`'s 32 rows of 64 columns padded by 4.
    assert_eq!(kernel.smem().get(), 2 * (64 * 32 + 32 * 68) * 4);
}

/// A right operand indexed `[batch, n, k]` but stored channels-last, its
/// columns innermost, already is stored depth by columns.
#[test]
fn on_cuda_cores_a_right_operand_stored_columns_innermost_is_not_reindexed() {
    let target = preset(SmVersion::SM_89).unwrap();
    let indexed = product(DType::F32, [2, 64, 64, 32], Layout { b_transposed: true, ..PLAIN });
    let stored = [ptxc_core::Layout::RowMajor, ptxc_core::Layout::ChannelsLast];
    let compute = (*indexed).clone().with_layouts(&stored, &[ptxc_core::Layout::RowMajor]);

    let printed = print_schedule(&default_schedule(Arc::new(compute.unwrap()), &target).unwrap());

    assert!(!printed.contains("reindex"), "{printed}");
}

#[test]
fn a_product_over_several_blocks_and_steps_matches_the_serial_schedule() {
    let compute = product(DType::F32, [2, 70, 75, 21], Layout { b_transposed: true, ..PLAIN });
    let values: Vec<f32> = (0..1000_u16).map(|n| (f32::from(n) * 0.37).sin()).collect();
    let inputs = inputs(&compute, &values);

    let [tiled, serial] = tiled_and_serial(&compute, &inputs);

    assert_eq!(tiled, serial);
}

proptest! {
    #![proptest_config(crate::cases(64))]

    /// Every layout and overhang sums each output in the serial order, so
    /// the results match exactly.
    #[test]
    fn a_tiled_product_matches_the_serial_schedule_exactly(
        extents in [1_u64..=2, 1_u64..=20, 1_u64..=20, 1_u64..=20],
        (a_transposed, b_transposed, a_broadcast) in any::<(bool, bool, bool)>(),
        values in prop::collection::vec(-4.0_f32..4.0, 64),
    ) {
        let layout = Layout { a_transposed, b_transposed, a_broadcast };
        let compute = product(DType::F32, extents, layout);

        let [tiled, serial] = tiled_and_serial(&compute, &inputs(&compute, &values));

        prop_assert_eq!(tiled, serial);
    }
}
