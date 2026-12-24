//! Matrix products tiled on tensor cores where the target has an `mma`
//! for their types: the kernel the rule builds, and that it computes
//! exactly what the serial schedule does on inputs whose sums are exact.

use crate::matmul::{Layout, PLAIN, product, tiled_and_serial};
use crate::{launch_dims, scheduled, shape};
use proptest::prelude::*;
use proptest::sample::select;
use ptxc_core::float::Overflow;
use ptxc_core::{DType, Dim};
use ptxc_loop::{
    BinaryOp, ComputeBuilder, ComputeDef, ComputeName, ReduceOp, TensorExpr, TensorName, TileOrder,
    VarName, print_kernel, print_schedule,
};
use ptxc_schedule::default_schedule;
use ptxc_target::{MmaShape, SmVersion, Target, preset};
use ptxc_testkit::golden;
use ptxc_testkit::tensorized::{self, Operands, exact_inputs};
use std::sync::Arc;

fn target() -> Target {
    preset(SmVersion::SM_89).unwrap()
}

fn on_tensor_cores(compute: Arc<ComputeDef>) -> bool {
    default_schedule(compute, &target()).unwrap().lower().multiplies_on_tensor_cores()
}

#[test]
fn an_f16_product_gives_blocks_of_four_warps_a_64_by_64_tile_each() {
    let compute = product(DType::F16, [2, 70, 45, 20], Layout { a_transposed: true, ..PLAIN });
    let kernel = default_schedule(Arc::clone(&compute), &target()).unwrap().lower();

    let (text, launch) = scheduled(compute);

    assert_eq!(launch_dims(launch), ([4, 1, 1], [32, 2, 2]));
    // Four stages of both 64 by 32 f16 slices.
    assert_eq!(kernel.smem().get(), 4 * 2 * 64 * 32 * 2);
    golden::check("matmul_mma.txt", &text).unwrap();
}

#[test]
fn every_product_takes_the_64_by_64_tile_ragged_or_not() {
    // 16 by 16 tiles over 1000 by 1000, 3 by 3 over each of 32 batches of
    // 129 by 129, and 16 by 6 over 1000 by 384 (D152).
    let large = product(DType::F16, [1, 1000, 1000, 16], PLAIN);
    let batched = product(DType::F16, [32, 129, 129, 16], PLAIN);
    let small = product(DType::F16, [1, 1000, 384, 32], PLAIN);
    let kernels = [&large, &small]
        .map(|compute| default_schedule(Arc::clone(compute), &target()).unwrap().lower());

    let [(_, large_launch), (_, batched_launch), (_, small_launch)] =
        [large, batched, small].map(scheduled);

    assert_eq!(launch_dims(large_launch), ([256, 1, 1], [32, 2, 2]));
    assert_eq!(launch_dims(batched_launch), ([288, 1, 1], [32, 2, 2]));
    assert_eq!(launch_dims(small_launch), ([96, 1, 1], [32, 2, 2]));
    // Four stages of the 64 by 32 and 32 by 64 slices, their 16-byte units
    // swizzled by their row's place among 8; the f32 output staged in the
    // bytes of `a`'s tile once the sum is done, 32 rows of 64 at a time,
    // each row followed by 4 words.
    for kernel in &kernels {
        assert_eq!(kernel.smem().get(), 4 * 2 * 64 * 32 * 2);
        let text = print_kernel(kernel);
        assert!(text.contains("%a_tile: f16[8192] shared swizzle<3,4,3>"), "{text}");
        assert!(text.contains("%b_tile: f16[8192] shared swizzle<3,4,3>"), "{text}");
        assert!(text.contains("%staged: f32[2176] shared"), "{text}");
    }
}

#[test]
fn a_product_of_whole_small_tiles_takes_them_however_many() {
    // BERT's projections at batch 8, and a square of 256 by 256 small tiles.
    let projection = product(DType::F16, [1, 1024, 768, 768], PLAIN);
    let square = product(DType::F16, [1, 16384, 16384, 16], PLAIN);

    let [(_, projection_launch), (_, square_launch)] = [projection, square].map(scheduled);

    assert_eq!(launch_dims(projection_launch), ([192, 1, 1], [32, 2, 2]));
    assert_eq!(launch_dims(square_launch), ([65536, 1, 1], [32, 2, 2]));
}

#[test]
fn a_product_shorter_or_narrower_than_its_tiles_computes_only_its_own_rows_and_columns() {
    // 4 rows or 4 columns of each batch's tile in use.
    let short = product(DType::F16, [16, 4, 136, 16], PLAIN);
    let narrow = product(DType::F16, [16, 136, 4, 16], PLAIN);

    let narrower = product(DType::F16, [32, 128, 100, 16], PLAIN);
    // Few batches of many tiles each, ragged.
    let batched = product(DType::F16, [4, 250, 1000, 16], PLAIN);

    let [(_, short_launch), (_, narrow_launch), (_, narrower_launch), (_, batched_launch)] =
        [short.clone(), narrow, narrower, batched].map(scheduled);

    assert_eq!(launch_dims(short_launch), ([48, 1, 1], [32, 2, 2]));
    assert_eq!(launch_dims(narrow_launch), ([48, 1, 1], [32, 2, 2]));
    assert_eq!(launch_dims(narrower_launch), ([128, 1, 1], [32, 2, 2]));
    assert_eq!(launch_dims(batched_launch), ([256, 1, 1], [32, 2, 2]));
    let [tiled, serial] = tiled_and_serial(&short, &exact_inputs(&short));
    assert_eq!(tiled, serial);
}

#[test]
fn a_products_blocks_run_in_groups_of_eight_rows_a_column_at_a_time() {
    // 24 rows of tiles by 8 columns, ragged: block b computes row
    // 8 * (b / 64) + b % 8 and column (b / 8) % 8.
    let compute = product(DType::F16, [1, 1500, 500, 16], PLAIN);

    let (text, launch) = scheduled(compute);

    assert_eq!(launch_dims(launch), ([192, 1, 1], [32, 2, 2]));
    let block = "%batch_i.0.0_j.0_i.0.1";
    assert!(text.contains(&format!("{block} = blockIdx.x")), "{text}");
    let rows = format!("floordiv({block}, 64) * 8192 + floormod({block}, 8) * 1024");
    assert!(text.contains(&rows), "{text}");
    assert!(text.contains(&format!("floormod(floordiv({block}, 8), 8) * 64")), "{text}");
}

#[test]
fn a_group_is_as_tall_as_the_largest_divisor_of_the_rows_up_to_eight() {
    // 9 batches of 6 rows by 2 columns of tiles, the rows one group; 11
    // rows by 9 columns, ragged, which no group divides.
    let six = product(DType::F16, [9, 384, 128, 16], PLAIN);
    let eleven = product(DType::F16, [1, 700, 550, 16], PLAIN);

    let [(six_text, six_launch), (eleven_text, eleven_launch)] =
        [six.clone(), eleven].map(scheduled);

    assert_eq!(launch_dims(six_launch), ([108, 1, 1], [32, 2, 2]));
    assert!(six_text.contains("floormod(%batch_i.0.0_j.0_i.0.1, 6) * 1024"), "{six_text}");
    assert_eq!(launch_dims(eleven_launch), ([99, 1, 1], [32, 2, 2]));
    assert!(eleven_text.contains("%batch_i.0_j.0 = blockIdx.x"), "{eleven_text}");
    assert!(eleven_text.contains("floordiv(%batch_i.0_j.0, 9) * 35200"), "{eleven_text}");
    let [tiled, serial] = tiled_and_serial(&six, &exact_inputs(&six));
    assert_eq!(tiled, serial);
}

#[test]
fn a_grid_the_gpu_holds_at_once_keeps_its_rows_in_order() {
    // 8 by 8 tiles, and 24 by 4, ragged: 64 and 96 blocks, as many as the
    // GPU holds at once.
    let square = product(DType::F16, [1, 500, 500, 16], PLAIN);
    let tall = product(DType::F16, [1, 1500, 250, 16], PLAIN);

    let [(square_text, square_launch), (tall_text, tall_launch)] = [square, tall].map(scheduled);

    assert_eq!(launch_dims(square_launch), ([64, 1, 1], [32, 2, 2]));
    assert_eq!(launch_dims(tall_launch), ([96, 1, 1], [32, 2, 2]));
    for text in [square_text, tall_text] {
        assert!(text.contains("%batch_i.0_j.0 = blockIdx.x"), "{text}");
    }
}

/// An 8-bit integer product summed in `i32`, which the `mma` table takes.
fn integer_product(multiplicands: DType) -> Arc<ComputeDef> {
    let shape = MmaShape { m: Dim::new(16), n: Dim::new(8), k: Dim::new(32) };
    let instruction = target().mma_instruction(shape, multiplicands, DType::I32).unwrap();
    let extents = [20, 12, 40];
    tensorized::product(instruction, extents, Operands::matmul(extents, TileOrder::RowMajor))
}

/// `out[i, j] = sum over k of a[i, k] * b[k, j]` with `a` f16 and `b`
/// bf16, both widened to f32, which no `mma` multiplies.
fn mixed_product() -> Arc<ComputeDef> {
    let mut compute = ComputeBuilder::new(ComputeName::new("mixed"));
    let lhs = compute.input(TensorName::new("a"), DType::F16, shape(&[16, 16]));
    let rhs = compute.input(TensorName::new("b"), DType::Bf16, shape(&[16, 8]));
    let (_, row) = compute.spatial(VarName::new("i"), Dim::new(16));
    let (_, column) = compute.spatial(VarName::new("j"), Dim::new(8));
    let (k_axis, k) = compute.reduce_axis(VarName::new("k"), Dim::new(16));
    let widened = |tensor, index| {
        let value = Box::new(TensorExpr::load(tensor, index));
        Box::new(TensorExpr::Cast { to: DType::F32, overflow: Overflow::Saturate, value })
    };
    let body = TensorExpr::Binary(
        BinaryOp::Mul,
        widened(lhs, vec![row, k]),
        widened(rhs, vec![k, column]),
    );
    let sum = TensorExpr::Reduce { op: ReduceOp::Sum, axes: vec![k_axis], body: Box::new(body) };
    compute.output(TensorName::new("out"), sum);
    Arc::new(compute.finish().unwrap())
}

#[test]
fn a_product_goes_to_tensor_cores_only_where_an_mma_takes_its_types() {
    let extents = [1, 20, 12, 40];
    let floats = [DType::F16, DType::Bf16, DType::F8E4M3Fn, DType::F8E5M2, DType::F32]
        .map(|dtype| on_tensor_cores(product(dtype, extents, PLAIN)));
    let integers = [DType::I8, DType::U8].map(|dtype| on_tensor_cores(integer_product(dtype)));

    assert_eq!(floats, [true, true, true, true, false]);
    assert_eq!(integers, [true, true]);
    assert!(!on_tensor_cores(mixed_product()));
}

/// The bf16 product over `extents` of `a`, stored in `stored`'s first
/// type, and `b` in its second, cast to bf16 where they are not.
fn bf16_product_of(stored: [DType; 2], extents: [u64; 3]) -> Arc<ComputeDef> {
    let shape = MmaShape { m: Dim::new(16), n: Dim::new(8), k: Dim::new(16) };
    let instruction = target().mma_instruction(shape, DType::Bf16, DType::F32).unwrap();
    let operands = Operands::matmul(extents, TileOrder::Transposed);
    tensorized::stored_product(instruction, stored, extents, operands)
}

#[test]
fn a_product_by_int8_weights_widens_their_tile_and_no_other() {
    let compute = bf16_product_of([DType::Bf16, DType::I8], [70, 45, 40]);
    let schedule = default_schedule(Arc::clone(&compute), &target()).unwrap();

    let steps = print_schedule(&schedule);
    let kernel = schedule.lower();

    assert_eq!(steps.matches("widen ").count(), 1, "{steps}");
    assert!(steps.contains("widen b"), "{steps}");
    assert!(kernel.multiplies_on_tensor_cores());
    // Four stages of both 64 by 32 bf16 slices.
    assert_eq!(kernel.smem().get(), 4 * 2 * 64 * 32 * 2);
    let text = print_kernel(&kernel);
    assert!(text.contains("%b_tile: bf16[8192] shared swizzle<3,4,3>"), "{text}");
    let [tiled, serial] = tiled_and_serial(&compute, &exact_inputs(&compute));
    assert_eq!(tiled, serial);
}

#[test]
fn an_eight_bit_product_on_tensor_cores_matches_the_serial_schedule_exactly() {
    for compute in [integer_product(DType::I8), integer_product(DType::U8)] {
        let [tiled, serial] = tiled_and_serial(&compute, &exact_inputs(&compute));

        assert_eq!(tiled, serial);
    }
}

proptest! {
    #![proptest_config(crate::cases(32))]

    /// Every layout and overhang of an f16, bf16 or FP8 product gives the
    /// serial schedule's result on inputs whose sums are exact.
    #[test]
    fn a_product_on_tensor_cores_matches_the_serial_schedule_exactly(
        dtype in select(vec![DType::F16, DType::Bf16, DType::F8E4M3Fn]),
        extents in [1_u64..=2, 1_u64..=40, 1_u64..=40, 1_u64..=40],
        (a_transposed, b_transposed, a_broadcast) in any::<(bool, bool, bool)>(),
    ) {
        let compute = product(dtype, extents, Layout { a_transposed, b_transposed, a_broadcast });

        let [tiled, serial] = tiled_and_serial(&compute, &exact_inputs(&compute));

        prop_assert_eq!(tiled, serial);
    }
}

#[test]
fn an_output_stored_with_its_rows_innermost_is_written_from_its_fragments() {
    // Channels-last over `[batch, i, j]` stores `i` innermost, so the
    // tile's columns are no run of adjacent elements.
    let compute = product(DType::F16, [2, 64, 64, 32], PLAIN);
    let inputs: Vec<ptxc_core::Layout> =
        compute.inputs().iter().map(|input| input.layout).collect();
    let rows_innermost =
        (*compute).clone().with_layouts(&inputs, &[ptxc_core::Layout::ChannelsLast]);
    let rows_innermost = Arc::new(rows_innermost.unwrap());
    let stages = |compute: &Arc<ComputeDef>| {
        let kernel = default_schedule(Arc::clone(compute), &target()).unwrap().lower();
        print_kernel(&kernel).contains("%staged")
    };

    assert!(stages(&compute));
    assert!(!stages(&rows_innermost));
}
