//! Inputs held in registers with `cache_local` that are not staged in shared
//! memory: each thread's copy from the input itself, which holds what each
//! element is read as.

use crate::cache::{a, b, matmul, operands};
use crate::compute_build::{binary, load, shape};
use crate::interp::{floats, ints, run_default, tensor};
use crate::lower::lower;
use crate::schedule_support::open;
use crate::widened::{cast, reading};
use proptest::prelude::*;
use proptest::sample::select;
use ptxc_core::{DType, Dim};
use ptxc_loop::{
    BinaryOp, ComputeBuilder, ComputeDef, ComputeName, LoopId, Open, Primitive, Scalar, Schedule,
    ScheduleError, SplitFactor, TensorExpr, TensorName, ThreadAxis, TileOrder, VarName,
    print_kernel, run,
};
use ptxc_testkit::golden;
use ptxc_testkit::scaled_weights::{ScaledProduct, Scales};
use ptxc_testkit::tensorized::exact_inputs;
use std::sync::Arc;

/// The lanes a warp's threads sum a column's depth in.
const LANES: u64 = 32;

/// `out[i, j] = sum over k of a[i, k] * b[k, j]` for `compute`, a block for
/// each column, each lane of its warp reading `run` elements of the depth in
/// each step, unrolled around the rows; and the loop over the steps.
fn on_lanes(compute: &Arc<ComputeDef>, run: u64) -> (Schedule<Open>, LoopId) {
    let (mut schedule, nest) = open(compute);
    let factors = vec![SplitFactor::new(LANES).unwrap(), SplitFactor::new(run).unwrap()];
    let k = schedule.split(nest[2], factors).unwrap();
    let order = vec![nest[1], k[0], k[1], k[2], nest[0]];
    schedule.apply(Primitive::Reorder { order }).unwrap();
    for (loop_, axis) in [(nest[1], ThreadAxis::BlockX), (k[1], ThreadAxis::ThreadX)] {
        schedule.apply(Primitive::Bind { loop_, axis }).unwrap();
    }
    for loop_ in [k[2], nest[0]] {
        schedule.apply(Primitive::Unroll { loop_ }).unwrap();
    }
    (schedule, k[0])
}

/// `on_lanes` with `b` held at each step.
fn held(compute: &Arc<ComputeDef>, run: u64) -> Schedule<Open> {
    let (mut schedule, step) = on_lanes(compute, run);
    schedule.apply(Primitive::CacheLocal { tensor: b(), at: step }).unwrap();
    schedule
}

const INT4: ScaledProduct = ScaledProduct {
    float: DType::Bf16,
    weights: DType::I4,
    extents: [2, 3, 512],
    order: TileOrder::Transposed,
    scales: Scales::Blocks(32),
};

/// Whether `schedule` computes for `compute` what the serial one does.
fn is_exact(compute: &Arc<ComputeDef>, schedule: Schedule<Open>) -> bool {
    let inputs = exact_inputs(compute);
    let expected = run_default(compute, &inputs).unwrap();
    let actual = run(&lower(schedule), &inputs).unwrap();
    floats(&actual[0]) == floats(&expected[0])
}

#[test]
fn a_lane_loads_a_word_of_int4_weights_and_the_scale_they_share() {
    let compute = INT4.compute();

    let kernel = print_kernel(&lower(held(&compute, 8)));

    golden::check("lower/word_of_weights.txt", &kernel).unwrap();
    assert!(is_exact(&compute, held(&compute, 8)));
}

/// The elements of each vectorized load of `b` in the kernel of a product by
/// `weights` whose lanes hold `run` of them in each of two whole steps.
fn load_lengths(weights: DType, run: u64) -> Vec<String> {
    let extents = [2, 3, 2 * LANES * run];
    let compute = ScaledProduct { weights, extents, ..INT4 }.compute();
    let kernel = print_kernel(&lower(held(&compute, run)));
    let vectors = kernel.lines().filter(|line| line.trim_end().ends_with("vectorize {"));
    vectors.map(|line| line.split_whitespace().nth(3).unwrap().to_owned()).collect()
}

#[test]
fn a_run_is_the_longest_vector_a_lane_s_elements_fill() {
    // Buffers hold two int4 weights to an element.
    assert_eq!(load_lengths(DType::I4, 8), ["4"]);
    assert_eq!(load_lengths(DType::I4, 16), ["8"]);
    assert_eq!(load_lengths(DType::I4, 4), [""; 0]);
    assert_eq!(load_lengths(DType::I8, 4), ["4"]);
    assert_eq!(load_lengths(DType::I8, 16), ["16"]);
    assert_eq!(load_lengths(DType::I8, 12), ["4"]);
}

#[test]
fn an_input_whose_rows_hold_no_whole_runs_is_copied_one_element_at_a_time() {
    let compute = ScaledProduct { extents: [1, 3, 300], ..INT4 }.compute();

    let kernel = print_kernel(&lower(held(&compute, 8)));

    assert!(!kernel.contains("vectorize"), "{kernel}");
    assert!(is_exact(&compute, held(&compute, 8)));
}

#[test]
fn an_input_read_as_it_is_is_held_as_it_is() {
    let extents = [3, 5, 70];
    let compute = matmul(extents);
    let (mut schedule, step) = on_lanes(&compute, 4);
    for tensor in [a(), b()] {
        schedule.apply(Primitive::CacheLocal { tensor, at: step }).unwrap();
    }
    let inputs = operands(extents);

    let kernel = lower(schedule);
    let actual = run(&kernel, &inputs).unwrap();

    let expected = run_default(&compute, &inputs).unwrap();
    assert_eq!(ints(&actual[0]), ints(&expected[0]));
    let text = print_kernel(&kernel);
    assert!(text.contains("%a_local: i32["), "{text}");
}

/// The type registers hold `x` of `compute` in, which reads it over one axis,
/// after checking that holding it leaves the output as it was.
fn held_type(compute: ComputeDef) -> String {
    let compute = Arc::new(compute);
    let (mut schedule, nest) = open(&compute);
    let parts = schedule.split(nest[0], vec![SplitFactor::new(4).unwrap()]).unwrap();
    schedule.apply(Primitive::CacheLocal { tensor: a(), at: parts[0] }).unwrap();
    let kernel = print_kernel(&lower(schedule.clone()));
    assert!(is_exact(&compute, schedule), "{kernel}");

    let (_, declared) = kernel.split_once("%x_local: ").unwrap();
    declared.split('[').next().unwrap().to_owned()
}

#[test]
fn registers_hold_narrow_elements_cast_as_every_read_casts_them() {
    let held = [DType::I4, DType::I8, DType::U8, DType::F16, DType::Bf16, DType::I32]
        .map(|stored| held_type(reading(stored, |_, x, i| cast(DType::F32, load(x, &[i])))));

    assert_eq!(held, ["f32", "f32", "f32", "f32", "f32", "i32"]);
}

#[test]
fn registers_hold_the_type_reads_share_where_only_some_widen_it() {
    let read_both_ways = |stored| {
        reading(stored, |_, x, i| {
            let element = || match stored {
                DType::Bf16 => load(x, &[i]),
                _ => cast(DType::Bf16, load(x, &[i])),
            };
            let doubled = binary(BinaryOp::Add, element(), element());
            binary(BinaryOp::Add, cast(DType::F32, element()), cast(DType::F32, doubled))
        })
    };

    let held = [DType::I8, DType::Bf16].map(|stored| held_type(read_both_ways(stored)));

    assert_eq!(held, ["bf16", "bf16"]);
}

/// `out[i] = x[i - offset]` over `i` in `[0, 12)`, `x` an `i32` tensor of
/// `length` padded with `padding`.
fn shift(length: u64, offset: i64, padding: i64) -> Arc<ComputeDef> {
    let mut compute = ComputeBuilder::new(ComputeName::new("shift"));
    let x = compute.input(TensorName::new("x"), DType::I32, shape(&[length]));
    let (_, i) = compute.spatial(VarName::new("i"), Dim::new(12));
    let shift = compute.exprs().constant(-offset);
    let index = vec![compute.exprs().add(i, shift)];
    let padding = Scalar::int(DType::I32, padding);
    compute.output(TensorName::new("out"), TensorExpr::Load { tensor: x, index, padding });
    Arc::new(compute.finish().unwrap())
}

/// Checks `shift` of `values` with registers holding 4 elements a step.
fn check_shift(values: &[i32], offset: i64, padding: i64) {
    let length = u64::try_from(values.len()).unwrap();
    let compute = shift(length, offset, padding);
    let (mut schedule, nest) = open(&compute);
    let parts = schedule.split(nest[0], vec![SplitFactor::new(4).unwrap()]).unwrap();
    schedule.apply(Primitive::CacheLocal { tensor: a(), at: parts[0] }).unwrap();

    let actual = run(&lower(schedule), &[tensor(&[length], values.to_vec())]).unwrap();

    let read = |i: i64| usize::try_from(i - offset).ok().and_then(|at| values.get(at));
    let shifted = (0..12).map(|i| read(i).map_or(padding, |&value| i64::from(value)));
    let case = format!("{values:?} shifted by {offset}, padded with {padding}");
    assert_eq!(ints(&actual[0]), shifted.collect::<Vec<_>>(), "{case}");
}

#[test]
fn registers_hold_a_load_s_padding_outside_its_input() {
    for values in [vec![1, 2, 3, 4], vec![]] {
        // At an offset of 4 each step's elements start aligned, as a run does.
        for offset in [1, 4] {
            for padding in [7, 0] {
                check_shift(&values, offset, padding);
            }
        }
    }
}

#[test]
fn an_input_read_at_two_places_is_not_held() {
    let mut compute = ComputeBuilder::new(ComputeName::new("symmetrized"));
    let x = compute.input(TensorName::new("x"), DType::F32, shape(&[4, 4]));
    let (_, i) = compute.spatial(VarName::new("i"), Dim::new(4));
    let (_, j) = compute.spatial(VarName::new("j"), Dim::new(4));
    let sum = binary(BinaryOp::Add, load(x, &[i, j]), load(x, &[j, i]));
    compute.output(TensorName::new("out"), sum);
    let (mut schedule, nest) = open(&Arc::new(compute.finish().unwrap()));

    let rejected = schedule.apply(Primitive::CacheLocal { tensor: a(), at: nest[0] });

    assert_eq!(rejected, Err(ScheduleError::CacheLoads(TensorName::new("x"))));
}

proptest! {
    #![proptest_config(crate::cases(64))]

    #[test]
    fn holding_weights_from_their_input_never_changes_a_product(
        weights in select(vec![DType::I4, DType::I8, DType::Bf16]),
        extents in [1_u64..=5, 1_u64..=9, 1_u64..=600],
        order in select(vec![TileOrder::Transposed, TileOrder::RowMajor]),
        scales in select(vec![Scales::Blocks(32), Scales::Blocks(5), Scales::Columns]),
        run in 1_u64..=16,
    ) {
        let compute = ScaledProduct { weights, extents, order, scales, ..INT4 }.compute();

        prop_assert!(is_exact(&compute, held(&compute, run)));
    }
}
