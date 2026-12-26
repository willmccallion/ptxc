//! Staged tiles widened to the float type their 4- or 8-bit integers are read
//! in: which inputs widen, the schedules `widen` rejects, and that it never
//! changes a result.

use crate::cache::{a, b, matmul};
use crate::compute_build::{binary, load, shape};
use crate::interp::{floats, run_default, target};
use crate::local::held;
use crate::lower::lower;
use crate::schedule_support::open;
use ptxc_core::float::{F8E5M2, Overflow};
use ptxc_core::{ByteDType, ByteSize, DType, Dim, HostTensor, Idx};
use ptxc_loop::{
    BinaryOp, ComputeBuilder, ComputeDef, ComputeName, ExprId, Open, Primitive, ReduceOp, Scalar,
    Schedule, ScheduleError, SplitFactor, StageCount, TensorExpr, TensorName, TensorParamId,
    ThreadAxis, TileOrder, VarName, parse_trace, print_kernel, print_schedule, print_trace, run,
};
use ptxc_target::{MmaInstruction, MmaShape};
use ptxc_testkit::tensorized::{
    Layout, ONE_TILE, Operands, exact_inputs, stored_product, tensorized,
};
use std::sync::Arc;

pub(crate) fn cast(to: DType, value: TensorExpr) -> TensorExpr {
    TensorExpr::Cast { to, overflow: Overflow::Saturate, value: Box::new(value) }
}

/// `out[i]` over 8 elements: what `body` reads at `i` from `x`, of `dtype`.
pub(crate) fn reading(
    dtype: DType,
    body: impl FnOnce(&mut ComputeBuilder, TensorParamId, ExprId) -> TensorExpr,
) -> ComputeDef {
    let mut compute = ComputeBuilder::new(ComputeName::new("reading"));
    let x = compute.input(TensorName::new("x"), dtype, shape(&[8]));
    let (_, i) = compute.spatial(VarName::new("i"), Dim::new(8));
    let value = body(&mut compute, x, i);
    compute.output(TensorName::new("out"), value);
    compute.finish().unwrap()
}

/// `x[i]` cast to each of `casts`, and added in f32.
fn cast_reads(dtype: DType, casts: [DType; 2]) -> ComputeDef {
    reading(dtype, |_, x, i| {
        let [first, second] = casts.map(|to| cast(DType::F32, cast(to, load(x, &[i]))));
        binary(BinaryOp::Add, first, second)
    })
}

/// `out[i, j] = sum over k of a[i, k] * b[k, j]` in f32 of `i8` operands.
fn byte_matmul([rows, columns, depth]: [u64; 3]) -> Arc<ComputeDef> {
    let mut compute = ComputeBuilder::new(ComputeName::new("matmul"));
    let left = compute.input(TensorName::new("a"), DType::I8, shape(&[rows, depth]));
    let right = compute.input(TensorName::new("b"), DType::I8, shape(&[depth, columns]));
    let (_, row) = compute.spatial(VarName::new("i"), Dim::new(rows));
    let (_, column) = compute.spatial(VarName::new("j"), Dim::new(columns));
    let (k_axis, k) = compute.reduce_axis(VarName::new("k"), Dim::new(depth));
    let [left, right] = [(left, [row, k]), (right, [k, column])]
        .map(|(tensor, index)| cast(DType::F32, load(tensor, &index)));
    let body = Box::new(binary(BinaryOp::Mul, left, right));
    let sum = TensorExpr::Reduce { op: ReduceOp::Sum, axes: vec![k_axis], body };
    compute.output(TensorName::new("out"), sum);
    Arc::new(compute.finish().unwrap())
}

fn agrees_with_default(compute: &Arc<ComputeDef>, schedule: Schedule<Open>) {
    let inputs = exact_inputs(compute);
    let expected = run_default(compute, &inputs).unwrap();
    let actual = run(&lower(schedule), &inputs).unwrap();
    assert_eq!(floats(&actual[0]), floats(&expected[0]));
}

fn bf16_instruction() -> MmaInstruction {
    let shape = MmaShape { m: Dim::new(16), n: Dim::new(8), k: Dim::new(16) };
    target().mma_instruction(shape, DType::Bf16, DType::F32).unwrap()
}

/// The bf16 product over `extents` of `a`, stored in bf16, and `b`, stored
/// in `weights`, tensorized as `layout` with `b`'s tile not yet widened.
fn integer_weights(
    weights: DType,
    extents: [u64; 3],
    layout: Layout,
) -> (Arc<ComputeDef>, Schedule<Open>) {
    let operands = Operands::matmul(extents, TileOrder::Transposed);
    let stored = [DType::Bf16, weights];
    let compute = stored_product(bf16_instruction(), stored, extents, operands);
    let schedule = tensorized(&compute, layout, bf16_instruction());
    (compute, schedule)
}

/// `integer_weights` with `b`'s tile widened and its steps pipelined over
/// `stages`.
fn pipelined_weights(
    weights: DType,
    extents: [u64; 3],
    layout: Layout,
    stages: u32,
) -> (Arc<ComputeDef>, Schedule<Open>) {
    let (compute, mut schedule) = integer_weights(weights, extents, layout);
    schedule.apply(Primitive::Widen { tensor: b() }).unwrap();
    let steps = schedule.loops().caches()[0].at;
    let stages = StageCount::new(stages).unwrap();
    schedule.apply(Primitive::Pipeline { loop_: steps, stages }).unwrap();
    (compute, schedule)
}

#[test]
fn small_integers_every_read_casts_to_one_float_type_widen_to_it() {
    let read_twice = |stored, to| cast_reads(stored, [to, to]).widened_dtype(a());
    let widened = [DType::F16, DType::Bf16, DType::F32]
        .map(|to| [DType::I4, DType::I8, DType::U8].map(|x| read_twice(x, to)));

    let expected = [DType::F16, DType::Bf16, DType::F32].map(|to| [Some(to); 3]);
    assert_eq!(widened, expected);
}

#[test]
fn an_input_read_in_two_types_as_it_is_or_wider_than_a_byte_does_not_widen() {
    let two_types = cast_reads(DType::I8, [DType::Bf16, DType::F16]);
    let as_it_is = reading(DType::I8, |_, x, i| load(x, &[i]));
    let once_as_it_is = reading(DType::I8, |_, x, i| {
        let doubled = binary(BinaryOp::Add, load(x, &[i]), load(x, &[i]));
        binary(BinaryOp::Add, cast(DType::Bf16, load(x, &[i])), cast(DType::Bf16, doubled))
    });
    let as_an_integer = reading(DType::I8, |_, x, i| cast(DType::I32, load(x, &[i])));
    let of_words = cast_reads(DType::I32, [DType::F32, DType::F32]);

    for compute in [two_types, as_it_is, once_as_it_is, as_an_integer, of_words] {
        assert_eq!(compute.widened_dtype(a()), None, "{compute:?}");
    }
    assert_eq!(cast_reads(DType::I8, [DType::F32, DType::F32]).widened_dtype(b()), None);
}

#[test]
fn only_a_staged_tile_of_bytes_read_as_floats_widens_and_only_once() {
    let compute = byte_matmul([16, 16, 8]);
    let (mut unstaged, _) = open(&compute);
    let mut staged = held(&compute, 4);
    let mut integers = held(&matmul([16, 16, 8]), 4);

    let not_staged = unstaged.apply(Primitive::Widen { tensor: a() });
    let unknown = staged.apply(Primitive::Widen { tensor: TensorParamId::new(5) });
    let of_integers = integers.apply(Primitive::Widen { tensor: a() });
    staged.apply(Primitive::Widen { tensor: a() }).unwrap();
    let again = staged.apply(Primitive::Widen { tensor: a() });

    let name = || TensorName::new("a");
    assert_eq!(not_staged, Err(ScheduleError::WidenUnstaged(name())));
    assert_eq!(unknown, Err(ScheduleError::UnknownTensor(TensorParamId::new(5))));
    assert_eq!(of_integers, Err(ScheduleError::WidenRead(name())));
    assert_eq!(again, Err(ScheduleError::AlreadyWidened(name())));
}

#[test]
fn a_widened_tile_takes_the_bytes_of_the_type_it_holds() {
    // A 4 deep step of 16 rows of `a` and of 16 columns of `b`.
    let mut schedule = held(&byte_matmul([16, 16, 8]), 4);
    let as_stored = schedule.staged_bytes().unwrap();

    schedule.apply(Primitive::Widen { tensor: b() }).unwrap();

    assert_eq!(as_stored, ByteSize::new(2 * 16 * 4));
    assert_eq!(schedule.staged_bytes().unwrap(), ByteSize::new(16 * 4 + 16 * 4 * 4));
    assert_eq!(
        [a(), b()].map(|x| schedule.staged_dtype(x).map(ByteDType::get)),
        [Some(DType::I8), Some(DType::F32)]
    );
    assert_eq!(lower(schedule).smem().get(), 16 * 4 + 16 * 4 * 4);
}

#[test]
fn a_widened_schedule_prints_its_step_and_reads_back_from_its_trace() {
    let compute = byte_matmul([16, 16, 8]);
    let mut schedule = held(&compute, 4);
    schedule.apply(Primitive::Widen { tensor: b() }).unwrap();

    let read = parse_trace(compute, &print_trace(&schedule)).unwrap();

    assert_eq!(read.trace(), schedule.trace());
    assert!(print_schedule(&schedule).contains("widen b"), "{}", print_schedule(&schedule));
}

#[test]
fn widened_tiles_held_in_registers_keep_an_overhanging_product() {
    let compute = byte_matmul([37, 45, 70]);
    let mut schedule = held(&compute, 8);
    schedule.apply(Primitive::Widen { tensor: a() }).unwrap();
    schedule.apply(Primitive::Widen { tensor: b() }).unwrap();

    let kernel = print_kernel(&lower(schedule.clone()));

    for tile in ["%a_tile: f32", "%b_tile: f32", "%a_local: f32", "%b_local: f32"] {
        assert!(kernel.contains(tile), "{tile} in {kernel}");
    }
    let casts: Vec<&str> = kernel.lines().filter(|line| line.contains("cast<")).collect();
    assert!(casts.iter().all(|line| line.contains("_tile[")), "{casts:?}");
    agrees_with_default(&compute, schedule);
}

#[test]
fn bf16_rows_by_widened_byte_columns_multiply_on_tensor_cores() {
    for extents in [[32, 16, 32], [40, 21, 35]] {
        let layout = Layout { tiles: [2, 2], warps: 2, ..ONE_TILE };
        let (compute, mut schedule) = integer_weights(DType::I8, extents, layout);
        schedule.apply(Primitive::Widen { tensor: b() }).unwrap();

        let kernel = schedule.clone().validate(&target()).unwrap().lower();

        assert!(kernel.multiplies_on_tensor_cores());
        agrees_with_default(&compute, schedule);
    }
}

#[test]
fn a_thread_widens_a_run_of_eight_bytes_where_the_rows_of_weights_hold_whole_ones() {
    // `b`'s rows run along the depth: 40 holds runs of 8, and overhangs the
    // third 16-deep step; 36 holds none of 8 but of 4, and 35 neither.
    let runs = [40, 36, 35].map(|depth| {
        let (compute, mut schedule) = integer_weights(DType::I8, [32, 16, depth], ONE_TILE);
        schedule.apply(Primitive::Widen { tensor: b() }).unwrap();
        let kernel = print_kernel(&lower(schedule.clone()));
        agrees_with_default(&compute, schedule);
        vectorized_loop(&kernel, "b_run")
    });

    assert_eq!(runs, [Some(8), Some(4), None]);
}

#[test]
fn a_thread_unpacks_eight_4_bit_weights_from_the_four_bytes_it_loads() {
    // Four weights would load as two bytes, less than a register.
    let runs = [40, 36, 35].map(|depth| {
        let (compute, mut schedule) = integer_weights(DType::I4, [32, 16, depth], ONE_TILE);
        schedule.apply(Primitive::Widen { tensor: b() }).unwrap();
        let kernel = print_kernel(&lower(schedule.clone()));
        agrees_with_default(&compute, schedule);
        assert!(kernel.contains("%b_tile: bf16"), "{kernel}");
        vectorized_loop(&kernel, "b_run")
    });

    assert_eq!(runs, [Some(4), None, None]);
}

#[test]
fn a_pipelined_step_multiplies_between_loading_a_later_steps_bytes_and_storing_them() {
    let (compute, schedule) = pipelined_weights(DType::I8, [32, 16, 96], ONE_TILE, 3);

    let kernel = print_kernel(&lower(schedule.clone()));

    let (_, step) = kernel.split_once("async wait 1").unwrap();
    let place = |text: &str| step.find(text).unwrap_or_else(|| panic!("{text} in {kernel}"));
    let [load, multiply, store] = ["= %b[", "= mma", "cast<bf16>"].map(place);
    assert!(load < multiply && multiply < store, "{kernel}");
    agrees_with_default(&compute, schedule);
}

#[test]
fn pipelined_widened_tiles_filled_in_several_rounds_keep_an_overhanging_product() {
    for weights in [DType::I4, DType::I8] {
        for stages in 2..=4 {
            // 4 tiles of columns are 64 runs of 8, 2 a thread of one warp.
            let layout = Layout { tiles: [1, 4], ..ONE_TILE };
            let (compute, schedule) = pipelined_weights(weights, [20, 45, 104], layout, stages);

            assert!(print_kernel(&lower(schedule.clone())).contains("for %b_fill in 2"));
            agrees_with_default(&compute, schedule);
        }
    }
}

#[test]
fn a_thread_widens_four_bytes_at_once_into_a_tile_of_f32() {
    let compute = byte_matmul([32, 32, 16]);
    let mut schedule = held(&compute, 8);
    schedule.apply(Primitive::Widen { tensor: b() }).unwrap();

    let kernel = print_kernel(&lower(schedule.clone()));

    // `b`'s rows run along its 32 columns, 16 of them a tile's.
    assert_eq!(vectorized_loop(&kernel, "b_run"), Some(4), "{kernel}");
    agrees_with_default(&compute, schedule);
}

/// The extent of the first vectorized loop over `var` in `kernel`.
fn vectorized_loop(kernel: &str, var: &str) -> Option<u64> {
    let loops = kernel.lines().map(str::trim).filter(|line| line.contains("vectorize"));
    let mut over_var = loops.filter(|line| line.starts_with(&format!("for %{var} in ")));
    over_var.next()?.split_whitespace().nth(3)?.parse().ok()
}

#[test]
fn a_tile_left_in_bytes_is_not_an_operand_of_a_bf16_instruction() {
    let (_, schedule) = integer_weights(DType::I8, [32, 16, 32], ONE_TILE);

    let rejected = schedule.validate(&target()).unwrap_err();

    assert_eq!(rejected, ScheduleError::TensorizeNotProduct);
}

/// `out[i] = sum over k of x[i + k - 1]` in f32, `x` an `i8[12]` padded with
/// `padding`: a 3-tap window sliding past both ends.
fn window(padding: i64) -> Arc<ComputeDef> {
    let mut compute = ComputeBuilder::new(ComputeName::new("window"));
    let x = compute.input(TensorName::new("x"), DType::I8, shape(&[12]));
    let (_, i) = compute.spatial(VarName::new("i"), Dim::new(12));
    let (k_axis, k) = compute.reduce_axis(VarName::new("k"), Dim::new(3));
    let minus_one = compute.exprs().constant(-1);
    let tap = compute.exprs().add(i, k);
    let index = vec![compute.exprs().add(tap, minus_one)];
    let padding = Some(Scalar::int(DType::I8, padding).unwrap());
    let body = Box::new(cast(DType::F32, TensorExpr::Load { tensor: x, index, padding }));
    let sum = TensorExpr::Reduce { op: ReduceOp::Sum, axes: vec![k_axis], body };
    compute.output(TensorName::new("out"), sum);
    Arc::new(compute.finish().unwrap())
}

#[test]
fn a_widened_tile_holds_its_loads_padding() {
    for padding in [0, 5] {
        let compute = window(padding);
        let (mut schedule, nest) = open(&compute);
        let i = schedule.split(nest[0], vec![SplitFactor::new(4).unwrap()]).unwrap();
        for (loop_, axis) in [(i[0], ThreadAxis::BlockX), (i[1], ThreadAxis::ThreadX)] {
            schedule.apply(Primitive::Bind { loop_, axis }).unwrap();
        }
        schedule.apply(Primitive::CacheRead { tensor: a(), at: nest[1] }).unwrap();
        schedule.apply(Primitive::Widen { tensor: a() }).unwrap();

        agrees_with_default(&compute, schedule);
    }
}

#[test]
fn a_staged_input_cast_to_its_own_type_is_still_cast() {
    // An E5M2 infinity saturates to the largest value it holds.
    let compute = Arc::new(reading(DType::F8E5M2, |_, x, i| {
        cast(DType::F32, cast(DType::F8E5M2, load(x, &[i])))
    }));
    let (mut schedule, nest) = open(&compute);
    schedule.apply(Primitive::CacheRead { tensor: a(), at: nest[0] }).unwrap();
    let infinities = vec![F8E5M2::from_bits(0b0111_1100); 8];
    let input = HostTensor::new(shape(&[8]), infinities.into()).unwrap();

    let actual = run(&lower(schedule), &[input]).unwrap();

    assert_eq!(floats(&actual[0]), [57344.0; 8]);
}
