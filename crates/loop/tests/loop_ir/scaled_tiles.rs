//! Staged tiles that hold weights as they are read: each times the scale of
//! its block or its column, in the float type an `mma` multiplies.

use crate::cache::{a, b, stage, tiled};
use crate::compute_build::{binary, load, shape};
use crate::interp::{floats, run_default, target};
use crate::lower::lower;
use ptxc_core::float::Overflow;
use ptxc_core::{ByteDType, DType, Dim};
use ptxc_loop::{
    BinaryOp, ComputeBuilder, ComputeDef, ComputeName, ExprId, Open, Primitive, ReduceOp, Scalar,
    Schedule, ScheduleError, StageCount, TensorExpr, TensorName, TensorParamId, TileOrder, VarName,
    print_kernel, run,
};
use ptxc_target::{MmaInstruction, MmaShape};
use ptxc_testkit::tensorized::{Layout, ONE_TILE, exact_inputs, tensorized};
use std::sync::Arc;

/// Which weights share a scale.
#[derive(Clone, Copy, Debug)]
enum Scales {
    /// Each run of this many along the depth of a column.
    Blocks(u64),
    /// Each column.
    Columns,
}

fn cast(to: DType, value: TensorExpr) -> TensorExpr {
    TensorExpr::Cast { to, overflow: Overflow::Saturate, value: Box::new(value) }
}

/// `weight * scale` rounded to bf16, then widened, as a product reads it.
fn dequantized(weight: TensorExpr, scale: TensorExpr) -> TensorExpr {
    let product = binary(BinaryOp::Mul, cast(DType::F32, weight), cast(DType::F32, scale));
    cast(DType::F32, cast(DType::Bf16, product))
}

/// `out[i, j] = sum over k of a[i, k] * (b * s)`, `a` and `s` in bf16 and
/// `b` in `weights`, its depth innermost if `order` is transposed.
fn scaled_product(
    weights: DType,
    [rows, columns, depth]: [u64; 3],
    (order, scales): (TileOrder, Scales),
) -> Arc<ComputeDef> {
    let placed = |along_depth: u64| match order {
        TileOrder::RowMajor => [along_depth, columns],
        TileOrder::Transposed => [columns, along_depth],
    };
    let scale_dims = match scales {
        Scales::Blocks(block) => placed(depth.div_ceil(block)).to_vec(),
        Scales::Columns => vec![columns],
    };
    let mut compute = ComputeBuilder::new(ComputeName::new("product"));
    let x = compute.input(TensorName::new("a"), DType::Bf16, shape(&[rows, depth]));
    let w = compute.input(TensorName::new("b"), weights, shape(&placed(depth)));
    let s = compute.input(TensorName::new("s"), DType::Bf16, shape(&scale_dims));
    let (_, row) = compute.spatial(VarName::new("i"), Dim::new(rows));
    let (_, column) = compute.spatial(VarName::new("j"), Dim::new(columns));
    let (k_axis, k) = compute.reduce_axis(VarName::new("k"), Dim::new(depth));
    let at = |along_depth: ExprId| match order {
        TileOrder::RowMajor => [along_depth, column],
        TileOrder::Transposed => [column, along_depth],
    };
    let scale = match scales {
        Scales::Blocks(block) => {
            let block = compute.exprs().constant(i64::try_from(block).unwrap());
            let of_block = compute.exprs().floor_div(k, block);
            load(s, &at(of_block))
        }
        Scales::Columns => load(s, &[column]),
    };
    let left = cast(DType::F32, load(x, &[row, k]));
    let body = binary(BinaryOp::Mul, left, dequantized(load(w, &at(k)), scale));
    let sum = TensorExpr::Reduce { op: ReduceOp::Sum, axes: vec![k_axis], body: Box::new(body) };
    compute.output(TensorName::new("out"), sum);
    Arc::new(compute.finish().unwrap())
}

fn instruction() -> MmaInstruction {
    let shape = MmaShape { m: Dim::new(16), n: Dim::new(8), k: Dim::new(16) };
    target().mma_instruction(shape, DType::Bf16, DType::F32).unwrap()
}

/// `compute` tensorized as `layout`, the tile of its weights widened.
fn widened(compute: &Arc<ComputeDef>, layout: Layout) -> Schedule<Open> {
    let mut schedule = tensorized(compute, layout, instruction());
    schedule.apply(Primitive::Widen { tensor: b() }).unwrap();
    schedule
}

/// The kernel `schedule` lowers to, once it computes what the serial one
/// does.
fn checked_kernel(compute: &Arc<ComputeDef>, schedule: Schedule<Open>) -> String {
    let inputs = exact_inputs(compute);
    let expected = run_default(compute, &inputs).unwrap();
    let kernel = lower(schedule);
    let actual = run(&kernel, &inputs).unwrap();
    assert_eq!(floats(&actual[0]), floats(&expected[0]));
    assert!(kernel.multiplies_on_tensor_cores());
    print_kernel(&kernel)
}

/// The places a thread puts the scales of one round of runs in, as the size
/// of their registers in `kernel`.
fn scale_registers(kernel: &str) -> u64 {
    let registers = kernel.lines().find_map(|line| line.split_once("%s_run: bf16[")).unwrap();
    registers.1.split_once(']').unwrap().0.parse().unwrap()
}

#[test]
fn a_tile_holds_each_weight_times_its_blocks_scale() {
    let blocks = (TileOrder::Transposed, Scales::Blocks(32));
    let compute = scaled_product(DType::I4, [32, 16, 64], blocks);
    let schedule = widened(&compute, ONE_TILE);

    assert_eq!(schedule.staged_dtype(b()).map(ByteDType::get), Some(DType::Bf16));
    let kernel = checked_kernel(&compute, schedule);

    // The rest of the kernel reads the tile alone.
    let (_, product) = kernel.split_once("= mma").unwrap();
    assert!(!product.contains("%s["), "{kernel}");
    assert_eq!(kernel.matches("%s[").count(), 1, "{kernel}");
}

#[test]
fn a_run_of_weights_loads_one_scale_where_its_block_holds_whole_runs() {
    let registers = |weights, extents, scales| {
        let compute = scaled_product(weights, extents, scales);
        scale_registers(&checked_kernel(&compute, widened(&compute, ONE_TILE)))
    };
    let by_depth = |scales| (TileOrder::Transposed, scales);
    let extents = [32, 16, 40];

    assert_eq!(registers(DType::I4, extents, by_depth(Scales::Blocks(16))), 1);
    assert_eq!(registers(DType::I4, extents, by_depth(Scales::Columns)), 1);
    // A run of 8 weights lies over two blocks of 4.
    assert_eq!(registers(DType::I4, extents, by_depth(Scales::Blocks(4))), 8);
    // Its depth strided, a run goes along the columns, each of another block.
    let by_column = (TileOrder::RowMajor, Scales::Blocks(32));
    assert_eq!(registers(DType::I8, extents, by_column), 8);
    assert_eq!(registers(DType::I8, extents, (TileOrder::RowMajor, Scales::Columns)), 8);
}

#[test]
fn weights_and_scales_past_the_end_of_an_input_are_not_read() {
    // The interpreter refuses any read outside a tensor. A depth of 35
    // holds no run of 8 weights, so each is copied alone.
    for depth in [40, 35, 72] {
        for scales in [Scales::Blocks(16), Scales::Blocks(3), Scales::Columns] {
            for order in [TileOrder::Transposed, TileOrder::RowMajor] {
                let layout = Layout { tiles: [2, 2], warps: 2, ..ONE_TILE };
                let compute = scaled_product(DType::I4, [40, 21, depth], (order, scales));

                let _kernel = checked_kernel(&compute, widened(&compute, layout));
            }
        }
    }
}

#[test]
fn a_pipelined_step_loads_scales_with_the_weights_of_a_later_step() {
    for stages in 2..=4 {
        for scales in [Scales::Blocks(32), Scales::Blocks(4), Scales::Columns] {
            // 4 tiles of columns are 64 runs of 8, 2 a thread of one warp.
            let layout = Layout { tiles: [1, 4], ..ONE_TILE };
            let blocks = (TileOrder::Transposed, scales);
            let compute = scaled_product(DType::I4, [20, 45, 104], blocks);
            let mut schedule = widened(&compute, layout);
            let steps = schedule.loops().caches()[0].at;
            let stages = StageCount::new(stages).unwrap();
            schedule.apply(Primitive::Pipeline { loop_: steps, stages }).unwrap();

            let kernel = checked_kernel(&compute, schedule);

            let (_, step) = kernel.split_once("async wait").unwrap();
            let place = |text: &str| step.find(text).unwrap_or_else(|| panic!("{text}: {kernel}"));
            let [scale, multiply, store] = ["= %s[", "= mma", "cast<bf16>"].map(place);
            assert!(scale < multiply && multiply < store, "{kernel}");
        }
    }
}

#[test]
fn a_tile_held_scaled_is_not_scaled_again_as_cuda_cores_read_it() {
    let blocks = (TileOrder::Transposed, Scales::Blocks(16));
    let compute = scaled_product(DType::I4, [37, 21, 40], blocks);
    let (mut schedule, [steps, _]) = tiled(&compute, [8, 16]);
    stage(&mut schedule, b(), steps);
    schedule.apply(Primitive::Widen { tensor: b() }).unwrap();
    let inputs = exact_inputs(&compute);

    let kernel = lower(schedule);
    let actual = run(&kernel, &inputs).unwrap();

    let expected = run_default(&compute, &inputs).unwrap();
    assert_eq!(floats(&actual[0]), floats(&expected[0]), "{}", print_kernel(&kernel));
}

/// `a` in bf16 times `b` in `i8`, each weight less its column's `z` and then
/// times the scale of its block of 32.
fn shifted_product([rows, columns, depth]: [u64; 3]) -> Arc<ComputeDef> {
    let mut compute = ComputeBuilder::new(ComputeName::new("product"));
    let [lhs, weights, shifts, scales] = [
        ("a", DType::Bf16, vec![rows, depth]),
        ("b", DType::I8, vec![columns, depth]),
        ("z", DType::Bf16, vec![columns]),
        ("s", DType::Bf16, vec![columns, depth.div_ceil(32)]),
    ]
    .map(|(name, dtype, dims)| compute.input(TensorName::new(name), dtype, shape(&dims)));
    let (_, i) = compute.spatial(VarName::new("i"), Dim::new(rows));
    let (_, j) = compute.spatial(VarName::new("j"), Dim::new(columns));
    let (k_axis, k) = compute.reduce_axis(VarName::new("k"), Dim::new(depth));
    let block = compute.exprs().constant(32);
    let of_block = compute.exprs().floor_div(k, block);
    let shifted = binary(BinaryOp::Sub, bf16(load(weights, &[j, k])), load(shifts, &[j]));
    let weight = binary(BinaryOp::Mul, shifted, load(scales, &[j, of_block]));
    let f32 = |value| cast(DType::F32, value);
    let body = Box::new(binary(BinaryOp::Mul, f32(load(lhs, &[i, k])), f32(weight)));
    let sum = TensorExpr::Reduce { op: ReduceOp::Sum, axes: vec![k_axis], body };
    compute.output(TensorName::new("out"), sum);
    Arc::new(compute.finish().unwrap())
}

#[test]
fn a_tile_holds_each_weight_less_its_zero_point_and_then_scaled() {
    let compute = shifted_product([32, 16, 64]);

    let kernel = checked_kernel(&compute, widened(&compute, ONE_TILE));

    assert!(kernel.contains("%z_run"), "{kernel}");
    assert!(kernel.contains("%s_run"), "{kernel}");
}

/// The sum over `k`, for each `i`, of what `body` reads of 8-bit integers
/// `x[i, k]` and of `y[k]` and `z[i, k]`, in bf16.
fn reading(
    body: impl FnOnce(&mut ComputeBuilder, [TensorParamId; 3], [ExprId; 2]) -> TensorExpr,
) -> ComputeDef {
    let mut compute = ComputeBuilder::new(ComputeName::new("reading"));
    let tensors = [("x", DType::I8, vec![8, 8]), ("y", DType::Bf16, vec![8])]
        .map(|(name, dtype, dims)| compute.input(TensorName::new(name), dtype, shape(&dims)));
    let z = compute.input(TensorName::new("z"), DType::Bf16, shape(&[8, 8]));
    let (_, i) = compute.spatial(VarName::new("i"), Dim::new(8));
    let (k_axis, k) = compute.reduce_axis(VarName::new("k"), Dim::new(8));
    let body = Box::new(body(&mut compute, [tensors[0], tensors[1], z], [i, k]));
    let sum = TensorExpr::Reduce { op: ReduceOp::Sum, axes: vec![k_axis], body };
    compute.output(TensorName::new("out"), sum);
    compute.finish().unwrap()
}

fn bf16(value: TensorExpr) -> TensorExpr {
    cast(DType::Bf16, value)
}

/// What `x`'s tile may hold for each of its elements in `compute`.
fn held(compute: &ComputeDef) -> Option<TensorExpr> {
    compute.widened_read(a()).cloned()
}

#[test]
fn an_element_is_read_as_all_its_own_axes_place() {
    let scaled =
        |x, y, [i, k]: [ExprId; 2]| binary(BinaryOp::Mul, bf16(load(x, &[i, k])), load(y, &[k]));
    let by_axis = reading(|_, [x, y, _], at| scaled(x, y, at));
    let widened = reading(|_, [x, y, _], at| cast(DType::F32, scaled(x, y, at)));
    let shifted = reading(|_, [x, y, z], [i, k]| {
        let offset = binary(BinaryOp::Sub, bf16(load(x, &[i, k])), load(z, &[i, k]));
        binary(BinaryOp::Mul, offset, load(y, &[k]))
    });
    let body = |compute: &ComputeDef| {
        let TensorExpr::Reduce { body, .. } = &compute.outputs()[0].expr else { panic!("a sum") };
        body.as_ref().clone()
    };

    assert_eq!(held(&by_axis), Some(body(&by_axis)));
    assert_eq!(held(&widened), Some(body(&by_axis)));
    assert_eq!(held(&shifted), Some(body(&shifted)));
}

#[test]
fn an_element_is_not_read_as_what_other_axes_or_no_zeros_give() {
    let element = |x, [i, k]: [ExprId; 2]| bf16(load(x, &[i, k]));
    let half = |float| TensorExpr::Const(Scalar::float(DType::Bf16, float).unwrap());
    let by_sum = reading(|compute, [x, y, _], [i, k]| {
        // `i + k` places `x`'s element, so no axis of it alone does `y`'s.
        let zero = compute.exprs().constant(0);
        let seven = compute.exprs().constant(7);
        let sum = compute.exprs().add(i, k);
        let clamped = compute.exprs().min(sum, seven);
        let read = bf16(load(x, &[zero, clamped]));
        binary(BinaryOp::Mul, read, load(y, &[k]))
    });
    let plus_half = reading(|_, [x, ..], at| binary(BinaryOp::Add, element(x, at), half(0.5)));
    let less_half = reading(|_, [x, ..], at| binary(BinaryOp::Sub, half(0.5), element(x, at)));
    let over =
        reading(|_, [x, y, _], [i, k]| binary(BinaryOp::Div, element(x, [i, k]), load(y, &[k])));
    let by_half = reading(|_, [x, ..], at| binary(BinaryOp::Mul, half(0.5), element(x, at)));
    let plus_zero = reading(|_, [x, ..], at| binary(BinaryOp::Add, element(x, at), half(0.0)));

    for compute in [&by_sum, &plus_half, &less_half, &over] {
        let read = held(compute);
        assert!(matches!(read, Some(TensorExpr::Cast { .. })), "{read:?}");
    }
    for compute in [&by_half, &plus_zero] {
        assert!(matches!(held(compute), Some(TensorExpr::Binary(..))));
    }
}

#[test]
fn an_element_is_read_with_a_constant_it_adds_only_where_that_is_0() {
    let is_read_with = |constant: Scalar| {
        let compute = reading(|_, [x, ..], [i, k]| {
            binary(BinaryOp::Add, bf16(load(x, &[i, k])), bf16(TensorExpr::Const(constant)))
        });
        matches!(held(&compute), Some(TensorExpr::Binary(..)))
    };

    let [zero, one] = [0, 1].map(|value| Scalar::int(DType::I32, value).unwrap());
    let [no, yes] = [false, true].map(Scalar::bool);
    assert_eq!([zero, one].map(is_read_with), [true, false]);
    assert_eq!([no, yes].map(is_read_with), [true, false]);
}

#[test]
fn a_padded_element_is_read_without_what_it_is_multiplied_by() {
    let padded = |[own, beside]: [Option<Scalar>; 2]| {
        reading(|_, [x, y, _], [i, k]| {
            let read = |tensor, index: &[ExprId], padding| TensorExpr::Load {
                tensor,
                index: index.to_vec(),
                padding,
            };
            binary(BinaryOp::Mul, bf16(read(x, &[i, k], own)), read(y, &[k], beside))
        })
    };
    let zero = Scalar::zero;

    for paddings in [[Some(zero(DType::I8)), None], [None, Some(zero(DType::Bf16))]] {
        let read = held(&padded(paddings));
        assert!(matches!(read, Some(TensorExpr::Cast { .. })), "{read:?}");
    }
}

#[test]
fn a_tile_of_scaled_weights_not_widened_is_no_operand_of_an_mma() {
    let blocks = (TileOrder::Transposed, Scales::Blocks(32));
    let compute = scaled_product(DType::I4, [32, 16, 64], blocks);

    let rejected = tensorized(&compute, ONE_TILE, instruction()).validate(&target()).unwrap_err();

    assert_eq!(rejected, ScheduleError::TensorizeNotProduct);
}
