//! Hand-built kernels covering what codegen selects: arithmetic and every
//! math program on awkward values, casts, integer edge cases, reductions
//! through shared memory, and unrolled loops.

use crate::device::{
    check_against_interpreter, lowered, match_interpreter, match_interpreter_exactly, pipelined,
    run_on_device,
};
use ptxc_core::convert::{f64_to_f32, int_to_f32};
use ptxc_core::float::{F16, Overflow};
use ptxc_core::{DType, Dim, HostTensor, I4, Shape, TensorData};
use ptxc_loop::{
    ArgKind, BinaryOp, ComputeBuilder, ComputeDef, ComputeName, Primitive, ReduceOp, RowPadding,
    Schedule, SplitFactor, StageCount, TensorExpr, TensorName, ThreadAxis, TieBreak, UnaryOp,
    VarName, print_kernel,
};
use ptxc_target::{SmVersion, preset};
use ptxc_testkit::row_reductions::{Rows, rows, warp_rows};
use ptxc_testkit::softmax_sum::{
    Attention, AttentionInputs, Keys, at_key_steps, attention, flash, keyed_attention,
    typed_attention,
};
use std::sync::Arc;

fn shape(dims: &[u64]) -> Shape {
    Shape::new(dims.iter().copied().map(Dim::new).collect()).unwrap()
}

/// `y[i] = expr(x0[i], x1[i], ...)` over `length` elements.
fn elementwise(
    inputs: &[DType],
    length: u64,
    expr: impl FnOnce(&[TensorExpr]) -> TensorExpr,
) -> ComputeDef {
    let mut compute = ComputeBuilder::new(ComputeName::new("elementwise"));
    let tensors: Vec<_> = inputs
        .iter()
        .enumerate()
        .map(|(n, &dtype)| compute.input(TensorName::new(format!("x{n}")), dtype, shape(&[length])))
        .collect();
    let (_, i) = compute.spatial(VarName::new("i"), Dim::new(length));
    let loads: Vec<TensorExpr> =
        tensors.into_iter().map(|tensor| TensorExpr::load(tensor, vec![i])).collect();
    compute.output(TensorName::new("y"), expr(&loads));
    compute.finish().unwrap()
}

fn vector(data: impl Into<TensorData>) -> HostTensor {
    HostTensor::vector(data.into())
}

/// Special values, then a spread of bit patterns over every exponent.
fn awkward_floats(count: u32) -> Vec<f32> {
    let specials = [
        0.0,
        -0.0,
        1.0,
        -1.0,
        0.5,
        f32::from_bits(1),
        f32::MIN_POSITIVE,
        f32::MAX,
        -f32::MAX,
        f32::INFINITY,
        f32::NEG_INFINITY,
        f32::NAN,
        88.722_84,
        -103.972_09,
        std::f32::consts::PI,
        1e30,
        -3.575_242e35,
    ];
    let spread = (0..count).map(|n| f32::from_bits(n.wrapping_mul(0x9E37_79B9)));
    specials.into_iter().chain(spread).collect()
}

fn unary(op: UnaryOp, x: &TensorExpr) -> TensorExpr {
    TensorExpr::Unary(op, Box::new(x.clone()))
}

fn binary(op: BinaryOp, x: &TensorExpr, y: &TensorExpr) -> TensorExpr {
    TensorExpr::Binary(op, Box::new(x.clone()), Box::new(y.clone()))
}

fn cast(to: DType, overflow: Overflow, x: &TensorExpr) -> TensorExpr {
    TensorExpr::Cast { to, overflow, value: Box::new(x.clone()) }
}

#[test]
fn an_f32_add_matches_over_a_partial_last_block() {
    let a: Vec<f32> = (0..1000_u16).map(f32::from).collect();
    let b: Vec<f32> = a.iter().map(|x| 0.5 - x * 2.0).collect();
    let compute =
        elementwise(&[DType::F32, DType::F32], 1000, |x| binary(BinaryOp::Add, &x[0], &x[1]));

    check_against_interpreter(compute, &[vector(a), vector(b)]);
}

#[test]
fn every_unary_math_program_matches_bit_for_bit() {
    let values = awkward_floats(4096);
    let length = u64::try_from(values.len()).unwrap();
    let ops = [
        UnaryOp::Exp,
        UnaryOp::Expm1,
        UnaryOp::Log,
        UnaryOp::Log1p,
        UnaryOp::Tanh,
        UnaryOp::Erf,
        UnaryOp::Sin,
        UnaryOp::Cos,
        UnaryOp::Sqrt,
        UnaryOp::Reciprocal,
        UnaryOp::Round,
        UnaryOp::Sign,
    ];
    for op in ops {
        let compute = elementwise(&[DType::F32], length, |x| unary(op, &x[0]));
        check_against_interpreter(compute, &[vector(values.clone())]);
    }
}

#[test]
fn the_fast_exponential_is_within_its_bound_of_e_to_the_x() {
    // From -88 to 88 in steps of 1/64, through every binade's scale, and
    // the ends where `e^x` overflows and underflows f32.
    let mut values: Vec<f32> = (-88 * 64..=88 * 64).map(|k| int_to_f32(k) / 64.0).collect();
    values.extend([f32::NEG_INFINITY, -200.0, 0.0, -0.0, f32::NAN]);
    let length = u64::try_from(values.len()).unwrap();
    let compute = elementwise(&[DType::F32], length, |x| unary(UnaryOp::FastExp, &x[0]));

    let outputs = run_on_device(&lowered(compute), &[vector(values.clone())]);

    let TensorData::F32(actual) = outputs[0].data() else { panic!("{outputs:?}") };
    for (&x, &actual) in values.iter().zip(actual) {
        let rounded = f64_to_f32(f64::from(x).exp());
        let exact = f64::from(rounded);
        let error = (f64::from(actual) - exact).abs();
        let within = if exact.is_nan() {
            actual.is_nan()
        } else if rounded == 0.0 || rounded.is_infinite() {
            actual.to_bits() == rounded.to_bits()
        } else {
            error <= exact * 2f64.powi(-17)
        };
        assert!(within, "fast_exp({x}) = {actual}, e^x = {exact}");
    }
}

#[test]
fn pow_and_remainder_match_bit_for_bit() {
    let x = awkward_floats(2048);
    let y: Vec<f32> = x.iter().rev().map(|v| v * 0.001 - 3.0).collect();
    let length = u64::try_from(x.len()).unwrap();
    for op in [BinaryOp::Pow, BinaryOp::TruncatedRem] {
        let compute = elementwise(&[DType::F32, DType::F32], length, |v| binary(op, &v[0], &v[1]));
        check_against_interpreter(compute, &[vector(x.clone()), vector(y.clone())]);
    }
}

#[test]
fn casts_from_f32_saturate_round_and_extend_as_the_interpreter_does() {
    let values = awkward_floats(1024);
    let length = u64::try_from(values.len()).unwrap();
    let targets =
        [DType::I8, DType::U8, DType::I32, DType::I64, DType::Bool, DType::F16, DType::Bf16];
    for to in targets {
        let compute = elementwise(&[DType::F32], length, |x| cast(to, Overflow::NonFinite, &x[0]));
        check_against_interpreter(compute, &[vector(values.clone())]);
    }
    for to in [DType::F8E4M3Fn, DType::F8E5M2] {
        for overflow in [Overflow::Saturate, Overflow::NonFinite] {
            let compute = elementwise(&[DType::F32], length, |x| cast(to, overflow, &x[0]));
            check_against_interpreter(compute, &[vector(values.clone())]);
        }
    }
}

/// An i8 result held in a 32-bit register feeds an add, so its sign
/// extension shows.
#[test]
fn a_cast_to_i8_feeds_arithmetic_sign_extended() {
    let values = vec![-200.0_f32, -128.5, -1.5, 0.0, 127.9, 300.0];
    let length = u64::try_from(values.len()).unwrap();
    let compute = elementwise(&[DType::F32], length, |x| {
        let narrow = cast(DType::I8, Overflow::NonFinite, &x[0]);
        cast(DType::I32, Overflow::NonFinite, &narrow)
    });

    check_against_interpreter(compute, &[vector(values)]);
}

#[test]
fn integer_division_overflow_and_pow_match() {
    let a = vec![i32::MIN, i32::MIN, 7, -7, 2, -1, 0, 3];
    let b = vec![-1, 1, -2, 2, 31, -3, -1, -2];
    let compute = |op| elementwise(&[DType::I32, DType::I32], 8, |x| binary(op, &x[0], &x[1]));
    for op in [BinaryOp::Div, BinaryOp::TruncatedRem, BinaryOp::FlooredRem, BinaryOp::Pow] {
        check_against_interpreter(compute(op), &[vector(a.clone()), vector(b.clone())]);
    }
    let wide = vec![3_i64, -2, i64::MIN, 0, 1];
    let powers = vec![40_i64, 63, 2, -5, -9];
    let compute =
        elementwise(&[DType::I64, DType::I64], 5, |x| binary(BinaryOp::Pow, &x[0], &x[1]));
    check_against_interpreter(compute, &[vector(wide), vector(powers)]);
}

#[test]
fn an_integer_cast_to_bf16_rounds_once() {
    let values = vec![(1_i64 << 24) + (1 << 15) + 1, -(1 << 40) - 3, i64::MAX, 7];
    let compute = elementwise(&[DType::I64], 4, |x| cast(DType::Bf16, Overflow::NonFinite, &x[0]));

    check_against_interpreter(compute, &[vector(values)]);
}

/// Every `i8` and `u8`, stored in the type it is cast to and widened from it.
#[test]
fn every_8_bit_integer_casts_to_each_narrow_float_as_the_interpreter_casts_it() {
    let bytes = [
        (DType::I8, vector((i8::MIN..=i8::MAX).collect::<Vec<_>>())),
        (DType::U8, vector((u8::MIN..=u8::MAX).collect::<Vec<_>>())),
    ];
    for (from, values) in bytes {
        for to in [DType::F16, DType::Bf16, DType::F8E4M3Fn, DType::F8E5M2] {
            for overflow in [Overflow::Saturate, Overflow::NonFinite] {
                let stored = elementwise(&[from], 256, |x| cast(to, overflow, &x[0]));
                let widened = elementwise(&[from], 256, |x| {
                    cast(DType::F32, Overflow::NonFinite, &cast(to, overflow, &x[0]))
                });
                check_against_interpreter(stored, std::slice::from_ref(&values));
                check_against_interpreter(widened, std::slice::from_ref(&values));
            }
        }
    }
}

/// Every `i4` in each half of a byte: the 16 values from an even position,
/// one more, then the 16 from an odd one, so the last byte holds one alone.
#[test]
fn every_4_bit_integer_reads_from_either_half_as_the_interpreter_reads_it() {
    let every: Vec<I4> = (0..33_i8).map(|n| I4::new(n % 17 % 16 - 8).unwrap()).collect();
    for to in [DType::I8, DType::I32, DType::I64, DType::F32, DType::Bf16] {
        let compute = elementwise(&[DType::I4], 33, |x| cast(to, Overflow::Saturate, &x[0]));

        check_against_interpreter(compute, &[vector(every.clone())]);
    }
}

#[test]
fn an_f16_add_rounds_to_half_precision() {
    let a: Vec<F16> = (0..300_u16).map(|n| F16::from_f32(f32::from(n) * 0.37)).collect();
    let b: Vec<F16> =
        (0..300_u16).map(|n| F16::from_f32(f32::from(n).mul_add(-3.1, 1000.0))).collect();
    let compute =
        elementwise(&[DType::F16, DType::F16], 300, |x| binary(BinaryOp::Add, &x[0], &x[1]));

    check_against_interpreter(compute, &[vector(a), vector(b)]);
}

#[test]
fn a_row_sum_and_argmax_reduce_through_shared_memory() {
    let values: Vec<f32> = (0..900_u16).map(|n| (f32::from(n) * 0.731).sin()).collect();
    let sum = rows(DType::F32, |axis, body| TensorExpr::Reduce {
        op: ReduceOp::Sum,
        axes: vec![axis],
        body: Box::new(body),
    });
    check_against_interpreter(
        sum,
        &[HostTensor::new(shape(&[3, 300]), values.clone().into()).unwrap()],
    );

    let halves: Vec<F16> = values.iter().map(|&v| F16::from_f32(v)).collect();
    let argmax = rows(DType::F16, |axis, body| TensorExpr::ArgReduce {
        kind: ArgKind::Max,
        tie: TieBreak::First,
        axis,
        body: Box::new(body),
    });
    check_against_interpreter(argmax, &[HostTensor::new(shape(&[3, 300]), halves.into()).unwrap()]);
}

#[test]
fn row_reductions_shared_by_a_warp_combine_by_shuffles_bit_for_bit() {
    let values: Vec<f32> = (0..900_u16).map(|n| (f32::from(n) * 0.731).sin()).collect();
    let input = |data: TensorData| HostTensor::new(shape(&[3, 300]), data).unwrap();
    let reduce =
        |op| move |axis, body| TensorExpr::Reduce { op, axes: vec![axis], body: Box::new(body) };
    let argmax = |axis, body| TensorExpr::ArgReduce {
        kind: ArgKind::Max,
        tie: TieBreak::Last,
        axis,
        body: Box::new(body),
    };
    let halves: Vec<F16> = values.iter().map(|&v| F16::from_f32(v)).collect();
    let bytes: Vec<i8> =
        (0..900_i32).map(|n| i8::try_from((n * 37) % 256 - 128).unwrap()).collect();
    let wide: Vec<i64> = (0..900_i64).map(|n| (n * 7_919) << 33).collect();
    let cases = [
        (rows(DType::F32, reduce(ReduceOp::Sum)), input(values.into())),
        (rows(DType::F16, argmax), input(halves.into())),
        (rows(DType::I8, reduce(ReduceOp::Max)), input(bytes.into())),
        (rows(DType::I64, reduce(ReduceOp::Sum)), input(wide.into())),
    ];

    for (compute, data) in cases {
        for rows in [Rows::OverBlocks, Rows::InsideReduction] {
            let kernel = warp_rows(compute.clone(), rows);
            assert_eq!(kernel.smem().get(), 0);
            let _outputs = match_interpreter(&kernel, std::slice::from_ref(&data), "").unwrap();
        }
    }
}

/// `out[i, j] = sum over k of a[i, k] * b[j, k]`, f32: a product whose right
/// operand is stored depth innermost.
fn transposed_product([rows, columns, depth]: [u64; 3]) -> ComputeDef {
    let mut compute = ComputeBuilder::new(ComputeName::new("nt"));
    let lhs = compute.input(TensorName::new("a"), DType::F32, shape(&[rows, depth]));
    let rhs = compute.input(TensorName::new("b"), DType::F32, shape(&[columns, depth]));
    let (_, row) = compute.spatial(VarName::new("i"), Dim::new(rows));
    let (_, column) = compute.spatial(VarName::new("j"), Dim::new(columns));
    let (axis, k) = compute.reduce_axis(VarName::new("k"), Dim::new(depth));
    let product = binary(
        BinaryOp::Mul,
        &TensorExpr::load(lhs, vec![row, k]),
        &TensorExpr::load(rhs, vec![column, k]),
    );
    let sum = TensorExpr::Reduce { op: ReduceOp::Sum, axes: vec![axis], body: Box::new(product) };
    compute.output(TensorName::new("out"), sum);
    compute.finish().unwrap()
}

/// Transposed products of 1 and 4 rows take the warp rule by default, a
/// warp per column; uneven columns and depth leave guards on both.
#[test]
fn transposed_products_of_few_rows_on_a_warp_per_column_match_bit_for_bit() {
    for [rows, columns, depth] in [[1, 70, 300], [4, 13, 97]] {
        let values = |count: u64, seed: f32| -> Vec<f32> {
            (0..u16::try_from(count).unwrap())
                .map(|n| f32::from(n).mul_add(0.731, seed).sin())
                .collect()
        };
        let inputs = [
            HostTensor::new(shape(&[rows, depth]), values(rows * depth, 1.0).into()).unwrap(),
            HostTensor::new(shape(&[columns, depth]), values(columns * depth, 2.0).into()).unwrap(),
        ];
        let kernel = lowered(transposed_product([rows, columns, depth]));

        assert_eq!(kernel.smem().get(), 0, "{rows} rows");
        let _outputs = match_interpreter(&kernel, &inputs, &format!("{rows} rows")).unwrap();
    }
}

/// A row maximum of `i8`s, each thread's partial maximum held in a byte of
/// a register, which must read back sign-extended for negatives to compare
/// below positives.
#[test]
fn a_softmax_sum_matches_bit_for_bit_with_hidden_keys() {
    let extents = Attention { rows: 300, keys: 13, depth: 8, width: 5 };
    let hidden: Vec<bool> = (0..300 * 13).map(|n| n % 7 == 0 || n % 13 < 2).collect();
    let inputs = AttentionInputs::new(extents, Some(hidden));
    let compute = attention(extents, true);
    let kernel =
        ptxc_schedule::default_schedule(compute, &crate::device::target()).unwrap().lower();

    let context = "softmax sum";
    let _interpreted =
        match_interpreter_exactly(&kernel, &inputs.tensors(extents), context).unwrap();
}

/// Checks attention over `extents` on `inputs` of `dtype`, its keys shared
/// between warps by default, read as far as a count given at run time: none,
/// part of a warp's tile, and all.
fn check_filled_lengths(extents: Attention, dtype: DType, inputs: &[HostTensor]) {
    let compute = keyed_attention(extents, (false, Keys::Filled), dtype);
    let schedule = ptxc_schedule::default_schedule(compute, &crate::device::target()).unwrap();
    let kernel = schedule.lower();
    assert_eq!(kernel.launch().block[1].get(), 32, "a warp a key");

    for filled in [0_i64, 1, 45, 133] {
        let mut inputs = inputs.to_vec();
        inputs.push(HostTensor::vector(vec![filled].into()));

        let context = format!("{filled} keys of {extents:?} filled");
        let _interpreted = match_interpreter(&kernel, &inputs, &context).unwrap();
    }
}

#[test]
fn a_softmax_sum_shared_between_warps_matches_at_any_filled_length() {
    let extents = Attention { rows: 3, keys: 133, depth: 72, width: 40 };
    let inputs = AttentionInputs::new(extents, None).tensors(extents);

    check_filled_lengths(extents, DType::F32, &inputs);
}

#[test]
fn a_softmax_sum_whose_lanes_hold_its_operands_matches_at_any_filled_length() {
    // Lanes of 4 elements and of 6, which take several loads.
    for (depth, width) in [(128, 192), (192, 128)] {
        let extents = Attention { rows: 3, keys: 133, depth, width };
        let inputs = AttentionInputs::new(extents, None);

        check_filled_lengths(extents, DType::F32, &inputs.tensors(extents));
        check_filled_lengths(extents, DType::F16, &inputs.half_tensors(extents));
    }
}

#[test]
fn a_softmax_sum_on_tensor_cores_matches_with_hidden_keys() {
    let extents = Attention { rows: 64, keys: 96, depth: 64, width: 32 };
    let hidden: Vec<bool> = (0..64 * 96).map(|n| n % 7 == 0 || n % 96 < 3).collect();
    let inputs = AttentionInputs::new(extents, Some(hidden));
    let compute = typed_attention(extents, true, DType::F16);
    let kernel = flash(&compute, at_key_steps).validate(&crate::device::target()).unwrap().lower();

    let tensors = inputs.half_tensors(extents);
    let _interpreted = match_interpreter(&kernel, &tensors, "tensorized softmax sum").unwrap();
}

/// Heads 128 wide take two stages of keys, 256 a shorter step of them, and
/// 512 one warp a block, all in swizzled tiles.
#[test]
fn attention_of_wide_heads_matches_on_the_tiles_it_takes_by_default() {
    for size in [128, 256, 512] {
        let extents = Attention { rows: 64, keys: 96, depth: size, width: size };
        let inputs = AttentionInputs::new(extents, None).half_tensors(extents);
        let compute = typed_attention(extents, false, DType::F16);
        let kernel = lowered(compute.as_ref().clone());

        let _interpreted = match_interpreter(&kernel, &inputs, "wide heads").unwrap();
    }
}

#[test]
fn a_row_max_of_signed_bytes_orders_negatives_below_positives() {
    let values: Vec<i8> =
        (0..900_i32).map(|n| i8::try_from((n * 37) % 256 - 128).unwrap()).collect();
    let max = rows(DType::I8, |axis, body| TensorExpr::Reduce {
        op: ReduceOp::Max,
        axes: vec![axis],
        body: Box::new(body),
    });

    check_against_interpreter(max, &[HostTensor::new(shape(&[3, 300]), values.into()).unwrap()]);
}

/// `out[i, j] = sum over k of a[i, k] * b[k, j]`, its rows and columns
/// split by 2 and its reduction by 4, with a thread's 2 by 2 tile and each
/// step's depth unrolled; the uneven extents leave guards in the copies.
#[test]
fn an_unrolled_tile_of_accumulators_matches_bit_for_bit() {
    let mut compute = ComputeBuilder::new(ComputeName::new("tile"));
    let lhs = compute.input(TensorName::new("a"), DType::F32, shape(&[7, 11]));
    let rhs = compute.input(TensorName::new("b"), DType::F32, shape(&[11, 5]));
    let (_, row) = compute.spatial(VarName::new("i"), Dim::new(7));
    let (_, column) = compute.spatial(VarName::new("j"), Dim::new(5));
    let (axis, k) = compute.reduce_axis(VarName::new("k"), Dim::new(11));
    let product = binary(
        BinaryOp::Mul,
        &TensorExpr::load(lhs, vec![row, k]),
        &TensorExpr::load(rhs, vec![k, column]),
    );
    let sum = TensorExpr::Reduce { op: ReduceOp::Sum, axes: vec![axis], body: Box::new(product) };
    compute.output(TensorName::new("out"), sum);
    let mut schedule = Schedule::new(Arc::new(compute.finish().unwrap()));
    let nest = schedule.loops().nest().to_vec();
    let by = |factor| vec![SplitFactor::new(factor).unwrap()];
    let rows = schedule.split(nest[0], by(2)).unwrap();
    let columns = schedule.split(nest[1], by(2)).unwrap();
    let steps = schedule.split(nest[2], by(4)).unwrap();
    let order = vec![rows[0], columns[0], steps[0], steps[1], rows[1], columns[1]];
    schedule.apply(Primitive::Reorder { order }).unwrap();
    schedule.apply(Primitive::Bind { loop_: rows[0], axis: ThreadAxis::BlockX }).unwrap();
    schedule.apply(Primitive::Bind { loop_: columns[0], axis: ThreadAxis::ThreadX }).unwrap();
    for loop_ in [steps[1], rows[1], columns[1]] {
        schedule.apply(Primitive::Unroll { loop_ }).unwrap();
    }
    let kernel = schedule.validate(&preset(SmVersion::SM_89).unwrap()).unwrap().lower();
    let values = |count: u16, seed: f32| -> Vec<f32> {
        (0..count).map(|n| f32::from(n).mul_add(0.731, seed).sin()).collect()
    };
    let inputs = [
        HostTensor::new(shape(&[7, 11]), values(77, 1.0).into()).unwrap(),
        HostTensor::new(shape(&[11, 5]), values(55, 2.0).into()).unwrap(),
    ];

    let _outputs = match_interpreter(&kernel, &inputs, "").unwrap();
}

/// An f32 product on the SIMT rule's staged tiles, pipelined over 2 or 3
/// stages, with extents that overhang every tile, matches bit for bit.
#[test]
fn a_pipelined_simt_product_matches_bit_for_bit() {
    let mut compute = ComputeBuilder::new(ComputeName::new("product"));
    let lhs = compute.input(TensorName::new("a"), DType::F32, shape(&[70, 100]));
    let rhs = compute.input(TensorName::new("b"), DType::F32, shape(&[100, 45]));
    let (_, row) = compute.spatial(VarName::new("i"), Dim::new(70));
    let (_, column) = compute.spatial(VarName::new("j"), Dim::new(45));
    let (axis, k) = compute.reduce_axis(VarName::new("k"), Dim::new(100));
    let product = binary(
        BinaryOp::Mul,
        &TensorExpr::load(lhs, vec![row, k]),
        &TensorExpr::load(rhs, vec![k, column]),
    );
    let sum = TensorExpr::Reduce { op: ReduceOp::Sum, axes: vec![axis], body: Box::new(product) };
    compute.output(TensorName::new("out"), sum);
    let compute = Arc::new(compute.finish().unwrap());
    let values = |count: u16, seed: f32| -> Vec<f32> {
        (0..count).map(|n| f32::from(n).mul_add(0.731, seed).sin()).collect()
    };
    let inputs = [
        HostTensor::new(shape(&[70, 100]), values(7000, 1.0).into()).unwrap(),
        HostTensor::new(shape(&[100, 45]), values(4500, 2.0).into()).unwrap(),
    ];

    for stages in 2..=3 {
        let _outputs = match_interpreter(&pipelined(&compute, stages), &inputs, "").unwrap();
    }
}

/// The SIMT rule's schedule of a product with `b`'s tile rows padded by 2
/// elements, so each thread copies its 4 columns of `b` into registers in
/// two 8-byte runs rather than one 16-byte one, over the two stages that
/// then fit, matches bit for bit.
#[test]
fn operands_copied_into_registers_in_several_runs_match_bit_for_bit() {
    let mut compute = ComputeBuilder::new(ComputeName::new("product"));
    let lhs = compute.input(TensorName::new("a"), DType::F32, shape(&[70, 100]));
    let rhs = compute.input(TensorName::new("b"), DType::F32, shape(&[100, 45]));
    let (_, row) = compute.spatial(VarName::new("i"), Dim::new(70));
    let (_, column) = compute.spatial(VarName::new("j"), Dim::new(45));
    let (axis, k) = compute.reduce_axis(VarName::new("k"), Dim::new(100));
    let product = binary(
        BinaryOp::Mul,
        &TensorExpr::load(lhs, vec![row, k]),
        &TensorExpr::load(rhs, vec![k, column]),
    );
    let sum = TensorExpr::Reduce { op: ReduceOp::Sum, axes: vec![axis], body: Box::new(product) };
    compute.output(TensorName::new("out"), sum);
    let compute = Arc::new(compute.finish().unwrap());
    let target = preset(SmVersion::SM_89).unwrap();
    let default = ptxc_schedule::default_schedule(Arc::clone(&compute), &target).unwrap();
    let mut schedule = Schedule::new(Arc::clone(&compute));
    for step in default.trace().steps() {
        if !matches!(step, Primitive::Pipeline { .. }) {
            schedule.apply(step.clone()).unwrap();
        }
    }
    let padding = RowPadding::new(2).unwrap();
    schedule.apply(Primitive::PadRows { tensor: rhs, padding }).unwrap();
    let (loop_, stages) = (schedule.loops().caches()[0].at, StageCount::new(2).unwrap());
    schedule.apply(Primitive::Pipeline { loop_, stages }).unwrap();
    let kernel = schedule.validate(&target).unwrap().lower();
    let values = |count: u16, seed: f32| -> Vec<f32> {
        (0..count).map(|n| f32::from(n).mul_add(0.731, seed).sin()).collect()
    };
    let inputs = [
        HostTensor::new(shape(&[70, 100]), values(7000, 1.0).into()).unwrap(),
        HostTensor::new(shape(&[100, 45]), values(4500, 2.0).into()).unwrap(),
    ];

    assert!(print_kernel(&kernel).contains("for %b_local_2 in 2 vectorize"));
    let _outputs = match_interpreter(&kernel, &inputs, "").unwrap();
}

/// `floordiv(i - 9, d)` and `floormod(i - 9, d)` for powers of two `d` and
/// for 3, over operands from -9 to 10, as index values.
#[test]
fn floored_division_and_modulo_match_on_negative_operands() {
    let mut compute = ComputeBuilder::new(ComputeName::new("floored"));
    let (_, i) = compute.spatial(VarName::new("i"), Dim::new(20));
    let exprs = compute.exprs();
    let offset = exprs.constant(-9);
    let shifted = exprs.add(i, offset);
    let mut outputs = Vec::new();
    for divisor in [1, 3, 4, 8] {
        let divisor = exprs.constant(divisor);
        outputs.push(exprs.floor_div(shifted, divisor));
        outputs.push(exprs.floor_mod(shifted, divisor));
    }
    for (n, index) in outputs.into_iter().enumerate() {
        let value = TensorExpr::Index { index, dtype: DType::I64 };
        compute.output(TensorName::new(format!("y{n}")), value);
    }

    check_against_interpreter(compute.finish().unwrap(), &[]);
}
