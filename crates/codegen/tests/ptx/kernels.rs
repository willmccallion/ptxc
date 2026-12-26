//! Kernels covering every operation, type and statement codegen selects.
//! Each is assembled by ptxas. The selection tables record, per operation
//! and type, the instructions a rank-0 kernel runs between its parameter
//! loads and its `ret`, so a review reads the selection case by case.

use crate::ptxas::assemble;
use crate::{emitted, target};
use ptxc_codegen::{PtxModule, generate};
use ptxc_core::float::Overflow;
use ptxc_core::{DType, Dim, Shape};
use ptxc_loop::{
    ArgKind, BinaryOp, ComputeBuilder, ComputeDef, ComputeName, InfSign, IterVarId, ReduceOp,
    Scalar, Schedule, TensorExpr, TensorName, TieBreak, UnaryOp, VarName,
};
use ptxc_testkit::families::values::written_types;
use ptxc_testkit::golden;
use ptxc_testkit::row_reductions::{Rows, rows, warp_rows};
use ptxc_testkit::softmax_sum::{
    Attention, Keys, at_key_steps, attention, flash, keyed_attention, typed_attention,
};
use std::fmt::Write;
use std::sync::Arc;

fn shape(dims: &[u64]) -> Shape {
    Shape::new(dims.iter().copied().map(Dim::new).collect()).unwrap()
}

/// `y = expr(x0, x1, ...)` over tensors of `shape`, one input per dtype,
/// or `None` if loop IR's type rules reject `expr` on these types.
fn elementwise(
    inputs: &[DType],
    shape: &Shape,
    expr: impl FnOnce(&[TensorExpr]) -> TensorExpr,
) -> Option<Arc<ComputeDef>> {
    let mut compute = ComputeBuilder::new(ComputeName::new("elementwise"));
    let tensors: Vec<_> = inputs
        .iter()
        .enumerate()
        .map(|(n, &dtype)| compute.input(TensorName::new(format!("x{n}")), dtype, shape.clone()))
        .collect();
    let index: Vec<_> = shape
        .dims()
        .iter()
        .enumerate()
        .map(|(axis, &extent)| compute.spatial(VarName::new(format!("i{axis}")), extent).1)
        .collect();
    let loads: Vec<TensorExpr> =
        tensors.into_iter().map(|tensor| TensorExpr::load(tensor, index.clone())).collect();
    compute.output(TensorName::new("y"), expr(&loads));
    compute.finish().ok().map(Arc::new)
}

/// A rank-0 elementwise kernel.
fn scalar(
    inputs: &[DType],
    expr: impl FnOnce(&[TensorExpr]) -> TensorExpr,
) -> Option<Arc<ComputeDef>> {
    elementwise(inputs, &Shape::scalar(), expr)
}

fn unary(op: UnaryOp, x: &TensorExpr) -> TensorExpr {
    TensorExpr::Unary(op, Box::new(x.clone()))
}

fn binary(op: BinaryOp, x: &TensorExpr, y: &TensorExpr) -> TensorExpr {
    TensorExpr::Binary(op, Box::new(x.clone()), Box::new(y.clone()))
}

/// A selection table's entry for `compute`, under `label`: its assembled
/// instructions after the parameters' addresses, or what codegen does not
/// emit yet.
fn entry(label: &str, compute: &Arc<ComputeDef>) -> String {
    let target = target();
    let kernel = ptxc_schedule::default_schedule(Arc::clone(compute), &target).unwrap().lower();
    let module = match generate(&kernel, &target) {
        Ok(module) => module,
        Err(error) => return format!("{label}: {error}\n"),
    };
    assemble(&module);
    let text = module.to_string();
    let lines: Vec<&str> = text.lines().collect();
    let start = lines.iter().rposition(|line| line.contains("cvta.to.global")).unwrap() + 1;
    let end = lines.iter().position(|line| line.trim() == "ret;").unwrap();
    let mut entry = format!("{label}\n");
    for line in &lines[start..end] {
        writeln!(entry, "{line}").unwrap();
    }
    entry
}

#[test]
fn a_softmax_sum_on_tensor_cores_assembles() {
    let extents = Attention { rows: 32, keys: 48, depth: 32, width: 16 };
    let compute = typed_attention(extents, true, DType::F16);
    let kernel = flash(&compute, at_key_steps).validate(&target()).unwrap().lower();
    let module = generate(&kernel, &target()).unwrap();

    assemble(&module);
    golden::check("flash_attention.ptx", &module.to_string()).unwrap();
}

/// One query over a cache filled to a count read at run time: its keys
/// shared between warps, whose lanes load runs of a key and a value and swap
/// partial products by butterflies.
#[test]
fn a_softmax_sum_whose_warps_share_its_keys_assembles() {
    let extents = Attention { rows: 1, keys: 64, depth: 128, width: 64 };
    let module = emitted(keyed_attention(extents, (false, Keys::Filled), DType::Bf16));

    assemble(&module);
    golden::check("key_warps.ptx", &module.to_string()).unwrap();
}

#[test]
fn a_softmax_sum_assembles() {
    let extents = Attention { rows: 70, keys: 9, depth: 5, width: 3 };

    assemble(&emitted(attention(extents, true)));
}

#[test]
fn an_elementwise_add_emits_one_thread_per_element() {
    let add = |x: &[TensorExpr]| binary(BinaryOp::Add, &x[0], &x[1]);
    let compute = elementwise(&[DType::F32, DType::F32], &shape(&[37]), add).unwrap();

    let module = emitted(compute);

    assemble(&module);
    golden::check("add.ptx", &module.to_string()).unwrap();
}

/// Every cast, saturating and not where the target is FP8, and a cast to
/// bool feeding a boolean operation.
#[test]
fn casts_select_per_type_pair() {
    let mut table = String::new();
    for from in DType::ALL {
        for to in written_types() {
            let modes: &[Overflow] = if matches!(to, DType::F8E4M3Fn | DType::F8E5M2) {
                &[Overflow::Saturate, Overflow::NonFinite]
            } else {
                &[Overflow::NonFinite]
            };
            for &overflow in modes {
                let cast = |x: &[TensorExpr]| TensorExpr::Cast {
                    to,
                    overflow,
                    value: Box::new(x[0].clone()),
                };
                let label = format!("{} -> {} ({overflow:?})", from.name(), to.name());
                table += &entry(&label, &scalar(&[from], cast).unwrap());
            }
        }
    }

    let not_of_cast = |x: &[TensorExpr]| {
        let cast = TensorExpr::Cast {
            to: DType::Bool,
            overflow: Overflow::NonFinite,
            value: Box::new(x[0].clone()),
        };
        unary(UnaryOp::Not, &cast)
    };
    table += &entry("not (bool -> bool)", &scalar(&[DType::Bool], not_of_cast).unwrap());
    golden::check("casts.txt", &table).unwrap();
}

#[test]
fn unary_operations_select_per_type() {
    let ops = [
        UnaryOp::Abs,
        UnaryOp::Neg,
        UnaryOp::Exp,
        UnaryOp::Expm1,
        UnaryOp::Log,
        UnaryOp::Log1p,
        UnaryOp::Sqrt,
        UnaryOp::Reciprocal,
        UnaryOp::Floor,
        UnaryOp::Ceil,
        UnaryOp::Round,
        UnaryOp::Sign,
        UnaryOp::Erf,
        UnaryOp::Sin,
        UnaryOp::Cos,
        UnaryOp::Tanh,
        UnaryOp::Not,
        UnaryOp::IsNaN,
        UnaryOp::IsInf(InfSign::Either),
        UnaryOp::IsInf(InfSign::Positive),
        UnaryOp::IsInf(InfSign::Negative),
    ];
    let mut table = String::new();
    for op in ops {
        for dtype in DType::ALL {
            if let Some(compute) = scalar(&[dtype], |x| unary(op, &x[0])) {
                table += &entry(&format!("{op:?} {}", dtype.name()), &compute);
            }
        }
    }

    golden::check("unary.txt", &table).unwrap();
}

#[test]
fn binary_operations_select_per_type() {
    let ops = [
        BinaryOp::Add,
        BinaryOp::Sub,
        BinaryOp::Mul,
        BinaryOp::Div,
        BinaryOp::Pow,
        BinaryOp::Max,
        BinaryOp::Min,
        BinaryOp::TruncatedRem,
        BinaryOp::FlooredRem,
        BinaryOp::Equal,
        BinaryOp::Less,
        BinaryOp::LessOrEqual,
        BinaryOp::Greater,
        BinaryOp::GreaterOrEqual,
        BinaryOp::And,
        BinaryOp::Or,
        BinaryOp::Xor,
    ];
    let mut table = String::new();
    for op in ops {
        for dtype in DType::ALL {
            if let Some(compute) = scalar(&[dtype, dtype], |x| binary(op, &x[0], &x[1])) {
                table += &entry(&format!("{} {}", op.name(), dtype.name()), &compute);
            }
        }
    }

    golden::check("binary.txt", &table).unwrap();
}

#[test]
fn selects_and_constants_select_per_type() {
    let mut table = String::new();
    for dtype in written_types() {
        let select = |x: &[TensorExpr]| TensorExpr::Select {
            condition: Box::new(x[0].clone()),
            then: Box::new(x[1].clone()),
            otherwise: Box::new(x[2].clone()),
        };
        let compute = scalar(&[DType::Bool, dtype, dtype], select).unwrap();
        table += &entry(&format!("select {}", dtype.name()), &compute);
    }
    for dtype in written_types() {
        let constant = |_: &[TensorExpr]| TensorExpr::Const(Scalar::one(dtype));
        table += &entry(&format!("one {}", dtype.name()), &scalar(&[], constant).unwrap());
    }
    for dtype in written_types().filter(|dtype| dtype.is_float()) {
        let constant = |_: &[TensorExpr]| TensorExpr::Const(Scalar::float(dtype, 1000.1).unwrap());
        table += &entry(&format!("1000.1 {}", dtype.name()), &scalar(&[], constant).unwrap());
    }

    golden::check("select_constant.txt", &table).unwrap();
}

/// `y[i, j] = x[floordiv(n, d), floormod(n, d)]` for `divisor` `d` and
/// `n = i * 5 + c * j + offset`, the row clamped into `x`.
fn floored(divisor: i64, [c, offset]: [i64; 2]) -> PtxModule {
    let mut compute = ComputeBuilder::new(ComputeName::new("floored"));
    let x = compute.input(TensorName::new("x"), DType::F16, shape(&[8, 4]));
    let (_, i) = compute.spatial(VarName::new("i"), Dim::new(5));
    let (_, j) = compute.spatial(VarName::new("j"), Dim::new(5));
    let exprs = compute.exprs();
    let (five, c) = (exprs.constant(5), exprs.constant(c));
    let row = exprs.mul(i, five);
    let column = exprs.mul(j, c);
    let flat = exprs.add(row, column);
    let offset = exprs.constant(offset);
    let shifted = exprs.add(flat, offset);
    let divisor = exprs.constant(divisor);
    let quotient = exprs.floor_div(shifted, divisor);
    let zero = exprs.constant(0);
    let seven = exprs.constant(7);
    let raised = exprs.max(quotient, zero);
    let clamped = exprs.min(raised, seven);
    let column = exprs.floor_mod(shifted, divisor);
    let load = TensorExpr::load(x, vec![clamped, column]);
    compute.output(TensorName::new("y"), load);
    emitted(Arc::new(compute.finish().unwrap()))
}

/// Floored division of indices that may be negative, by a power of two.
#[test]
fn floored_index_arithmetic_assembles() {
    let module = floored(4, [1, -3]);

    assemble(&module);
    golden::check("floored.ptx", &module.to_string()).unwrap();
}

/// Whether `module` has an `op` instruction dividing by 3.
fn divides_by_three(module: &str, op: &str) -> bool {
    module.lines().any(|line| line.contains(op) && line.ends_with(", 3;"))
}

#[test]
fn an_index_known_to_fit_divides_in_32_bits_and_one_that_may_be_negative_floors() {
    // A constant offset simplifies into the quotient, so only `i * 5 - j`
    // can be negative.
    let [negative, natural] = [[-1, 0], [1, -4]].map(|n| floored(3, n).to_string());

    assert!(divides_by_three(&negative, "div.s64") && divides_by_three(&negative, "rem.s64"));
    assert!(!divides_by_three(&negative, "div.u32") && !divides_by_three(&negative, "rem.u32"));
    assert!(divides_by_three(&natural, "div.u32") && divides_by_three(&natural, "rem.u32"));
    assert!(!natural.contains("div.s64") && !natural.contains("rem.s64"));
}

/// `y[i] = x[idx[i]]`: a gather reads its index, then the data.
#[test]
fn a_gather_loads_its_index_then_the_element() {
    let mut compute = ComputeBuilder::new(ComputeName::new("gather"));
    let x = compute.input(TensorName::new("x"), DType::Bf16, shape(&[9]));
    let positions = compute.input(TensorName::new("idx"), DType::I32, shape(&[6]));
    let (_, i) = compute.spatial(VarName::new("i"), Dim::new(6));
    let loaded = compute.loaded_index(VarName::new("j"), positions, vec![i]);
    compute.output(TensorName::new("y"), TensorExpr::load(x, vec![loaded]));

    let module = emitted(Arc::new(compute.finish().unwrap()));

    assemble(&module);
    golden::check("gather.ptx", &module.to_string()).unwrap();
}

/// A row reduction of `dtype` values under the default schedule: a block
/// per row whose threads combine through shared memory.
fn row_reduction(
    dtype: DType,
    reduce: impl FnOnce(IterVarId, TensorExpr) -> TensorExpr,
) -> Arc<ComputeDef> {
    Arc::new(rows(dtype, reduce))
}

#[test]
fn a_row_sum_over_whole_warps_combines_by_shuffles_and_one_exchange() {
    let sum = |axis, body| TensorExpr::Reduce {
        op: ReduceOp::Sum,
        axes: vec![axis],
        body: Box::new(body),
    };

    let module = emitted(row_reduction(DType::F32, sum));

    assemble(&module);
    golden::check("row_sum.ptx", &module.to_string()).unwrap();
}

#[test]
fn a_row_sum_shared_by_a_warp_s_lanes_combines_by_shuffles() {
    let sum = |axis, body| TensorExpr::Reduce {
        op: ReduceOp::Sum,
        axes: vec![axis],
        body: Box::new(body),
    };
    let [f32_rows, i64_rows] = [
        warp_rows(rows(DType::F32, sum), Rows::OverBlocks),
        warp_rows(rows(DType::I64, sum), Rows::InsideReduction),
    ]
    .map(|kernel| generate(&kernel, &target()).unwrap());

    for module in [&f32_rows, &i64_rows] {
        assemble(module);
    }
    golden::check("warp_row_sum.ptx", &f32_rows.to_string()).unwrap();
    golden::check("warp_wide_rows_sum.ptx", &i64_rows.to_string()).unwrap();
}

#[test]
fn a_row_argmax_compares_each_loaded_element_once() {
    let argmax = |axis, body| TensorExpr::ArgReduce {
        kind: ArgKind::Max,
        tie: TieBreak::First,
        axis,
        body: Box::new(body),
    };

    let module = emitted(row_reduction(DType::F16, argmax));

    assemble(&module);
    golden::check("row_argmax.ptx", &module.to_string()).unwrap();
}

#[test]
fn an_index_multiplying_two_variables_multiplies_their_registers() {
    let mut compute = ComputeBuilder::new(ComputeName::new("products"));
    let x = compute.input(TensorName::new("x"), DType::F32, shape(&[64]));
    let (_, row) = compute.spatial(VarName::new("row"), Dim::new(8));
    let (_, column) = compute.spatial(VarName::new("column"), Dim::new(8));
    let product = compute.exprs().mul(row, column);
    compute.output(TensorName::new("y"), TensorExpr::load(x, vec![product]));

    let module = emitted(Arc::new(compute.finish().unwrap())).to_string();

    let products = module.lines().filter(|line| {
        let operands: Vec<&str> = line.trim().trim_end_matches(';').split(", ").collect();
        line.contains("mul.lo.s64")
            && operands.iter().skip(1).all(|operand| operand.starts_with("%rd"))
    });
    assert_eq!(products.count(), 1, "{module}");
}

#[test]
fn accumulators_a_serial_loop_allocates_are_addressed_only_inside_it() {
    let argmin = |axis, body| TensorExpr::ArgReduce {
        kind: ArgKind::Min,
        tie: TieBreak::First,
        axis,
        body: Box::new(body),
    };
    // Unscheduled, the rows run one after another, each allocating its
    // accumulators inside the row loop.
    let kernel =
        Schedule::new(row_reduction(DType::I8, argmin)).validate(&target()).unwrap().lower();

    let module = generate(&kernel, &target()).unwrap();

    assemble(&module);
}
