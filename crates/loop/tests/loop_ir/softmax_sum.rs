//! Softmax sums (D111): attention's output as one definition, the product
//! of query and key held in the logit, and the forms refused.

use crate::compute_build::{binary, f32_const, load, shape};
use ptxc_core::{DType, Dim, Idx, Shape};
use ptxc_loop::{
    BinaryOp, ComputeBuilder, ComputeDef, ComputeError, ComputeName, ExprId, IterVarId, ReduceOp,
    RfactorError, Schedule, ScheduleError, Slices, TensorExpr, TensorName, TensorParamId, VarName,
    inline, print_compute, rfactor,
};
use ptxc_target::{SmVersion, preset};
use ptxc_testkit::golden;
use std::sync::Arc;

/// `y[q, e]` of attention over 4 keys of head size 2: query `q: f32[3, 2]`,
/// keys `k: f32[4, 2]`, values `v: f32[4, 5]`.
struct Attention {
    b: ComputeBuilder,
    v: TensorParamId,
    e: ExprId,
    key_axis: IterVarId,
    key: ExprId,
    /// `0.5 * sum over d of q[q, d] * k[key, d]`.
    logit: TensorExpr,
}

fn sum(axes: Vec<IterVarId>, body: TensorExpr) -> TensorExpr {
    TensorExpr::Reduce { op: ReduceOp::Sum, axes, body: Box::new(body) }
}

fn softmax_sum(axis: IterVarId, logit: TensorExpr, value: TensorExpr) -> TensorExpr {
    TensorExpr::SoftmaxSum { axis, logit: Box::new(logit), value: Box::new(value) }
}

fn attention_parts() -> Attention {
    let mut b = ComputeBuilder::new(ComputeName::new("attention"));
    let query = b.input(TensorName::new("q"), DType::F32, shape(&[3, 2]));
    let keys = b.input(TensorName::new("k"), DType::F32, shape(&[4, 2]));
    let v = b.input(TensorName::new("v"), DType::F32, shape(&[4, 5]));
    let (_, row) = b.spatial(VarName::new("row"), Dim::new(3));
    let (_, e) = b.spatial(VarName::new("e"), Dim::new(5));
    let (key_axis, key) = b.reduce_axis(VarName::new("key"), Dim::new(4));
    let (depth_axis, depth) = b.reduce_axis(VarName::new("d"), Dim::new(2));
    let product = binary(BinaryOp::Mul, load(query, &[row, depth]), load(keys, &[key, depth]));
    let logit = binary(BinaryOp::Mul, f32_const(0.5), sum(vec![depth_axis], product));
    Attention { b, v, e, key_axis, key, logit }
}

/// The error `finish` gives with one output, `expr`.
fn reject(mut b: ComputeBuilder, expr: TensorExpr) -> ComputeError {
    b.output(TensorName::new("y"), expr);
    b.finish().unwrap_err()
}

fn attention() -> ComputeDef {
    let Attention { mut b, v, e, key_axis, key, logit } = attention_parts();
    b.output(TensorName::new("y"), softmax_sum(key_axis, logit, load(v, &[key, e])));
    b.finish().unwrap()
}

#[test]
fn attention_is_one_definition_of_an_f32_output() {
    let compute = attention();

    assert_eq!(compute.output_shape(), &shape(&[3, 5]));
    assert_eq!(compute.outputs()[0].dtype, DType::F32);
    golden::check("compute/attention.txt", &print_compute(&compute)).unwrap();
}

#[test]
fn the_softmax_sum_not_its_product_is_the_definitions_reduction() {
    let compute = attention();
    let expr = &compute.outputs()[0].expr;

    assert!(matches!(expr.reduction(), Some(TensorExpr::SoftmaxSum { .. })));
}

#[test]
fn an_epilogue_may_read_the_softmax_sum() {
    let Attention { mut b, v, e, key_axis, key, logit } = attention_parts();
    let weighted = softmax_sum(key_axis, logit, load(v, &[key, e]));
    b.output(TensorName::new("y"), binary(BinaryOp::Add, weighted.clone(), weighted));

    assert!(b.finish().is_ok());
}

#[test]
fn a_second_product_in_the_logit_is_refused() {
    let Attention { mut b, v, e, key_axis, key, logit } = attention_parts();
    let (other_axis, other) = b.reduce_axis(VarName::new("other"), Dim::new(4));
    let second = sum(vec![other_axis], load(v, &[other, e]));
    let logit = binary(BinaryOp::Add, logit, second);

    let error = reject(b, softmax_sum(key_axis, logit, load(v, &[key, e])));

    assert_eq!(error, ComputeError::MultipleReductions);
}

#[test]
fn a_reduction_in_the_value_is_refused() {
    let Attention { mut b, v, e, key_axis, key, logit } = attention_parts();
    let (other_axis, other) = b.reduce_axis(VarName::new("other"), Dim::new(4));
    let value =
        binary(BinaryOp::Add, load(v, &[key, e]), sum(vec![other_axis], load(v, &[other, e])));

    let error = reject(b, softmax_sum(key_axis, logit, value));

    assert_eq!(error, ComputeError::MultipleReductions);
}

#[test]
fn the_logits_product_read_again_in_the_value_is_refused() {
    let Attention { b, key_axis, logit, .. } = attention_parts();
    let product = logit.reduction().unwrap().clone();

    let error = reject(b, softmax_sum(key_axis, logit, product));

    assert_eq!(error, ComputeError::MultipleReductions);
}

#[test]
fn a_reduction_beside_the_softmax_sum_is_refused() {
    let Attention { mut b, v, e, key_axis, key, logit } = attention_parts();
    let (other_axis, other) = b.reduce_axis(VarName::new("other"), Dim::new(4));
    let beside = sum(vec![other_axis], load(v, &[other, e]));
    let weighted = softmax_sum(key_axis, logit, load(v, &[key, e]));

    let error = reject(b, binary(BinaryOp::Add, beside, weighted));

    assert_eq!(error, ComputeError::MultipleReductions);
}

#[test]
fn a_softmax_sum_in_the_logit_is_refused() {
    let Attention { mut b, v, e, key_axis, key, .. } = attention_parts();
    let (inner_axis, inner) = b.reduce_axis(VarName::new("inner"), Dim::new(4));
    let nested = softmax_sum(inner_axis, f32_const(1.0), load(v, &[inner, e]));

    let error = reject(b, softmax_sum(key_axis, nested, load(v, &[key, e])));

    assert_eq!(error, ComputeError::MultipleReductions);
}

#[test]
fn the_products_axis_is_out_of_scope_in_the_value() {
    let mut b = ComputeBuilder::new(ComputeName::new("attention"));
    let v = b.input(TensorName::new("v"), DType::F32, shape(&[4, 4]));
    let (_, e) = b.spatial(VarName::new("e"), Dim::new(4));
    let (key_axis, key) = b.reduce_axis(VarName::new("key"), Dim::new(4));
    let (d_axis, d) = b.reduce_axis(VarName::new("d"), Dim::new(4));
    let logit = sum(vec![d_axis], load(v, &[key, d]));

    let error = reject(b, softmax_sum(key_axis, logit, load(v, &[d, e])));

    assert_eq!(error, ComputeError::ReduceAxisOutOfScope(VarName::new("d")));
}

#[test]
fn logits_and_values_other_than_f32_are_refused() {
    let mut b = ComputeBuilder::new(ComputeName::new("attention"));
    let half = b.input(TensorName::new("h"), DType::F16, shape(&[4]));
    let float = b.input(TensorName::new("f"), DType::F32, shape(&[4]));
    let (_, _) = b.spatial(VarName::new("one"), Dim::new(1));
    let (key_axis, key) = b.reduce_axis(VarName::new("key"), Dim::new(4));

    let error = reject(b, softmax_sum(key_axis, load(half, &[key]), load(float, &[key])));

    assert_eq!(error, ComputeError::UnsupportedDType { op: "softmax_sum", dtype: DType::F16 });
}

#[test]
fn validation_refuses_a_softmax_sum_until_it_lowers() {
    let schedule = Schedule::new(Arc::new(attention()));

    let error = schedule.validate(&preset(SmVersion::SM_89).unwrap()).unwrap_err();

    assert_eq!(error, ScheduleError::SoftmaxSum);
}

#[test]
fn rfactor_does_not_split_a_softmax_sum() {
    let compute = attention();
    let key_axis = IterVarId::new(2);

    let error = rfactor(&compute, key_axis, Slices::new(2).unwrap()).unwrap_err();

    assert_eq!(error, RfactorError::NoReduction);
}

#[test]
fn an_elementwise_producer_inlines_into_a_softmax_sums_value() {
    let mut producer = ComputeBuilder::new(ComputeName::new("double"));
    let x = producer.input(TensorName::new("x"), DType::F32, shape(&[4, 5]));
    let (_, i) = producer.spatial(VarName::new("i"), Dim::new(4));
    let (_, j) = producer.spatial(VarName::new("j"), Dim::new(5));
    producer.output(TensorName::new("v"), binary(BinaryOp::Mul, f32_const(2.0), load(x, &[i, j])));
    let producer = producer.finish().unwrap();
    let consumer = attention();
    let v = TensorParamId::new(2);

    let inlined = inline(&consumer, &[v], &producer).unwrap();

    let shapes: Vec<&Shape> = inlined.compute.inputs().iter().map(|param| &param.shape).collect();
    assert_eq!(shapes, [&shape(&[3, 2]), &shape(&[4, 2]), &shape(&[4, 5])]);
    golden::check("compute/attention_inlined.txt", &print_compute(&inlined.compute)).unwrap();
}
