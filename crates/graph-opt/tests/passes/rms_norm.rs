use crate::{graph, run};
use ptxc_core::float::Bf16;
use ptxc_core::{Dim, Evaluate, HostTensor, Shape, TensorData};
use ptxc_graph::Graph;
use ptxc_graph_opt::Simplify;
use ptxc_interp::Interpreter;

/// How one RMS norm is written out.
#[derive(Clone, Copy)]
struct WrittenOut {
    /// The mean's attributes.
    mean: &'static str,
    /// The mean's shape.
    mean_shape: &'static str,
    /// The exponent.
    power: &'static str,
    /// The type it is computed in.
    wide: &'static str,
}

/// As Transformers' RMS norms export.
const EXPORTED: WrittenOut = WrittenOut {
    mean: "axes=[1], keep_dims=keep",
    mean_shape: "[2, 1]",
    power: "2.0",
    wide: "f32",
};

/// The norm of a bf16 `x` over its last axis, computed in `wide` and rounded
/// back before `scale` multiplies it.
fn in_half(written: WrittenOut) -> String {
    let WrittenOut { mean, mean_shape, power, wide } = written;
    format!(
        "\
graph(%x: bf16[2, 4], %scale: bf16[4]) {{
  %two = const {wide}[] [{power}]
  %eps = const {wide}[] [0.5]
  %0 = cast<to={wide}> %x : {wide}[2, 4]
  %1 = pow %0, %two : {wide}[2, 4]
  %2 = reduce_mean<{mean}> %1 : {wide}{mean_shape}
  %3 = add %2, %eps : {wide}{mean_shape}
  %4 = sqrt %3 : {wide}{mean_shape}
  %5 = reciprocal %4 : {wide}{mean_shape}
  %6 = mul %0, %5 : {wide}[2, 4]
  %7 = cast<to=bf16> %6 : bf16[2, 4]
  %8 = mul %scale, %7 : bf16[2, 4]
  return %8
}}
"
    )
}

/// The norm of an f32 `x`, `scaled` its last product's operands.
fn in_f32(scaled: &str) -> String {
    format!(
        "\
graph(%x: f32[2, 4], %scale: f32[4]) {{
  %two = const f32[] [2.0]
  %eps = const f32[] [0.5]
  %0 = pow %x, %two : f32[2, 4]
  %1 = reduce_mean<axes=[1], keep_dims=keep> %0 : f32[2, 1]
  %2 = add %eps, %1 : f32[2, 1]
  %3 = sqrt %2 : f32[2, 1]
  %4 = reciprocal %3 : f32[2, 1]
  %5 = mul %4, %x : f32[2, 4]
  %6 = mul {scaled} : f32[2, 4]
  return %6
}}
"
    )
}

fn normalised(float: &str) -> String {
    format!(
        "\
graph(%x: {float}[2, 4], %scale: {float}[4]) {{
  %0 = rms_norm<axis=1, epsilon=0.5, stash=f32> %x, %scale : {float}[2, 4]
  return %0
}}
"
    )
}

const X: [f32; 8] = [1.0, -2.0, 3.5, 0.25, -7.0, 0.0, 0.5, 11.0];
const SCALE: [f32; 4] = [1.5, -0.75, 2.0, 0.125];

fn outputs(graph: &Graph, inputs: [TensorData; 2]) -> Vec<f32> {
    let shapes = [vec![2, 4], vec![4]]
        .map(|dims| Shape::new(dims.into_iter().map(Dim::new).collect()).unwrap());
    let inputs: Vec<HostTensor> = shapes
        .into_iter()
        .zip(inputs)
        .map(|(shape, data)| HostTensor::new(shape, data).unwrap())
        .collect();
    let outputs = Interpreter::new(graph).evaluate(&inputs).unwrap();
    match outputs[0].data() {
        TensorData::F32(values) => values.clone(),
        TensorData::Bf16(values) => values.iter().map(|value| value.to_f32()).collect(),
        other => panic!("{other:?}"),
    }
}

fn half(values: &[f32]) -> TensorData {
    values.iter().map(|&value| Bf16::from_f32(value)).collect::<Vec<_>>().into()
}

#[test]
fn a_half_precision_norm_written_out_in_f32_becomes_one_op_within_a_rounding() {
    let text = in_half(EXPORTED);

    let (printed, _) = run(&Simplify, &text);

    assert_eq!(printed, normalised("bf16"));
    let inputs = || [half(&X), half(&SCALE)];
    for (actual, expected) in
        outputs(&graph(&printed), inputs()).iter().zip(outputs(&graph(&text), inputs()))
    {
        // One step of bf16 is 2^-7 of a value, and each side rounds.
        assert!((actual - expected).abs() <= expected.abs() / 64.0, "{actual} {expected}");
    }
}

#[test]
fn an_f32_norm_becomes_one_op_whichever_operand_comes_first() {
    for scaled in ["%5, %scale", "%scale, %5"] {
        let text = in_f32(scaled);

        let (printed, _) = run(&Simplify, &text);

        assert_eq!(printed, normalised("f32"), "{scaled}");
        let inputs = || [X.to_vec().into(), SCALE.to_vec().into()];
        for (actual, expected) in
            outputs(&graph(&printed), inputs()).iter().zip(outputs(&graph(&text), inputs()))
        {
            assert!((actual - expected).abs() <= 1e-6 * expected.abs(), "{actual} {expected}");
        }
    }
}

#[test]
fn what_is_not_an_rms_norm_in_f32_is_left_alone() {
    let others = [
        WrittenOut { power: "3.0", ..EXPORTED },
        WrittenOut { mean: "axes=[0], keep_dims=keep", mean_shape: "[1, 4]", ..EXPORTED },
        WrittenOut { mean: "axes=[0, 1], keep_dims=keep", mean_shape: "[1, 1]", ..EXPORTED },
        WrittenOut { wide: "f16", ..EXPORTED },
    ];
    for written in others {
        let (printed, _) = run(&Simplify, &in_half(written));

        assert!(!printed.contains("rms_norm"), "{printed}");
    }
}
