use crate::{graph, run};
use ptxc_core::{Dim, Evaluate, HostTensor, Shape, TensorData};
use ptxc_graph::Graph;
use ptxc_graph_opt::{PassReport, Simplify};
use ptxc_interp::Interpreter;

/// `sqrt(2 / pi)` and 0.044715 rounded to f32, f16 and bf16, as GPT-2's
/// exports in each write them.
const F32_CONSTANTS: [&str; 2] = ["0.7978845834732056", "0.044714998453855515"];
const F16_CONSTANTS: [&str; 2] = ["0.7978515625", "0.044708251953125"];
const BF16_CONSTANTS: [&str; 2] = ["0.796875", "0.044677734375"];

/// Which operand of each commutative op comes first.
#[derive(Clone, Copy)]
enum Order {
    /// As GPT-2's export writes them: the value, then the constant.
    Exported,
    /// Every pair swapped.
    Swapped,
}

/// GELU's tanh approximation written out in `float`, with `constants` for
/// `sqrt(2 / pi)` and the cubic coefficient, as GPT-2's
/// `NewGELUActivation` exports it.
fn written_out(float: &str, [scale, cubic]: [&str; 2], order: Order) -> String {
    let pair = |a: &str, b: &str| match order {
        Order::Exported => format!("{a}, {b}"),
        Order::Swapped => format!("{b}, {a}"),
    };
    format!(
        "\
graph(%x: {float}[2, 3]) {{
  %0 = const {float}[] [0.5]
  %1 = const {float}[] [3.0]
  %2 = const {float}[] [{cubic}]
  %3 = const {float}[] [{scale}]
  %4 = const {float}[] [1.0]
  %5 = mul {half} : {float}[2, 3]
  %6 = pow %x, %1 : {float}[2, 3]
  %7 = mul {cubed} : {float}[2, 3]
  %8 = add {poly} : {float}[2, 3]
  %9 = mul {argument} : {float}[2, 3]
  %10 = tanh %9 : {float}[2, 3]
  %11 = add {one_plus} : {float}[2, 3]
  %12 = mul {product} : {float}[2, 3]
  return %12
}}
",
        half = pair("%x", "%0"),
        cubed = pair("%6", "%2"),
        poly = pair("%x", "%7"),
        argument = pair("%8", "%3"),
        one_plus = pair("%10", "%4"),
        product = pair("%5", "%11"),
    )
}

fn gelu(float: &str) -> String {
    format!(
        "\
graph(%x: {float}[2, 3]) {{
  %0 = gelu<approximate=tanh> %x : {float}[2, 3]
  return %0
}}
"
    )
}

#[test]
fn gelus_tanh_form_as_gpt2_exports_it_is_one_gelu() {
    for (float, constants) in
        [("f32", F32_CONSTANTS), ("f16", F16_CONSTANTS), ("bf16", BF16_CONSTANTS)]
    {
        let (after, report) = run(&Simplify, &written_out(float, constants, Order::Exported));

        assert_eq!(after, gelu(float), "{float}");
        assert_eq!(report, PassReport { changed: true });
    }
}

#[test]
fn each_pair_of_operands_may_come_in_either_order() {
    let (after, _) = run(&Simplify, &written_out("f32", F32_CONSTANTS, Order::Swapped));

    assert_eq!(after, gelu("f32"));
}

#[test]
fn a_constant_not_the_formulas_rounded_to_the_type_keeps_the_ops() {
    let f16_rounding_in_f32 = written_out("f32", F16_CONSTANTS, Order::Exported);

    let (after, report) = run(&Simplify, &f16_rounding_in_f32);

    assert_eq!(after, ptxc_graph::text::print(&graph(&f16_rounding_in_f32)));
    assert_eq!(report, PassReport { changed: false });
}

#[test]
fn the_gelu_computes_what_the_ops_it_replaces_did() {
    let text = written_out("f32", F32_CONSTANTS, Order::Exported);
    let written = graph(&text);
    let mut rewritten = graph(&text);
    let _report = ptxc_graph_opt::Pass::run(&Simplify, &mut rewritten).unwrap();

    for (ours, theirs) in floats(&rewritten).iter().zip(floats(&written)) {
        assert!((ours - theirs).abs() <= 1e-6 * theirs.abs().max(1.0), "{ours} {theirs}");
    }
}

fn floats(graph: &Graph) -> Vec<f32> {
    let shape = Shape::new([2, 3].map(Dim::new).to_vec()).unwrap();
    let x = HostTensor::new(shape, vec![-3.0_f32, -1.0, -0.25, 0.0, 0.5, 2.5].into()).unwrap();
    let outputs = Interpreter::new(graph).evaluate(&[x]).unwrap();
    let TensorData::F32(values) = outputs[0].data() else { panic!("{outputs:?}") };
    values.clone()
}
