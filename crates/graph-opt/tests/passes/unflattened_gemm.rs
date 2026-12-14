use crate::graph;
use ptxc_core::{Dim, Evaluate, HostTensor, Shape, TensorData};
use ptxc_graph::Graph;
use ptxc_graph::text::print;
use ptxc_graph_opt::{Canonicalize, Pass, Simplify};
use ptxc_interp::Interpreter;

/// How a test's `Gemm` reads its weights, and the weights' type for it.
#[derive(Clone, Copy)]
enum Weights {
    AsIs,
    Transposed,
}

/// A `Gemm` of `x` with its leading axes flattened, restored after by a
/// reshape to `restored`, as GPT-2's export writes its linear layers;
/// `alpha` scales the product.
fn flattened_gemm(weights: Weights, restored: &str, alpha: &str) -> String {
    let (weights_type, b) = match weights {
        Weights::AsIs => ("f32[4, 5]", "as_is"),
        Weights::Transposed => ("f32[5, 4]", "transposed"),
    };
    format!(
        "\
graph(%x: f32[2, 3, 4]) {{
  %0 = const {weights_type} [0.5, -1.0, 2.0, 0.25, -0.5, 1.5, 0.75, -2.0, 1.0, 0.125, -0.25, 0.5, 3.0, -1.5, 0.375, 1.25, -0.75, 2.5, -0.125, 0.625]
  %1 = const f32[5] [0.1, -0.2, 0.3, -0.4, 0.5]
  %2 = reshape<shape=[6, 4]> %x : f32[6, 4]
  %3 = gemm<a=as_is, b={b}, alpha={alpha}, beta=1.0> %2, %0, %1 : f32[6, 5]
  %4 = reshape<shape={restored}> %3 : f32{restored}
  %5 = neg %4 : f32{restored}
  return %5
}}
"
    )
}

/// `text` after simplification, then canonicalisation, which removes the
/// reshapes the rule leaves to the shape they read.
fn simplified(text: &str) -> Graph {
    let mut graph = graph(text);
    let _simplified = Simplify.run(&mut graph).unwrap();
    let _canonical = Canonicalize.run(&mut graph).unwrap();
    assert_eq!(graph.verify(), Ok(()));
    graph
}

/// The ops of `graph`'s nodes, by mnemonic, each after those it reads.
fn ops(graph: &Graph) -> Vec<&'static str> {
    let order = graph.topological_order().unwrap();
    order.into_iter().filter_map(|node| Some(graph.node(node)?.op().mnemonic())).collect()
}

fn floats(graph: &Graph) -> Vec<f32> {
    let shape = Shape::new([2, 3, 4].map(Dim::new).to_vec()).unwrap();
    let values: Vec<f32> = (0..24_u8).map(|k| f32::from(k % 7).mul_add(0.5, -1.25)).collect();
    let x = HostTensor::new(shape, values.into()).unwrap();
    let outputs = Interpreter::new(graph).evaluate(&[x]).unwrap();
    let TensorData::F32(values) = outputs[0].data() else { panic!("{outputs:?}") };
    values.clone()
}

#[test]
fn a_gemm_between_flattening_reshapes_is_a_batched_matmul_plus_its_bias() {
    let text = flattened_gemm(Weights::AsIs, "[2, 3, 5]", "1.0");

    let after = simplified(&text);

    assert_eq!(ops(&after), ["matmul", "add", "neg"], "{}", print(&after));
}

#[test]
fn transposed_weights_are_transposed_back_for_the_matmul() {
    let text = flattened_gemm(Weights::Transposed, "[2, 3, 5]", "1.0");

    let after = simplified(&text);

    assert_eq!(ops(&after), ["transpose", "matmul", "add", "neg"], "{}", print(&after));
}

#[test]
fn the_matmul_computes_what_the_gemm_did() {
    for weights in [Weights::AsIs, Weights::Transposed] {
        let text = flattened_gemm(weights, "[2, 3, 5]", "1.0");

        let (before, after) = (floats(&graph(&text)), floats(&simplified(&text)));

        for (ours, theirs) in after.iter().zip(&before) {
            assert!((ours - theirs).abs() <= 1e-6 * theirs.abs().max(1.0), "{ours} {theirs}");
        }
    }
}

#[test]
fn a_reshape_that_does_not_restore_the_leading_axes_keeps_the_gemm() {
    let text = flattened_gemm(Weights::AsIs, "[3, 10]", "1.0");

    let after = simplified(&text);

    assert_eq!(ops(&after), ["reshape", "gemm", "reshape", "neg"]);
}

#[test]
fn a_scaled_gemm_is_kept() {
    let text = flattened_gemm(Weights::AsIs, "[2, 3, 5]", "2.0");

    let after = simplified(&text);

    assert_eq!(ops(&after), ["reshape", "gemm", "reshape", "neg"]);
}

#[test]
fn a_flattened_input_read_elsewhere_keeps_the_gemm() {
    let text = flattened_gemm(Weights::AsIs, "[2, 3, 5]", "1.0")
        .replace("  return %5\n", "  return %5, %2\n");

    let after = simplified(&text);

    assert_eq!(ops(&after), ["reshape", "gemm", "reshape", "neg"]);
}
