use crate::{graph, run};
use ptxc_core::{Dim, Evaluate, HostTensor, Shape, TensorData};
use ptxc_graph::Graph;
use ptxc_graph_opt::{FuseAttention, Pass, PassManager, PassReport, Simplify};
use ptxc_interp::Interpreter;

const UNCHANGED: PassReport = PassReport { changed: false };

/// Attention over 2 heads of 3 positions and size 4, as BERT's export
/// writes it: K transposed by the same transpose that splits its heads,
/// the scores scaled by `scale`, plus the mask `%m` if `masked`, then a
/// softmax along `axis`. It returns `returned`.
fn attention(scale: &str, masked: bool, axis: usize, returned: &str) -> String {
    let (mask_input, normalised, mask_node) = if masked {
        (", %m: f32[1, 1, 1, 3]", "%4", "  %4 = add %3, %m : f32[1, 2, 3, 3]\n")
    } else {
        ("", "%3", "")
    };
    format!(
        "\
graph(%q: f32[1, 2, 3, 4], %k: f32[1, 3, 2, 4], %v: f32[1, 2, 3, 4], %s: f32[]{mask_input}) {{
  %0 = {scale}
  %1 = transpose<permutation=[0, 2, 3, 1]> %k : f32[1, 2, 4, 3]
  %2 = matmul %q, %1 : f32[1, 2, 3, 3]
  %3 = mul %2, %0 : f32[1, 2, 3, 3]
{mask_node}  %5 = softmax<axis={axis}> {normalised} : f32[1, 2, 3, 3]
  %6 = matmul %5, %v : f32[1, 2, 3, 4]
  return {returned}
}}
"
    )
}

/// Attention fusion, then the simplification the compiler runs after it.
fn fusion() -> PassManager {
    let passes: Vec<Box<dyn Pass>> = vec![Box::new(FuseAttention), Box::new(Simplify)];
    PassManager::new(passes)
}

const SCALE: &str = "const f32[] [0.5]";

/// A tensor of `dims` holding a smooth sequence of values from `seed`.
fn tensor(dims: &[u64], seed: f32) -> HostTensor {
    let shape = Shape::new(dims.iter().copied().map(Dim::new).collect()).unwrap();
    let count = usize::try_from(shape.element_count().get()).unwrap();
    let values: Vec<f32> = std::iter::successors(Some(seed), |x| Some(x + 1.0))
        .take(count)
        .map(|x| (x * 0.37).sin())
        .collect();
    HostTensor::new(shape, values.into()).unwrap()
}

fn outputs(graph: &Graph, masked: bool) -> Vec<f32> {
    let mut inputs = vec![
        tensor(&[1, 2, 3, 4], 0.0),
        tensor(&[1, 3, 2, 4], 1.0),
        tensor(&[1, 2, 3, 4], 2.0),
        HostTensor::new(Shape::scalar(), vec![0.0_f32].into()).unwrap(),
    ];
    if masked {
        let mask = vec![0.0_f32, -10_000.0, 0.0];
        inputs.push(
            HostTensor::new(Shape::new([1, 1, 1, 3].map(Dim::new).to_vec()).unwrap(), mask.into())
                .unwrap(),
        );
    }
    let outputs = Interpreter::new(graph).evaluate(&inputs).unwrap();
    let TensorData::F32(values) = outputs[0].data() else { panic!("{outputs:?}") };
    values.clone()
}

/// The ops of `graph`'s nodes, by mnemonic, sorted.
fn ops(graph: &Graph) -> Vec<&'static str> {
    let mut ops: Vec<_> = graph.nodes().map(|(_, node)| node.op().mnemonic()).collect();
    ops.sort_unstable();
    ops
}

#[test]
fn an_attention_chain_becomes_one_attention_node_computing_the_same_values() {
    for masked in [true, false] {
        let text = attention(SCALE, masked, 3, "%6");
        let expected = outputs(&graph(&text), masked);
        let mut fused = graph(&text);

        let _reports = fusion().verifying_each_pass().run(&mut fused).unwrap();

        assert_eq!(ops(&fused), ["attention", "transpose"], "masked: {masked}");
        for (actual, expected) in outputs(&fused, masked).iter().zip(&expected) {
            assert!((actual - expected).abs() <= 1e-6, "{actual} {expected}");
        }
    }
}

#[test]
fn the_transpose_put_on_k_merges_into_the_one_splitting_its_heads() {
    let mut fused = graph(&attention(SCALE, true, 3, "%6"));

    let _reports = fusion().run(&mut fused).unwrap();

    let printed = ptxc_graph::text::print(&fused);
    assert!(printed.contains("transpose<permutation=[0, 2, 1, 3]> %k"), "{printed}");
}

#[test]
fn a_softmax_over_another_axis_is_not_attention() {
    let (_, report) = run(&FuseAttention, &attention(SCALE, true, 2, "%6"));

    assert_eq!(report, UNCHANGED);
}

#[test]
fn a_scale_computed_at_run_time_is_not_fused() {
    let (_, report) = run(&FuseAttention, &attention("neg %s : f32[]", true, 3, "%6"));

    assert_eq!(report, UNCHANGED);
}

#[test]
fn a_chain_whose_probabilities_are_also_returned_is_left_whole() {
    let (_, report) = run(&FuseAttention, &attention(SCALE, true, 3, "%6, %5"));

    assert_eq!(report, UNCHANGED);
}
