use crate::graph;
use ptxc_core::float::F16;
use ptxc_core::{Dim, Evaluate, HostTensor, Shape, TensorData};
use ptxc_graph::Graph;
use ptxc_graph_opt::{Dce, FuseAttention, Pass, PassManager, Simplify};
use ptxc_interp::Interpreter;

/// How two key and value heads are repeated for six query heads: the
/// reshape that splits an axis for the copies, the expand that makes them
/// and the shapes they give.
#[derive(Clone, Copy)]
struct Repeat {
    split: &'static str,
    copied: &'static str,
}

/// Each head three times in a row, as Transformers' `repeat_kv`.
const IN_A_ROW: Repeat = Repeat { split: "[1, 2, 1, 3, 4]", copied: "[1, 2, 3, 3, 4]" };

/// Both heads, then both again, twice.
const IN_TURN: Repeat = Repeat { split: "[1, 1, 2, 3, 4]", copied: "[1, 3, 2, 3, 4]" };

/// Each head's positions, each three times in a row, cut into three heads.
const BY_POSITION: Repeat = Repeat { split: "[1, 2, 3, 1, 4]", copied: "[1, 2, 3, 3, 4]" };

/// Attention of six query heads over two key and value heads repeated by
/// `key` and `value`, written out as exports write it, with `mask` added.
fn attention(key: Repeat, value: Repeat, mask: bool) -> String {
    let (scores, masked) =
        if mask { ("%8", "  %8 = add %7, %m : f16[1, 6, 3, 3]\n") } else { ("%7", "") };
    format!(
        "\
graph(%q: f16[1, 6, 3, 4], %k: f16[1, 2, 3, 4], %v: f16[1, 2, 3, 4], %m: f16[1, 1, 3, 3]) {{
  %s = const f16[] [0.5]
  %0 = reshape<shape={}> %k : f16{}
  %1 = expand<shape={}> %0 : f16{}
  %2 = reshape<shape=[1, 6, 3, 4]> %1 : f16[1, 6, 3, 4]
  %3 = reshape<shape={}> %v : f16{}
  %4 = expand<shape={}> %3 : f16{}
  %5 = reshape<shape=[1, 6, 3, 4]> %4 : f16[1, 6, 3, 4]
  %t = transpose<permutation=[0, 1, 3, 2]> %2 : f16[1, 6, 4, 3]
  %6 = matmul %q, %t : f16[1, 6, 3, 3]
  %7 = mul %6, %s : f16[1, 6, 3, 3]
{masked}  %9 = softmax<axis=3> {scores} : f16[1, 6, 3, 3]
  %10 = matmul %9, %5 : f16[1, 6, 3, 4]
  return %10
}}
",
        key.split,
        key.split,
        key.copied,
        key.copied,
        value.split,
        value.split,
        value.copied,
        value.copied,
    )
}

fn tensor(dims: [u64; 4], seed: f32) -> HostTensor {
    let shape = Shape::new(dims.map(Dim::new).to_vec()).unwrap();
    let count = usize::try_from(shape.element_count().get()).unwrap();
    let values = std::iter::successors(Some(seed), |x| Some(x + 1.0))
        .take(count)
        .map(|x| F16::from_f32((x * 0.37).sin()))
        .collect();
    HostTensor::new(shape, TensorData::F16(values)).unwrap()
}

fn outputs(graph: &Graph) -> Vec<f32> {
    let heads = [1, 2, 3, 4];
    let inputs = [
        tensor([1, 6, 3, 4], 0.0),
        tensor(heads, 1.0),
        tensor(heads, 2.0),
        tensor([1, 1, 3, 3], 3.0),
    ];
    let outputs = Interpreter::new(graph).evaluate(&inputs).unwrap();
    let TensorData::F16(values) = outputs[0].data() else { panic!("{outputs:?}") };
    values.iter().map(|value| value.to_f32()).collect()
}

/// `text` after attention fusion and simplification, and as it prints.
fn simplified(text: &str) -> (Graph, String) {
    let passes: Vec<Box<dyn Pass>> =
        vec![Box::new(FuseAttention), Box::new(Simplify), Box::new(Dce)];
    let mut graph = graph(text);
    let _reports = PassManager::new(passes).verifying_each_pass().run(&mut graph).unwrap();
    let printed = ptxc_graph::text::print(&graph);
    (graph, printed)
}

#[test]
fn attention_reads_repeated_heads_where_they_are_and_computes_the_same() {
    for (mask, operands) in [(false, "%q, %k, %v :"), (true, "%q, %k, %v, %m :")] {
        let text = attention(IN_A_ROW, IN_A_ROW, mask);

        let (grouped, printed) = simplified(&text);

        assert!(printed.contains(operands), "{printed}");
        assert!(!printed.contains("expand"), "{printed}");
        for (actual, expected) in outputs(&grouped).iter().zip(outputs(&graph(&text))) {
            assert!((actual - expected).abs() <= 2e-3, "{actual} {expected}");
        }
    }
}

#[test]
fn heads_repeated_otherwise_are_no_groups() {
    let others = [IN_TURN, BY_POSITION];
    for (key, value) in others.into_iter().flat_map(|other| [(other, IN_A_ROW), (IN_A_ROW, other)])
    {
        let (_, printed) = simplified(&attention(key, value, false));

        assert!(printed.contains("expand"), "{printed}");
        assert!(printed.contains("attention"), "{printed}");
    }
}
