//! Integer products' constant 8-bit weights stored with their depth
//! innermost, read through a transpose the partitioner folds into the
//! product (D148).

use crate::{graph, run};
use ptxc_core::{Dim, Evaluate, HostTensor, Shape};
use ptxc_graph_opt::{
    GreedyPartitioner, Partitioner, Pass, PassReport, StoreByteWeightsDepthInnermost,
};
use ptxc_interp::Interpreter;

/// `%a`, `[2, 4]` of i8, times the constant weights `[4, 3]` of i8, with
/// `extra` added to the outputs.
fn product(extra: &str) -> String {
    format!(
        "\
graph(%a: i8[2, 4]) {{
  %0 = const i8[4, 3] [12, -7, 33, -50, 18, 4, 91, -2, -64, 7, 25, -11]
  %1 = matmul_integer<a=[0], b=[0]> %a, %0 : i32[2, 3]
  return %1{extra}
}}
"
    )
}

/// `text`'s graph's output bytes for a fixed input.
fn output(text: &str) -> Vec<u8> {
    let shape = Shape::new([2, 4].map(Dim::new).to_vec()).unwrap();
    let a: Vec<i8> = vec![3, -1, 4, 1, -5, 9, -2, 6];
    let a = HostTensor::new(shape, a.into()).unwrap();
    Interpreter::new(&graph(text)).evaluate(&[a]).unwrap()[0].data().to_le_bytes()
}

#[test]
fn byte_weights_are_stored_depth_innermost_and_read_through_a_transpose() {
    let text = product("");

    let (after, report) = run(&StoreByteWeightsDepthInnermost, &text);

    let expected = "\
graph(%a: i8[2, 4]) {
  %0 = const i8[3, 4] [12, -50, 91, 7, -7, 18, -2, 25, 33, 4, -64, -11]
  %1 = transpose<permutation=[1, 0]> %0 : i8[4, 3]
  %2 = matmul_integer<a=[0], b=[0]> %a, %1 : i32[2, 3]
  return %2
}
";
    assert_eq!(after, expected);
    assert_eq!(report, PassReport { changed: true });
    assert_eq!(output(&after), output(&text));
}

#[test]
fn weights_read_otherwise_or_not_constant_stay_as_they_are() {
    let returned = product(", %0");
    let input = "\
graph(%a: i8[2, 4], %b: i8[4, 3]) {
  %0 = matmul_integer<a=[0], b=[0]> %a, %b : i32[2, 3]
  return %0
}
";

    let multiplied = "\
graph(%a: i8[2, 4], %b: i8[3, 2]) {
  %0 = const i8[4, 3] [12, -7, 33, -50, 18, 4, 91, -2, -64, 7, 25, -11]
  %1 = matmul_integer<a=[0], b=[0]> %a, %0 : i32[2, 3]
  %2 = matmul_integer<a=[0], b=[0]> %0, %b : i32[4, 2]
  return %1, %2
}
";

    for text in [returned.as_str(), input, multiplied] {
        let (after, report) = run(&StoreByteWeightsDepthInnermost, text);

        assert_eq!(after, text);
        assert_eq!(report, PassReport { changed: false });
    }
}

#[test]
fn the_transpose_runs_inside_the_product_s_kernel() {
    let mut rewritten = graph(&product(""));
    let _report = StoreByteWeightsDepthInnermost.run(&mut rewritten).unwrap();

    let partitioned = GreedyPartitioner.partition(rewritten).unwrap();

    assert_eq!(partitioned.groups().len(), 1);
}
