//! Products' constant weights stored with their depth innermost, read
//! through a transpose the partitioner folds into the product (D148, D163).

use crate::{graph, run};
use ptxc_core::{Dim, Evaluate, HostTensor, Shape};
use ptxc_graph_opt::{
    ConstFold, GreedyPartitioner, Partitioner, Pass, PassReport, StoreWeightsDepthInnermost,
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

/// `text`'s graph's outputs' bytes for a fixed input.
fn output(text: &str) -> Vec<u8> {
    let shape = Shape::new([2, 4].map(Dim::new).to_vec()).unwrap();
    let a: Vec<i8> = vec![3, -1, 4, 1, -5, 9, -2, 6];
    let a = HostTensor::new(shape, a.into()).unwrap();
    let outputs = Interpreter::new(&graph(text)).evaluate(&[a]).unwrap();
    outputs.iter().flat_map(|output| output.data().to_le_bytes()).collect()
}

#[test]
fn byte_weights_are_stored_depth_innermost_and_read_through_a_transpose() {
    let text = product("");

    let (after, report) = run(&StoreWeightsDepthInnermost, &text);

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
fn each_of_many_products_reads_its_own_weights() {
    // More than a machine has threads, so some are transposed after others.
    let products = 0..300;
    let lines: Vec<String> = products
        .clone()
        .map(|at| {
            let (low, high) = (at % 100, at / 100);
            format!(
                "  %w{at} = const i8[4, 2] [{low}, {high}, 1, 2, 3, 4, 5, 6]\n  \
                 %y{at} = matmul_integer<a=[0], b=[0]> %a, %w{at} : i32[2, 2]\n"
            )
        })
        .collect();
    let returned: Vec<String> = products.map(|at| format!("%y{at}")).collect();
    let text =
        format!("graph(%a: i8[2, 4]) {{\n{}  return {}\n}}\n", lines.concat(), returned.join(", "));

    let (after, _) = run(&StoreWeightsDepthInnermost, &text);

    assert_eq!(after.matches("= transpose").count(), 300);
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
        let (after, report) = run(&StoreWeightsDepthInnermost, text);

        assert_eq!(after, text);
        assert_eq!(report, PassReport { changed: false });
    }
}

#[test]
fn the_transpose_runs_inside_the_product_s_kernel() {
    let mut rewritten = graph(&product(""));
    let _report = StoreWeightsDepthInnermost.run(&mut rewritten).unwrap();

    let partitioned = GreedyPartitioner.partition(rewritten).unwrap();

    assert_eq!(partitioned.groups().len(), 1);
}

/// One row times constant bf16 weights, by a graph that keeps a tensor
/// between runs if `kept` ties its second output to its second input.
fn row_product(kept: &str) -> String {
    format!(
        "\
graph(%row: bf16[1, 2], %past: bf16[1, 3]) {{
  %0 = const bf16[2, 3] [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
  %1 = matmul %row, %0 : bf16[1, 3]
  %2 = add %past, %1 : bf16[1, 3]
  return %1, %2{kept}
}}
"
    )
}

#[test]
fn a_graph_that_keeps_states_stores_float_weights_depth_innermost_too() {
    let (after, report) = run(&StoreWeightsDepthInnermost, &row_product(" into %past"));

    let expected = "\
graph(%row: bf16[1, 2], %past: bf16[1, 3]) {
  %0 = const bf16[3, 2] [1.0, 4.0, 2.0, 5.0, 3.0, 6.0]
  %1 = transpose<permutation=[1, 0]> %0 : bf16[2, 3]
  %2 = matmul %row, %1 : bf16[1, 3]
  %3 = add %past, %2 : bf16[1, 3]
  return %2, %3 into %past
}
";
    assert_eq!(after, expected);
    assert_eq!(report, PassReport { changed: true });
}

#[test]
fn float_weights_of_a_graph_without_states_stay_as_they_are() {
    let text = row_product("");

    let (after, report) = run(&StoreWeightsDepthInnermost, &text);

    assert_eq!(after, text);
    assert_eq!(report, PassReport { changed: false });
}

#[test]
fn weights_two_products_share_are_stored_once() {
    let text = "\
graph(%a: i8[2, 2], %b: i8[1, 2]) {
  %0 = const i8[2, 3] [1, 2, 3, 4, 5, 6]
  %1 = matmul_integer<a=[0], b=[0]> %a, %0 : i32[2, 3]
  %2 = matmul_integer<a=[0], b=[0]> %b, %0 : i32[1, 3]
  return %1, %2
}
";

    let (after, _) = run(&StoreWeightsDepthInnermost, text);

    assert_eq!(after.matches("const ").count(), 1, "{after}");
}

/// One row times constant i8 weights widened to bf16, `returned` after the
/// product, by a graph that keeps a tensor between runs.
fn widened_product(returned: &str) -> String {
    format!(
        "\
graph(%row: bf16[1, 2], %past: bf16[1, 3]) {{
  %0 = const i8[2, 3] [1, 2, 3, 4, 5, 6]
  %1 = cast<to=bf16> %0 : bf16[2, 3]
  %2 = matmul %row, %1 : bf16[1, 3]
  %3 = add %past, %2 : bf16[1, 3]
  return %2{returned}, %3 into %past
}}
"
    )
}

#[test]
fn weights_read_through_a_cast_are_stored_depth_innermost_in_their_own_type() {
    let (after, _) = run(&StoreWeightsDepthInnermost, &widened_product(""));

    let expected = "\
graph(%row: bf16[1, 2], %past: bf16[1, 3]) {
  %0 = const i8[3, 2] [1, 4, 2, 5, 3, 6]
  %1 = transpose<permutation=[1, 0]> %0 : i8[2, 3]
  %2 = cast<to=bf16> %1 : bf16[2, 3]
  %3 = matmul %row, %2 : bf16[1, 3]
  %4 = add %past, %3 : bf16[1, 3]
  return %3, %4 into %past
}
";
    assert_eq!(after, expected);
}

#[test]
fn a_cast_weight_the_graph_also_returns_stays_as_it_is() {
    let text = widened_product(", %1");

    let (after, _) = run(&StoreWeightsDepthInnermost, &text);

    assert_eq!(after, text);
}

#[test]
fn the_cast_and_transpose_of_weights_run_inside_the_product_s_kernel() {
    let mut rewritten = graph(&widened_product(""));
    let _report = StoreWeightsDepthInnermost.run(&mut rewritten).unwrap();

    let partitioned = GreedyPartitioner.partition(rewritten).unwrap();

    let sizes: Vec<usize> = partitioned.groups().iter().map(|group| group.nodes().len()).collect();
    assert_eq!(sizes, [3, 1]);
}

/// One row times constant int4 weights, each block of two along their depth
/// on a scale of its own, by a graph that keeps a tensor between runs.
const DEQUANTIZED_PRODUCT: &str = "\
graph(%row: bf16[1, 4], %past: bf16[1, 2]) {
  %0 = const i4[4, 2] [1, 2, 3, 4, 5, 6, 7, -8]
  %1 = dequantize<params=[i4, 0, 2, [[1.0, 0], [2.0, 0], [0.5, 0], [4.0, 0]]], output=bf16> %0 : bf16[4, 2]
  %2 = matmul %row, %1 : bf16[1, 2]
  %3 = add %past, %2 : bf16[1, 2]
  return %2, %3 into %past
}
";

#[test]
fn dequantized_weights_and_their_scales_are_both_stored_depth_innermost() {
    let (after, _) = run(&StoreWeightsDepthInnermost, DEQUANTIZED_PRODUCT);

    let expected = "\
graph(%row: bf16[1, 4], %past: bf16[1, 2]) {
  %0 = const i4[2, 4] [1, 3, 5, 7, 2, 4, 6, -8]
  %1 = dequantize<params=[i4, 1, 2, [[1.0, 0], [0.5, 0], [2.0, 0], [4.0, 0]]], output=bf16> %0 : bf16[2, 4]
  %2 = transpose<permutation=[1, 0]> %1 : bf16[4, 2]
  %3 = matmul %row, %2 : bf16[1, 2]
  %4 = add %past, %3 : bf16[1, 2]
  return %3, %4 into %past
}
";
    assert_eq!(after, expected);
}

#[test]
fn the_dequantize_and_transpose_of_weights_run_inside_the_product_s_kernel() {
    let mut rewritten = graph(DEQUANTIZED_PRODUCT);
    let _report = StoreWeightsDepthInnermost.run(&mut rewritten).unwrap();

    let partitioned = GreedyPartitioner.partition(rewritten).unwrap();

    let sizes: Vec<usize> = partitioned.groups().iter().map(|group| group.nodes().len()).collect();
    assert_eq!(sizes, [3, 1]);
}

#[test]
fn weights_one_product_dequantizes_and_another_casts_are_stored_once() {
    let text = DEQUANTIZED_PRODUCT.replace(
        "  return %2,",
        "  %4 = cast<to=bf16> %0 : bf16[4, 2]
  %5 = matmul %row, %4 : bf16[1, 2]
  return %2, %5,",
    );
    let text = text.replace("%5, %3 into %past", "%3 into %past, %5");

    let (after, _) = run(&StoreWeightsDepthInnermost, &text);

    assert_eq!(after.matches("const ").count(), 1, "{after}");
    let cast = "  %5 = transpose<permutation=[1, 0]> %0 : i4[4, 2]\n  %6 = cast<to=bf16> %5 : bf16[4, 2]\n";
    assert!(after.contains(cast), "{after}");
}

#[test]
fn a_second_run_of_the_pipeline_leaves_stored_weights_as_they_are() {
    let (stored, _) = run(&StoreWeightsDepthInnermost, &product(""));

    let (after, report) = run(&ConstFold, &stored);

    assert_eq!(after, stored);
    assert_eq!(report, PassReport { changed: false });
}

#[test]
fn a_transpose_that_other_ops_read_too_is_folded() {
    let text = "\
graph(%a: i8[2, 4], %b: i8[4, 3]) {
  %0 = const i8[3, 4] [12, -50, 91, 7, -7, 18, -2, 25, 33, 4, -64, -11]
  %1 = transpose<permutation=[1, 0]> %0 : i8[4, 3]
  %2 = matmul_integer<a=[0], b=[0]> %a, %1 : i32[2, 3]
  %3 = add %b, %1 : i8[4, 3]
  return %2, %3
}
";

    let (after, _) = run(&ConstFold, text);

    assert!(!after.contains("transpose"), "{after}");
}
