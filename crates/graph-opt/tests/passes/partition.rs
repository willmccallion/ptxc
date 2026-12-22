use crate::graph;
use ptxc_graph::{Graph, NodeId};
use ptxc_graph_opt::{GreedyPartitioner, Partitioner};

/// The groups the greedy partitioner makes of the graph `text`, each as
/// the positions of its nodes in topological order.
fn groups(text: &str) -> Vec<Vec<usize>> {
    let graph: Graph = graph(text);
    let order: Vec<NodeId> = graph.topological_order().unwrap();
    let partitioned = GreedyPartitioner.partition(graph).unwrap();
    partitioned
        .groups()
        .iter()
        .map(|group| {
            group.nodes().iter().map(|node| order.iter().position(|n| n == node).unwrap()).collect()
        })
        .collect()
}

#[test]
fn a_product_takes_its_bias_and_activation_as_its_epilogue() {
    let text = "\
graph(%x: f32[4, 8], %w: f32[8, 6], %b: f32[6]) {
  %0 = matmul %x, %w : f32[4, 6]
  %1 = add %0, %b : f32[4, 6]
  %2 = relu %1 : f32[4, 6]
  return %2
}
";

    assert_eq!(groups(text), [vec![0, 1, 2]]);
}

#[test]
fn gelu_after_a_product_joins_it_though_it_reads_the_product_twice() {
    let text = "\
graph(%x: f32[4, 8], %w: f32[8, 6]) {
  %0 = const f32[] [0.5]
  %1 = matmul %x, %w : f32[4, 6]
  %2 = erf %1 : f32[4, 6]
  %3 = add %2, %0 : f32[4, 6]
  %4 = mul %1, %3 : f32[4, 6]
  return %4
}
";

    assert_eq!(groups(text), [vec![0, 1, 2, 3]]);
}

#[test]
fn a_transpose_joins_the_product_it_feeds_but_arithmetic_does_not() {
    let text = "\
graph(%x: f32[4, 8], %w: f32[6, 8], %v: f32[8, 6]) {
  %0 = transpose<permutation=[1, 0]> %w : f32[8, 6]
  %1 = matmul %x, %0 : f32[4, 6]
  %2 = neg %v : f32[8, 6]
  %3 = matmul %x, %2 : f32[4, 6]
  return %1, %3
}
";

    assert_eq!(groups(text), [vec![0, 1], vec![2], vec![3]]);
}

#[test]
fn elementwise_ops_feed_a_reduction_through_its_reads() {
    let text = "\
graph(%x: f32[3, 10]) {
  %0 = neg %x : f32[3, 10]
  %1 = exp %0 : f32[3, 10]
  %2 = reduce_sum<axes=[1], keep_dims=drop> %1 : f32[3]
  %3 = log %2 : f32[3]
  return %3
}
";

    assert_eq!(groups(text), [vec![0, 1, 2, 3]]);
}

#[test]
fn a_value_read_outside_its_group_is_not_fused_away() {
    let text = "\
graph(%x: f32[4, 8], %w: f32[8, 6]) {
  %0 = matmul %x, %w : f32[4, 6]
  %1 = relu %0 : f32[4, 6]
  return %1, %0
}
";

    assert_eq!(groups(text), [vec![0], vec![1]]);
}

#[test]
fn a_producer_two_groups_read_joins_neither() {
    let text = "\
graph(%x: f32[4, 6]) {
  %0 = neg %x : f32[4, 6]
  %1 = abs %0 : f32[4, 6]
  %2 = exp %0 : f32[4, 6]
  return %1, %2
}
";

    assert_eq!(groups(text), [vec![0], vec![1], vec![2]]);
}

#[test]
fn two_reductions_stay_apart() {
    let text = "\
graph(%x: f32[4, 8], %w: f32[8, 6]) {
  %0 = matmul %x, %w : f32[4, 6]
  %1 = reduce_sum<axes=[1], keep_dims=drop> %0 : f32[4]
  return %1
}
";

    assert_eq!(groups(text), [vec![0], vec![1]]);
}

#[test]
fn an_epilogue_that_broadcasts_its_product_stays_apart() {
    let text = "\
graph(%x: f32[4, 8], %w: f32[8, 1], %y: f32[4, 6]) {
  %0 = matmul %x, %w : f32[4, 1]
  %1 = add %0, %y : f32[4, 6]
  return %1
}
";

    assert_eq!(groups(text), [vec![0], vec![1]]);
}

#[test]
fn a_transpose_that_would_stride_an_8_bit_operands_depth_stays_apart() {
    let text = "\
graph(%a: i8[8, 4], %b: i8[8, 6]) {
  %0 = transpose<permutation=[1, 0]> %a : i8[4, 8]
  %1 = matmul_integer<a=[0], b=[0]> %0, %b : i32[4, 6]
  return %1
}
";

    assert_eq!(groups(text), [vec![0], vec![1]]);
}

#[test]
fn a_transpose_that_stores_an_8_bit_operands_depth_innermost_joins_its_product() {
    let text = "\
graph(%a: i8[4, 8], %b: i8[6, 8]) {
  %0 = transpose<permutation=[1, 0]> %b : i8[8, 6]
  %1 = matmul_integer<a=[0], b=[0]> %a, %0 : i32[4, 6]
  return %1
}
";

    assert_eq!(groups(text), [vec![0, 1]]);
}

#[test]
fn a_transpose_that_strides_a_16_bit_operands_depth_joins_its_product() {
    let text = "\
graph(%a: f16[8, 4], %b: f16[8, 6]) {
  %0 = transpose<permutation=[1, 0]> %a : f16[4, 8]
  %1 = matmul %0, %b : f16[4, 6]
  return %1
}
";

    assert_eq!(groups(text), [vec![0, 1]]);
}

#[test]
fn a_transpose_read_through_another_stays_apart_where_it_would_stride_an_8_bit_depth() {
    let text = "\
graph(%a: i8[8, 2, 4], %b: i8[2, 8, 6]) {
  %0 = transpose<permutation=[2, 1, 0]> %a : i8[4, 2, 8]
  %1 = transpose<permutation=[1, 0, 2]> %0 : i8[2, 4, 8]
  %2 = matmul_integer<a=[0], b=[0]> %1, %b : i32[2, 4, 6]
  return %2
}
";

    assert_eq!(groups(text), [vec![0], vec![1, 2]]);
}

#[test]
fn a_transpose_that_would_stride_an_8_bit_right_operands_depth_stays_apart() {
    let text = "\
graph(%a: i8[2, 4, 8], %b: i8[8, 2, 6]) {
  %0 = transpose<permutation=[1, 0, 2]> %b : i8[2, 8, 6] channels_last
  %1 = matmul_integer<a=[0], b=[0]> %a, %0 : i32[2, 4, 6]
  return %1
}
";

    assert_eq!(groups(text), [vec![0], vec![1]]);
}

/// GPT-2's attention block: the fused QKV product's output split into Q, K
/// and V along its features, each reshaped to its heads, `{between}`
/// inserted after the split's first piece.
fn qkv_attention(between: &str) -> String {
    format!(
        "\
graph(%x: f16[2, 8, 16], %w: f16[16, 48]) {{
  %0 = matmul %x, %w : f16[2, 8, 48]
  %1, %2, %3 = split<axis=2, sizes=[16, 16, 16]> %0 : f16[2, 8, 16], f16[2, 8, 16], f16[2, 8, 16]
  {between}
  %4 = reshape<shape=[2, 8, 2, 8]> %1 : f16[2, 8, 2, 8]
  %5 = reshape<shape=[2, 8, 2, 8]> %2 : f16[2, 8, 2, 8]
  %6 = reshape<shape=[2, 8, 2, 8]> %3 : f16[2, 8, 2, 8]
  %7 = attention<layout=sequence_major, mask=none, causality=causal, past=absent, present=absent, nonpad_lengths=absent, scale=0.5, precision=f32> %4, %5, %6 : f16[2, 8, 2, 8]
  return %7{returned}
}}
",
        returned = if between.is_empty() { "" } else { ", %8" },
    )
}

#[test]
fn attention_reads_q_k_and_v_through_the_split_and_reshapes_of_their_product() {
    assert_eq!(groups(&qkv_attention("")), [vec![0], vec![1, 2, 3, 4, 5]]);
}

#[test]
fn a_split_piece_read_elsewhere_keeps_the_split_apart() {
    let read_elsewhere = qkv_attention("%8 = neg %1 : f16[2, 8, 16]");

    let found = groups(&read_elsewhere);

    assert!(found.iter().any(|group| group == &[1]), "{found:?}");
}
