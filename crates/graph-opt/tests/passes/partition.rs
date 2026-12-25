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

/// `%x` times `%w`, `[8, 6]` of `narrow`, cast to `wide`.
fn cast_product(narrow: &str, wide: &str) -> String {
    format!(
        "\
graph(%x: {wide}[4, 8], %w: {narrow}[8, 6]) {{
  %0 = cast<to={wide}> %w : {wide}[8, 6]
  %1 = matmul %x, %0 : {wide}[4, 6]
  return %1
}}
"
    )
}

#[test]
fn a_product_reads_small_integers_through_the_cast_that_widens_them() {
    for (narrow, wide) in [("i4", "bf16"), ("i8", "bf16"), ("i8", "f16"), ("u8", "f32")] {
        assert_eq!(groups(&cast_product(narrow, wide)), [vec![0, 1]], "{narrow} to {wide}");
    }
}

#[test]
fn a_cast_that_is_no_widening_of_small_integers_stays_out_of_a_product() {
    for (narrow, wide) in [("bf16", "f32"), ("i32", "f32"), ("f32", "bf16")] {
        assert_eq!(groups(&cast_product(narrow, wide)), [vec![0], vec![1]], "{narrow} to {wide}");
    }
}

#[test]
fn a_product_dequantizes_the_small_integers_it_reads_unless_their_grid_is_shifted() {
    let groups_of = |narrow: &str, zero_point: &str| {
        let dequantize =
            format!("dequantize<params=[{narrow}, [0.5, {zero_point}]], output=bf16> %w");
        groups(&cast_product(narrow, "bf16").replace("cast<to=bf16> %w", &dequantize))
    };

    for narrow in ["i4", "i8", "u8"] {
        assert_eq!(groups_of(narrow, "0"), [vec![0, 1]], "{narrow}");
        assert_eq!(groups_of(narrow, "3"), [vec![0], vec![1]], "{narrow}");
    }
    assert_eq!(groups_of("i32", "0"), [vec![0], vec![1]]);
}

#[test]
fn a_widening_cast_joins_elementwise_ops_as_any_other_does() {
    let text = "\
graph(%x: i8[4, 8], %y: bf16[4, 1]) {
  %0 = cast<to=bf16> %x : bf16[4, 8]
  %1 = mul %0, %y : bf16[4, 8]
  return %1
}
";

    assert_eq!(groups(text), [vec![0, 1]]);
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

#[test]
fn a_rotary_embedding_is_one_loop_over_the_value_it_rotates() {
    let text = "\
graph(%x: f32[2, 4, 8], %cos: f32[4, 8], %sin: f32[4, 8]) {
  %0 = mul %x, %cos : f32[2, 4, 8]
  %1 = slice<axes=[[2, 0, 1, 4]]> %x : f32[2, 4, 4]
  %2 = slice<axes=[[2, 4, 1, 4]]> %x : f32[2, 4, 4]
  %3 = neg %2 : f32[2, 4, 4]
  %4 = concat<axis=2> %3, %1 : f32[2, 4, 8]
  %5 = mul %4, %sin : f32[2, 4, 8]
  %6 = add %0, %5 : f32[2, 4, 8]
  return %6
}
";

    let found = groups(text);

    assert_eq!(found.len(), 1, "{found:?}");
}

#[test]
fn a_concatenation_of_three_stays_apart() {
    let text = "\
graph(%x: f32[4], %y: f32[4], %z: f32[4]) {
  %0 = concat<axis=0> %x, %y, %z : f32[12]
  %1 = neg %0 : f32[12]
  return %1
}
";

    assert_eq!(groups(text), [vec![0], vec![1]]);
}

#[test]
fn a_product_keeps_its_epilogue_and_not_the_slice_the_epilogue_reads() {
    let text = "\
graph(%z: f32[4, 12], %x: f32[4, 8], %w: f32[8, 6]) {
  %0 = slice<axes=[[1, 6, 1, 6]]> %z : f32[4, 6]
  %1 = matmul %x, %w : f32[4, 6]
  %2 = add %0, %1 : f32[4, 6]
  return %2
}
";

    assert_eq!(groups(text), [vec![0], vec![1, 2]]);
}

#[test]
fn a_product_read_beside_a_join_stays_apart_from_it() {
    let text = "\
graph(%x: f32[4, 8], %w: f32[8, 6], %y: f32[4, 6]) {
  %0 = matmul %x, %w : f32[4, 6]
  %1 = neg %0 : f32[4, 6]
  %2 = concat<axis=1> %1, %y : f32[4, 12]
  %3 = exp %2 : f32[4, 12]
  return %3
}
";

    assert_eq!(groups(text), [vec![0], vec![1, 2, 3]]);
}

#[test]
fn a_reduction_does_not_read_through_a_slice() {
    let text = "\
graph(%x: f32[4, 8]) {
  %0 = slice<axes=[[1, 0, 1, 4]]> %x : f32[4, 4]
  %1 = neg %0 : f32[4, 4]
  %2 = reduce_sum<axes=[1], keep_dims=drop> %1 : f32[4]
  return %2
}
";

    assert_eq!(groups(text), [vec![0], vec![1, 2]]);
}

#[test]
fn attention_reads_through_a_slice_but_not_the_arithmetic_before_it() {
    let text = "\
graph(%x: f16[2, 9, 2, 8], %k: f16[2, 8, 2, 8], %v: f16[2, 8, 2, 8]) {
  %0 = neg %x : f16[2, 9, 2, 8]
  %1 = slice<axes=[[1, 1, 1, 8]]> %0 : f16[2, 8, 2, 8]
  %2 = attention<layout=sequence_major, mask=none, causality=causal, past=absent, present=absent, nonpad_lengths=absent, scale=0.5, precision=f32> %1, %k, %v : f16[2, 8, 2, 8]
  return %2
}
";

    assert_eq!(groups(text), [vec![0], vec![1, 2]]);
}

/// `levels` times in a row, the halves of a vector added together.
fn folded_halves(levels: usize) -> String {
    let level = |at: usize| {
        let read = at
            .checked_sub(1)
            .map_or_else(|| "%x".to_owned(), |before| format!("%{}", 3 * before + 2));
        let [low, high, sum] = [0, 1, 2].map(|offset| 3 * at + offset);
        let half = 32 >> (at + 1);
        format!(
            "  %{low} = slice<axes=[[0, 0, 1, {half}]]> {read} : f32[{half}]
  %{high} = slice<axes=[[0, {half}, 1, {half}]]> {read} : f32[{half}]
  %{sum} = add %{low}, %{high} : f32[{half}]
"
        )
    };
    let lines: String = (0..levels).map(level).collect();
    format!("graph(%x: f32[32]) {{\n{lines}  return %{}\n}}\n", 3 * levels - 1)
}

#[test]
fn a_loop_holds_at_most_four_of_a_chain_of_slices() {
    let is_slice = |node: &&usize| *node % 3 != 2;

    let found = groups(&folded_halves(4));

    let most = found.iter().map(|group| group.iter().filter(is_slice).count()).max();
    assert_eq!(most, Some(4), "{found:?}");
}

/// A graph writing `%rows` negated into `%cache` at `%at` moved by one,
/// `kept` between runs or not.
fn cache_update(kept: &str) -> String {
    format!(
        "\
graph(%cache: f32[2, 9, 4], %rows: f32[2, 1, 4], %at: i64[2], %one: i64[2]) {{
  %0 = neg %rows : f32[2, 1, 4]
  %1 = add %at, %one : i64[2]
  %2 = tensor_scatter<axis=1, mode=linear> %cache, %0, %1 : f32[2, 9, 4]
  %3 = neg %2 : f32[2, 9, 4]
  return %2{kept}, %3
}}
"
    )
}

#[test]
fn an_update_in_place_takes_in_what_it_stores_but_not_where_nor_its_readers() {
    assert_eq!(groups(&cache_update(" into %cache")), [vec![1], vec![0, 2], vec![3]]);
    assert_eq!(groups(&cache_update("")), [vec![0], vec![1], vec![2], vec![3]]);
}
