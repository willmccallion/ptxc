use crate::fold_qdq::{assert_matches_unfolded, assert_unchanged, tensor};
use crate::{graph, run};
use ptxc_core::float::Bf16;
use ptxc_core::{DType, HostTensor, TensorData};
use ptxc_graph::Op;
use ptxc_graph_opt::{FoldQdq, PassManager};
use ptxc_testkit::compare::Tolerance;

const VALUES: &str = "[12, -7, 33, -50, 18, 4, 91, -2, -64, 7, 25, -11]";
const BY_COLUMN: &str = "[i8, 1, [[0.5, 0], [0.25, 0], [0.125, 0]]]";
const BY_ROW: &str = "[i8, 0, [[0.5, 0], [0.25, 0], [0.125, 0], [2.0, 0]]]";

fn f32s(dims: &[u64]) -> HostTensor {
    let count: u64 = dims.iter().product();
    let values = (0..u8::try_from(count).unwrap()).map(|k| f32::from(k).mul_add(0.75, -2.0));
    tensor(dims, TensorData::F32(values.collect()))
}

fn in_bf16(values: &HostTensor) -> HostTensor {
    let TensorData::F32(floats) = values.data() else { panic!("f32 values") };
    let halves = floats.iter().copied().map(Bf16::from_f32).collect();
    HostTensor::new(values.shape().clone(), TensorData::Bf16(halves)).unwrap()
}

/// `%x`, `[2, 4]`, times the `[4, 3]` constant `weights` type dequantized on
/// `grid`, all in the float type `float`.
fn product(float: &str, weights: &str, grid: &str) -> String {
    let values = if weights.starts_with('f') {
        "[1.0, -2.0, 0.5, 3.0, -1.5, 2.0, 4.0, -0.25, 1.0, -3.0, 0.75, 6.0]"
    } else if weights == "u8" {
        "[12, 7, 33, 250, 18, 4, 91, 2, 64, 7, 25, 11]"
    } else {
        VALUES
    };
    format!(
        "\
graph(%x: {float}[2, 4]) {{
  %0 = const {weights}[4, 3] {values}
  %1 = dequantize<params={grid}, output={float}> %0 : {float}[4, 3]
  %2 = matmul %x, %1 : {float}[2, 3]
  return %2
}}
"
    )
}

/// The rows of the `[4, 3]` constant weights, dequantized on `grid`, that
/// `%i` picks along `axis`, of `shape`.
fn gathered(axis: usize, grid: &str, shape: &str) -> String {
    format!(
        "\
graph(%i: i64[1, 2]) {{
  %0 = const i8[4, 3] {VALUES}
  %1 = dequantize<params={grid}, output=bf16> %0 : bf16[4, 3]
  %2 = gather<axis={axis}> %1, %i : bf16{shape}
  return %2
}}
"
    )
}

#[test]
fn a_product_by_dequantized_weights_scales_its_sums_for_each_output_channel() {
    let text = product("bf16", "i8", BY_COLUMN);

    let (after, _) = run(&FoldQdq, &text);

    let expected = format!(
        "\
graph(%x: bf16[2, 4]) {{
  %0 = const i8[4, 3] {VALUES}
  %1 = const bf16[3] [0.5, 0.25, 0.125]
  %2 = cast<to=bf16> %0 : bf16[4, 3]
  %3 = matmul %x, %2 : bf16[2, 3]
  %4 = mul %3, %1 : bf16[2, 3]
  return %4
}}
"
    );
    assert_eq!(after, expected);
    let x = in_bf16(&f32s(&[2, 4]));
    assert_matches_unfolded(&after, &text, &[x], Tolerance::for_dtype(DType::Bf16));
}

#[test]
fn weights_on_one_scale_scale_the_product_by_a_scalar() {
    for (weights, grid) in [("i8", "[i8, [0.03, 0]]"), ("u8", "[u8, [0.03, 0]]")] {
        let text = product("f32", weights, grid);

        let (after, _) = run(&FoldQdq, &text);

        assert!(after.contains("const f32[] [0.03]"), "{after}");
        assert!(!after.contains("dequantize"), "{after}");
        assert_matches_unfolded(&after, &text, &[f32s(&[2, 4])], Tolerance::for_dtype(DType::F32));
    }
}

#[test]
fn a_product_keeps_a_dequantization_it_cannot_scale_after() {
    let cases = [
        // Sums of unscaled products may pass f16's largest value.
        ("f16", "i8", BY_COLUMN),
        ("f32", "i8", "[i8, [0.5, 3]]"),
        ("f32", "i8", "[i8, 1, [[0.5, 0], [0.25, 1], [0.125, 0]]]"),
        ("f32", "i8", BY_ROW),
        // bf16 rounds 0.03.
        ("bf16", "i8", "[i8, [0.03, 0]]"),
        ("f32", "f8e4m3fn", "[f8e4m3fn, [0.25, 0]]"),
        ("f32", "i32", "[i32, [0.25, 0]]"),
    ];
    for (float, weights, grid) in cases {
        assert_unchanged(&product(float, weights, grid));
    }
}

#[test]
fn an_embedding_that_is_also_the_output_layer_is_read_as_it_is_stored() {
    let text = format!(
        "\
graph(%i: i64[2]) {{
  %0 = const i8[4, 3] {VALUES}
  %1 = dequantize<params={BY_ROW}, output=bf16> %0 : bf16[4, 3]
  %2 = gather<axis=0> %1, %i : bf16[2, 3]
  %3 = transpose<permutation=[1, 0]> %1 : bf16[3, 4]
  %4 = matmul %2, %3 : bf16[2, 4]
  return %4
}}
"
    );

    let (after, _) = run(&FoldQdq, &text);

    let expected = format!(
        "\
graph(%i: i64[2]) {{
  %0 = const i8[4, 3] {VALUES}
  %1 = const bf16[4, 1] [0.5, 0.25, 0.125, 2.0]
  %2 = const bf16[4] [0.5, 0.25, 0.125, 2.0]
  %3 = gather<axis=0> %0, %i : i8[2, 3]
  %4 = cast<to=bf16> %3 : bf16[2, 3]
  %5 = gather<axis=0> %1, %i : bf16[2, 1]
  %6 = mul %4, %5 : bf16[2, 3]
  %7 = transpose<permutation=[1, 0]> %0 : i8[3, 4]
  %8 = cast<to=bf16> %7 : bf16[3, 4]
  %9 = matmul %6, %8 : bf16[2, 4]
  %10 = mul %9, %2 : bf16[2, 4]
  return %10
}}
"
    );
    assert_eq!(after, expected);
    let indices = tensor(&[2], TensorData::I64(vec![3, 1]));
    assert_matches_unfolded(&after, &text, &[indices], Tolerance::for_dtype(DType::Bf16));
}

#[test]
fn gathered_rows_are_scaled_exactly() {
    let text = gathered(0, BY_ROW, "[1, 2, 3]");

    let (after, _) = run(&FoldQdq, &text);

    assert!(!after.contains("dequantize"), "{after}");
    let indices = tensor(&[1, 2], TensorData::I64(vec![2, -1]));
    assert_matches_unfolded(&after, &text, &[indices], Tolerance::Exact);
}

#[test]
fn a_gather_keeps_a_dequantization_whose_scales_it_cannot_gather_by_row() {
    for (axis, grid, shape) in [
        (1, BY_ROW, "[4, 1, 2]"),
        (1, BY_COLUMN, "[4, 1, 2]"),
        (0, BY_COLUMN, "[1, 2, 3]"),
        (0, "[i8, [0.5, 0]]", "[1, 2, 3]"),
    ] {
        assert_unchanged(&gathered(axis, grid, shape));
    }
}

#[test]
fn an_embedding_keeps_scales_its_type_would_round() {
    // Neither f16 nor bf16 holds 0.03.
    let grid = BY_ROW.replace("2.0", "0.03");
    let rounded = gathered(0, &grid, "[1, 2, 3]");
    let in_f16 = |text: &str| text.replace("bf16", "f16");

    let (exact, _) = run(&FoldQdq, &in_f16(&gathered(0, BY_ROW, "[1, 2, 3]")));

    assert!(!exact.contains("dequantize"), "{exact}");
    assert_unchanged(&rounded);
    assert_unchanged(&in_f16(&rounded));
}

#[test]
fn a_transpose_carries_the_axis_its_weights_scales_vary_along() {
    let text = "\
graph(%x: f32[2, 1, 3]) {
  %0 = const i8[2, 2, 3] [12, -7, 33, -50, 18, 4, 91, -2, -64, 7, 25, -11]
  %1 = dequantize<params=[i8, 0, [[0.5, 0], [0.25, 0]]], output=f32> %0 : f32[2, 2, 3]
  %2 = transpose<permutation=[1, 2, 0]> %1 : f32[2, 3, 2]
  %3 = matmul %x, %2 : f32[2, 1, 2]
  return %3
}
";

    let (after, _) = run(&FoldQdq, text);

    assert!(after.contains("const f32[2] [0.5, 0.25]"), "{after}");
    let x = f32s(&[2, 1, 3]);
    assert_matches_unfolded(&after, text, &[x], Tolerance::for_dtype(DType::F32));
}

#[test]
fn a_transpose_reorders_the_block_scales_of_its_weights() {
    let text = "\
graph(%x: f32[2, 3]) {
  %0 = const i4[4, 3] [5, -7, 3, -5, 1, 4, 7, -2, -6, 7, 2, -1]
  %1 = dequantize<params=[i4, 0, 2, [[0.5, 0], [0.25, 0], [2.0, 0], [4.0, 0], [0.125, 0], [1.0, 0]]], output=f32> %0 : f32[4, 3]
  %2 = transpose<permutation=[1, 0]> %1 : f32[3, 4]
  %3 = matmul %x, %2 : f32[2, 4]
  return %3
}
";

    let (after, _) = run(&FoldQdq, text);

    let transposed = "[i4, 1, 2, [[0.5, 0], [4.0, 0], [0.25, 0], [0.125, 0], [2.0, 0], [1.0, 0]]]";
    assert!(after.contains(transposed), "{after}");
    assert!(after.contains("transpose<permutation=[1, 0]> %0"), "{after}");
    let x = f32s(&[2, 3]);
    assert_matches_unfolded(&after, text, &[x], Tolerance::Exact);
}

#[test]
fn a_transpose_of_values_dequantized_at_run_time_stays_after_them() {
    assert_unchanged(
        "\
graph(%x: i8[2, 4]) {
  %0 = dequantize<params=[i8, [0.5, 0]], output=f32> %x : f32[2, 4]
  %1 = transpose<permutation=[1, 0]> %0 : f32[4, 2]
  return %1
}
",
    );
}

#[test]
fn the_standard_passes_keep_large_weights_in_int8() {
    let zeros = vec!["1"; 128 * 64].join(", ");
    let scales = vec!["[0.5, 0]"; 64].join(", ");
    let text = format!(
        "\
graph(%x: bf16[2, 128]) {{
  %0 = const i8[128, 64] [{zeros}]
  %1 = dequantize<params=[i8, 1, [{scales}]], output=bf16> %0 : bf16[128, 64]
  %2 = matmul %x, %1 : bf16[2, 64]
  return %2
}}
"
    );
    let mut optimized = graph(&text);

    let _reports = PassManager::standard().run(&mut optimized).unwrap();

    let casts_weights = optimized.topological_order().unwrap().into_iter().any(|node| {
        let node = optimized.node(node).unwrap();
        let operand = *node.operands().iter().next().unwrap();
        matches!(node.op(), Op::Cast(_)) && optimized.value(operand).ty().dtype() == DType::I8
    });
    assert!(casts_weights, "the weights were widened");
}
