//! Quantizations moved before the reshapes and transposes they follow, and
//! dropped after dequantizations onto their own grid (D150).

use crate::{graph, run};
use ptxc_core::{Dim, Evaluate, HostTensor, Shape, TensorData};
use ptxc_graph_opt::{FoldQdq, GreedyPartitioner, Partitioner, PassManager, PassReport};
use ptxc_interp::Interpreter;

const CHANGED: PassReport = PassReport { changed: true };
const UNCHANGED: PassReport = PassReport { changed: false };

fn tensor(dims: &[u64], data: TensorData) -> HostTensor {
    HostTensor::new(Shape::new(dims.iter().copied().map(Dim::new).collect()).unwrap(), data)
        .unwrap()
}

/// Checks that the graphs `before` and `after` give the same bytes on
/// `inputs` in the interpreter.
fn assert_same_outputs(before: &str, after: &str, inputs: &[HostTensor]) {
    let bytes = |text| -> Vec<Vec<u8>> {
        let outputs = Interpreter::new(&graph(text)).evaluate(inputs).unwrap();
        outputs.iter().map(|output| output.data().to_le_bytes()).collect()
    };
    assert_eq!(bytes(after), bytes(before));
}

#[test]
fn a_quantization_moves_before_the_reshape_and_transpose_it_follows() {
    let text = "\
graph(%x: f32[2, 6]) {
  %0 = reshape<shape=[2, 3, 2]> %x : f32[2, 3, 2]
  %1 = transpose<permutation=[1, 0, 2]> %0 : f32[3, 2, 2]
  %2 = quantize<params=[i8, [0.05, 3]]> %1 : i8[3, 2, 2]
  return %2
}
";
    // Ties either side of zero, values past both ends of the grid.
    let x = [0.025, 0.075, -0.025, -0.075, 6.4, 100.0, -100.0, 0.0, 1.234, -3.21, 0.125, -6.55];

    let (after, report) = run(&FoldQdq, text);

    let expected = "\
graph(%x: f32[2, 6]) {
  %0 = quantize<params=[i8, [0.05, 3]]> %x : i8[2, 6]
  %1 = reshape<shape=[2, 3, 2]> %0 : i8[2, 3, 2]
  %2 = transpose<permutation=[1, 0, 2]> %1 : i8[3, 2, 2]
  return %2
}
";
    assert_eq!(after, expected);
    assert_eq!(report, CHANGED);
    assert_same_outputs(text, &after, &[tensor(&[2, 6], TensorData::F32(x.to_vec()))]);
}

#[test]
fn a_quantization_of_a_dequantization_onto_its_own_grid_is_its_input() {
    let text = |dtype: &str, grid: &str| {
        format!(
            "\
graph(%x: {dtype}[16, 16]) {{
  %0 = dequantize<params=[{dtype}, {grid}], output=f32> %x : f32[16, 16]
  %1 = reshape<shape=[256]> %0 : f32[256]
  %2 = quantize<params=[{dtype}, {grid}]> %1 : {dtype}[256]
  return %2
}}
"
        )
    };
    let every_i8 = TensorData::I8((i8::MIN..=i8::MAX).collect());
    let every_u8 = TensorData::U8((u8::MIN..=u8::MAX).collect());

    for (dtype, grid, every) in
        [("i8", "[0.05, 3]", every_i8), ("u8", "[0.0076939617, 128]", every_u8)]
    {
        let text = text(dtype, grid);
        let (after, report) = run(&FoldQdq, &text);

        let expected = format!(
            "graph(%x: {dtype}[16, 16]) {{\n  %0 = reshape<shape=[256]> %x : {dtype}[256]\n  return %0\n}}\n"
        );
        assert_eq!(after, expected);
        assert_eq!(report, CHANGED);
        assert_same_outputs(&text, &after, &[tensor(&[16, 16], every)]);
    }
}

#[test]
fn fp8_values_dequantized_and_quantized_onto_their_grid_come_back_exactly() {
    // The extremes, the smallest subnormal and values between.
    let text = "\
graph() {
  %0 = const f8e4m3fn[8] [448.0, -448.0, 0.001953125, -0.5, 1.0, 3.5, 240.0, 0.0]
  %1 = dequantize<params=[f8e4m3fn, [0.5, 0]], output=f32> %0 : f32[8]
  %2 = quantize<params=[f8e4m3fn, [0.5, 0]]> %1 : f8e4m3fn[8]
  return %2
}
";

    let (after, report) = run(&FoldQdq, text);

    assert!(!after.contains("quantize"), "{after}");
    assert_eq!(report, CHANGED);
    assert_same_outputs(text, &after, &[]);
}

#[test]
fn a_requantization_onto_another_grid_or_through_a_narrower_float_stays() {
    let requantized = |dequantized: &str, output: &str, quantized: &str| {
        format!(
            "\
graph(%x: i8[4]) {{
  %0 = dequantize<params=[i8, {dequantized}], output={output}> %x : {output}[4]
  %1 = quantize<params=[i8, {quantized}]> %0 : i8[4]
  return %1
}}
"
        )
    };
    let cases = [
        requantized("[0.05, 3]", "f32", "[0.05, 4]"),
        requantized("[0.05, 3]", "f32", "[0.1, 3]"),
        // f16 rounds (x - z) * s, so dividing back need not land on x.
        requantized("[0.05, 3]", "f16", "[0.05, 3]"),
        // So small a scale makes the dequantized values subnormal.
        requantized("[1e-40, 0]", "f32", "[1e-40, 0]"),
    ];

    for text in &cases {
        let (after, report) = run(&FoldQdq, text);

        assert_eq!(&after, text);
        assert_eq!(report, UNCHANGED);
    }
}

#[test]
fn a_quantization_along_an_axis_or_of_a_movement_read_elsewhere_stays_after_it() {
    // Square, so the grid's axis would fit the wrong axis before it.
    let along_an_axis = "\
graph(%x: f32[3, 3]) {
  %0 = transpose<permutation=[1, 0]> %x : f32[3, 3]
  %1 = quantize<params=[i8, 0, [[0.05, 0], [0.1, 0], [0.2, 0]]]> %0 : i8[3, 3]
  return %1
}
";
    let read_elsewhere = "\
graph(%x: f32[2, 3]) {
  %0 = transpose<permutation=[1, 0]> %x : f32[3, 2]
  %1 = quantize<params=[i8, [0.05, 0]]> %0 : i8[3, 2]
  return %1, %0
}
";

    for text in [along_an_axis, read_elsewhere] {
        let (after, report) = run(&FoldQdq, text);

        assert_eq!(after, text);
        assert_eq!(report, UNCHANGED);
    }
}

#[test]
fn a_product_s_heads_are_quantized_in_its_kernel_and_their_transpose_read_by_the_next() {
    // BERT's attention, a head of two: the query projection's float sum and
    // bias split into heads and quantized, then multiplied by the keys.
    let text = "\
graph(%x: i8[2, 4], %w: i8[4, 4], %k: i8[2, 2, 2]) {
  %0 = dequantize<params=[i8, [0.05, 0]], output=f32> %x : f32[2, 4]
  %1 = dequantize<params=[i8, [0.02, 0]], output=f32> %w : f32[4, 4]
  %2 = matmul %0, %1 : f32[2, 4]
  %9 = const f32[4] [0.5, -0.25, 1.0, 0.125]
  %3 = add %2, %9 : f32[2, 4]
  %10 = reshape<shape=[2, 2, 2]> %3 : f32[2, 2, 2]
  %4 = transpose<permutation=[1, 0, 2]> %10 : f32[2, 2, 2]
  %5 = quantize<params=[i8, [0.01, 0]]> %4 : i8[2, 2, 2]
  %6 = dequantize<params=[i8, [0.01, 0]], output=f32> %5 : f32[2, 2, 2]
  %7 = dequantize<params=[i8, [0.03, 0]], output=f32> %k : f32[2, 2, 2]
  %8 = matmul %6, %7 : f32[2, 2, 2]
  return %8
}
";
    let mut folded = graph(text);

    let _reports = PassManager::standard().run(&mut folded).unwrap();
    let partitioned = GreedyPartitioner.partition(folded).unwrap();

    let groups: Vec<Vec<&str>> = partitioned
        .groups()
        .iter()
        .map(|group| {
            group
                .nodes()
                .iter()
                .map(|&node| partitioned.graph().node(node).unwrap().op().mnemonic())
                .collect()
        })
        .collect();
    assert_eq!(
        groups,
        [vec!["qmatmul", "add", "quantize"], vec!["reshape"], vec!["transpose", "qmatmul"]]
    );
}
