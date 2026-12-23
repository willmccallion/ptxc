//! Quantized products whose output, with its epilogue's residual and bias,
//! drains through shared memory in runs (D151).

use ptxc_core::{DType, Dim, Evaluate, HostTensor, Shape, TensorData};
use ptxc_interp::Interpreter;
use ptxc_testkit::compare::{Tolerance, compare};
use ptxc_testkit::lowered::run_lowered;
use std::cell::Cell;

fn tensor(dims: &[u64], data: TensorData) -> HostTensor {
    HostTensor::new(Shape::new(dims.iter().copied().map(Dim::new).collect()).unwrap(), data)
        .unwrap()
}

#[test]
fn a_quantized_product_with_a_residual_and_a_bias_drains_to_what_its_graph_gives() {
    // 20 rows, a partial tile, and 32 u8 columns, two runs of 16.
    let text = "\
graph(%x: i8[20, 64], %w: i8[64, 32], %r: u8[20, 32], %c: f32[32]) {
  %0 = dequantize<params=[i8, [0.05, 0]], output=f32> %x : f32[20, 64]
  %1 = dequantize<params=[i8, [0.02, 0]], output=f32> %w : f32[64, 32]
  %2 = matmul %0, %1 : f32[20, 32]
  %3 = add %2, %c : f32[20, 32]
  %4 = dequantize<params=[u8, [0.1, 3]], output=f32> %r : f32[20, 32]
  %5 = add %3, %4 : f32[20, 32]
  %6 = relu %5 : f32[20, 32]
  %7 = quantize<params=[u8, [0.08, 0]]> %6 : u8[20, 32]
  return %7
}
";
    let graph = ptxc_graph::text::parse(text, &[]).unwrap();
    let cyclic = |count: u64, period: i64, offset: i64| {
        (0..count).map(move |at| i64::try_from(at).unwrap() % period - offset)
    };
    let inputs = [
        tensor(
            &[20, 64],
            TensorData::I8(cyclic(1280, 23, 11).map(|v| i8::try_from(v).unwrap()).collect()),
        ),
        tensor(
            &[64, 32],
            TensorData::I8(cyclic(2048, 17, 8).map(|v| i8::try_from(v).unwrap()).collect()),
        ),
        tensor(
            &[20, 32],
            TensorData::U8(cyclic(640, 29, 0).map(|v| u8::try_from(v).unwrap()).collect()),
        ),
        tensor(
            &[32],
            TensorData::F32(
                cyclic(32, 7, 3).map(|v| f32::from(i8::try_from(v).unwrap()) * 0.25).collect(),
            ),
        ),
    ];
    let expected = Interpreter::new(&graph).evaluate(&inputs).unwrap();
    let staged = Cell::new(false);

    let actual = run_lowered(graph, &inputs, |kernel, arguments| {
        staged.set(
            staged.get() || kernel.buffers().iter().any(|buffer| buffer.name.as_str() == "staged"),
        );
        ptxc_loop::run(kernel, arguments)
    })
    .unwrap();

    assert!(staged.get(), "no kernel staged its output");
    compare(&actual[0], &expected[0], Tolerance::QUANTIZED).unwrap();
    assert_eq!(actual[0].dtype(), DType::U8);
}
