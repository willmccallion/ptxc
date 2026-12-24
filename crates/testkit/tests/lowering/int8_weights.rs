//! Products by int8 weights widened to bf16 and scaled after their sums
//! (D171): one kernel, which computes what the graph gives.

use ptxc_core::float::Bf16;
use ptxc_core::{DType, Dim, Evaluate, HostTensor, Shape, TensorData};
use ptxc_interp::Interpreter;
use ptxc_loop::LoweredKernel;
use ptxc_target::ThreadsPerBlock;
use ptxc_testkit::compare::{Tolerance, compare};
use ptxc_testkit::lowered::run_lowered;
use ptxc_testkit::tensorized::exact_tensor;

/// Weights stored with their columns innermost.
const BY_DEPTH: &str = "\
graph(%x: bf16[ROWS, 48], %w: i8[48, 40], %s: bf16[40]) {
  %0 = cast<to=bf16> %w : bf16[48, 40]
  %1 = matmul %x, %0 : bf16[ROWS, 40]
  %2 = mul %1, %s : bf16[ROWS, 40]
  return %2
}
";

/// Weights stored with their depth innermost.
const BY_COLUMN: &str = "\
graph(%x: bf16[ROWS, 48], %w: i8[40, 48], %s: bf16[40]) {
  %0 = transpose<permutation=[1, 0]> %w : i8[48, 40]
  %1 = cast<to=bf16> %0 : bf16[48, 40]
  %2 = matmul %x, %1 : bf16[ROWS, 40]
  %3 = mul %2, %s : bf16[ROWS, 40]
  return %3
}
";

fn shape(dims: &[u64]) -> Shape {
    Shape::new(dims.iter().copied().map(Dim::new).collect()).unwrap()
}

/// `rows` rows, the weights, and a power of two for each column, so every
/// result is exact.
fn inputs(rows: u64, weights: [u64; 2]) -> [HostTensor; 3] {
    let scales = (0..40_u8).map(|at| Bf16::from_f32([0.5, 2.0, 0.25][usize::from(at % 3)]));
    [
        exact_tensor(DType::Bf16, shape(&[rows, 48]), 0),
        exact_tensor(DType::I8, shape(&weights), 1),
        HostTensor::new(shape(&[40]), TensorData::Bf16(scales.collect())).unwrap(),
    ]
}

/// The kernels `text`'s graph of `rows` rows becomes, once their output
/// matches the reference's exactly.
fn kernels(text: &str, rows: u64, weights: [u64; 2]) -> Vec<LoweredKernel> {
    let graph = ptxc_graph::text::parse(&text.replace("ROWS", &rows.to_string()), &[]).unwrap();
    let inputs = inputs(rows, weights);
    let expected = Interpreter::new(&graph).evaluate(&inputs).unwrap();
    let mut kernels = Vec::new();
    let actual = run_lowered(graph, &inputs, |kernel, arguments| {
        kernels.push(kernel.clone());
        ptxc_loop::run(kernel, arguments)
    })
    .unwrap();
    compare(&actual[0], &expected[0], Tolerance::Exact).unwrap();
    kernels
}

#[test]
fn a_product_of_many_rows_is_one_kernel_on_tensor_cores() {
    for (text, weights) in [(BY_DEPTH, [48, 40]), (BY_COLUMN, [40, 48])] {
        let kernels = kernels(text, 70, weights);

        assert_eq!(kernels.len(), 1, "{text}");
        assert!(kernels[0].multiplies_on_tensor_cores(), "{text}");
    }
}

#[test]
fn a_product_of_one_row_is_one_kernel() {
    for (text, weights) in [(BY_DEPTH, [48, 40]), (BY_COLUMN, [40, 48])] {
        assert_eq!(kernels(text, 1, weights).len(), 1, "{text}");
    }
}

#[test]
fn a_product_of_one_row_scaled_as_it_is_stored_sums_each_column_on_a_warp() {
    let kernels = kernels(BY_COLUMN, 1, [40, 48]);

    let threads = kernels[0].launch().block.map(ThreadsPerBlock::get);
    assert_eq!(threads, [32, 4, 1]);
    assert_eq!(kernels[0].smem().get(), 0, "its lanes combine through registers");
}
