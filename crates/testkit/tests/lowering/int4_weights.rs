//! Products by int4 weights, each times the scale of its block of 32 (D175,
//! D177): one kernel, which computes what the graph gives.

use crate::harness::exact_kernels;
use ptxc_core::{DType, Dim, Shape};
use ptxc_loop::LoweredKernel;
use ptxc_target::ThreadsPerBlock;
use ptxc_testkit::tensorized::exact_tensor;

const DEPTH: u64 = 64;
const COLUMNS: u64 = 40;

/// Weights stored with their columns innermost.
const BY_DEPTH: &str = "\
graph(%x: bf16[ROWS, 64], %w: i4[64, 40]) {
  %0 = dequantize<params=[i4, 0, 32, [MAPS]], output=bf16> %w : bf16[64, 40]
  %1 = matmul %x, %0 : bf16[ROWS, 40]
  return %1
}
";

/// Weights and scales stored with their depth innermost.
const BY_COLUMN: &str = "\
graph(%x: bf16[ROWS, 64], %w: i4[40, 64]) {
  %0 = dequantize<params=[i4, 1, 32, [MAPS]], output=bf16> %w : bf16[40, 64]
  %1 = transpose<permutation=[1, 0]> %0 : bf16[64, 40]
  %2 = matmul %x, %1 : bf16[ROWS, 40]
  return %2
}
";

fn shape(dims: &[u64]) -> Shape {
    Shape::new(dims.iter().copied().map(Dim::new).collect()).unwrap()
}

/// A power of two for each block of weights, so every result is exact.
fn maps() -> String {
    let scales = ["0.5", "2", "0.25", "1", "4"].into_iter().cycle();
    let maps = scales.take(80).map(|scale| format!("[{scale}, 0]"));
    maps.collect::<Vec<_>>().join(", ")
}

/// The kernels `text`'s graph of `rows` rows becomes, exact in what they
/// compute.
fn kernels(text: &str, rows: u64) -> Vec<LoweredKernel> {
    let text = text.replace("ROWS", &rows.to_string()).replace("MAPS", &maps());
    let graph = ptxc_graph::text::parse(&text, &[]).unwrap();
    let weights = if text.contains("transpose") { [COLUMNS, DEPTH] } else { [DEPTH, COLUMNS] };
    let inputs = [
        exact_tensor(DType::Bf16, shape(&[rows, DEPTH]), 0),
        exact_tensor(DType::I4, shape(&weights), 1),
    ];
    exact_kernels(graph, &inputs)
}

#[test]
fn a_product_of_many_rows_is_one_kernel_on_tensor_cores() {
    for text in [BY_DEPTH, BY_COLUMN] {
        let kernels = kernels(text, 70);

        assert_eq!(kernels.len(), 1, "{text}");
        assert!(kernels[0].multiplies_on_tensor_cores(), "{text}");
    }
}

#[test]
fn a_product_of_one_row_is_one_kernel() {
    for text in [BY_DEPTH, BY_COLUMN] {
        assert_eq!(kernels(text, 1).len(), 1, "{text}");
    }
}

#[test]
fn a_product_of_one_row_scaled_as_it_is_stored_sums_each_column_on_a_warp() {
    let kernels = kernels(BY_COLUMN, 1);

    let threads = kernels[0].launch().block.map(ThreadsPerBlock::get);
    assert_eq!(threads, [32, 4, 1]);
    assert_eq!(kernels[0].smem().get(), 0, "its lanes combine through registers");
}
