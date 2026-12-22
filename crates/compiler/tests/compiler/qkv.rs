//! GPT-2's attention block compiled: attention reads Q, K and V where the
//! fused QKV product wrote them, on tensor cores, with no split kernel.

use crate::{compile, compile_unfused};
use ptxc_graph::Graph;
use ptxc_graph::text::parse;

/// One block of GPT-2's attention in f16: the QKV product of 128 positions
/// of 2 heads of 64, split and reshaped to sequence-major heads, causal.
fn qkv_block() -> Graph {
    parse(
        "\
graph(%x: f16[1, 128, 128], %w: f16[128, 384]) {
  %0 = matmul %x, %w : f16[1, 128, 384]
  %1, %2, %3 = split<axis=2, sizes=[128, 128, 128]> %0 : f16[1, 128, 128], f16[1, 128, 128], f16[1, 128, 128]
  %4 = reshape<shape=[1, 128, 2, 64]> %1 : f16[1, 128, 2, 64]
  %5 = reshape<shape=[1, 128, 2, 64]> %2 : f16[1, 128, 2, 64]
  %6 = reshape<shape=[1, 128, 2, 64]> %3 : f16[1, 128, 2, 64]
  %out = attention<layout=sequence_major, mask=none, causality=causal, past=absent, present=absent, nonpad_lengths=absent, scale=0.125, precision=f32> %4, %5, %6 : f16[1, 128, 2, 64]
  return %out
}
",
        &[],
    )
    .unwrap()
}

#[test]
fn attention_reads_the_qkv_product_in_place_on_tensor_cores() {
    let fused = compile(qkv_block()).unwrap();
    let unfused = compile_unfused(qkv_block()).unwrap();

    let names: Vec<String> = fused.kernels().iter().map(|kernel| kernel.name.to_string()).collect();
    assert_eq!(names.len(), 2, "{names:?}");
    // The product's kernel, and attention's, named for every op it reads
    // its operands through.
    assert!(names[0].starts_with("matmul") && names[1].ends_with("attention_5"), "{names:?}");
    let attention =
        fused.kernels().iter().find(|kernel| kernel.name.as_str().contains("attention"));
    assert!(attention.is_some_and(|kernel| kernel.ptx.contains("mma.sync")), "{names:?}");
    assert!(unfused.kernels().len() > fused.kernels().len());
}
