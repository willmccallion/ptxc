//! The features of kernels whose work and traffic are known.

use crate::{add, lowered, matmul, target};
use ptxc_core::DType;
use ptxc_cost_model::{KernelFeatures, kendall_tau};
use ptxc_target::{BlockCount, Limits, RegisterCount, SmLimits, SmemBytes};
use ptxc_testkit::softmax_sum::{Attention, at_key_steps, flash, typed_attention};

fn features(kernel: &ptxc_loop::LoweredKernel) -> KernelFeatures {
    KernelFeatures::of(kernel, target().limits())
}

#[test]
fn an_elementwise_add_does_one_operation_and_moves_three_words_a_thread() {
    // 1024 elements over 4 blocks of 256 threads, each thread one.
    let found = features(&lowered(&add(1024)));

    assert_eq!(found.flops, 1024.0);
    assert_eq!(found.global_bytes, 1024.0 * 3.0 * 4.0);
    assert_eq!((found.shared_bytes, found.local_bytes, found.vectorized), (0.0, 0.0, 0.0));
    assert_eq!((found.blocks, found.threads_per_block), (4.0, 256.0));
    assert_eq!((found.registers_per_thread, found.smem_bytes), (24.0, 0.0));
    assert_eq!(found.tensor_flops, 0.0);
}

#[test]
fn a_guarded_body_counts_for_every_thread_launched() {
    // 1000 elements still launch 4 blocks of 256: the guard's body counts
    // as taken, an upper bound.
    let found = features(&lowered(&add(1000)));

    assert_eq!(found.flops, 1024.0);
    assert_eq!(found.global_bytes, 1024.0 * 3.0 * 4.0);
}

#[test]
fn a_product_on_cuda_cores_counts_its_traffic_through_each_memory() {
    // 64 by 64 by 32 on CUDA cores: one block of 16 by 16 threads, 4 by 4
    // outputs a thread, the whole depth staged at once.
    let found = features(&lowered(&matmul(DType::F32, [64, 64, 32])));

    assert_eq!(found.flops, 2.0 * 64.0 * 64.0 * 32.0);
    assert_eq!(found.tensor_flops, 0.0);
    // Each operand read once and the output written once, 4 bytes each.
    assert_eq!(found.global_bytes, f64::from((64 * 32 * 2 + 64 * 64) * 4));
    // The tiles stored once, then 4 + 4 fragment elements read a thread per
    // step of depth.
    assert_eq!(found.shared_bytes, f64::from((64 * 32 * 2 + 256 * 32 * 8) * 4));
    // Per thread and step of depth: 16 accumulators read and written and
    // their 16 pairs of fragment reads, and 8 fragment elements stored;
    // then 16 accumulators zeroed and 16 read out.
    let per_thread = 32 * (16 * 4 + 8) + 16 * 2;
    assert_eq!(found.local_bytes, f64::from(256 * per_thread * 4));
    // All but the output's 16 KiB moves in 16-byte runs: the tiles by
    // cp.async, the fragments by vector loads (D97).
    let moved = found.global_bytes + found.shared_bytes;
    assert_eq!(found.vectorized, (moved - f64::from(64 * 64 * 4)) / moved);
    // 24 registers of indices, the 16 accumulators and 16 + 16 fragment
    // elements.
    assert_eq!(found.registers_per_thread, 72.0);
    assert_eq!(found.smem_bytes, 49_152.0);
}

#[test]
fn a_product_of_unaligned_depth_counts_as_the_aligned_one_but_copies_singly() {
    // Depth 31: the guarded copies and the unswitched loop count as taken,
    // an upper bound; rows of 31 copy one element at a time.
    let aligned = features(&lowered(&matmul(DType::F32, [64, 64, 32])));
    let found = features(&lowered(&matmul(DType::F32, [64, 64, 31])));

    assert_eq!(found.flops, aligned.flops);
    assert_eq!(
        (found.global_bytes, found.shared_bytes),
        (aligned.global_bytes, aligned.shared_bytes)
    );
    assert_eq!(found.local_bytes, aligned.local_bytes);
    // The output and `a`'s copies, read from global and written to shared.
    let moved = found.global_bytes + found.shared_bytes;
    let scalar = f64::from(64 * 64 * 4 + 2 * 64 * 32 * 4);
    assert_eq!(found.vectorized, (moved - scalar) / moved);
}

#[test]
fn a_product_on_tensor_cores_counts_its_mma_work_and_traffic() {
    // 128 by 128 by 64 in f16: 4 blocks of 64 by 64, 4 warps each, every
    // block reading its rows of `a` and columns of `b` whole.
    let found = features(&lowered(&matmul(DType::F16, [128, 128, 64])));

    assert_eq!(found.tensor_flops, 2.0 * 128.0 * 128.0 * 64.0);
    assert_eq!(found.flops, 0.0);
    let operands = f64::from(4 * 2 * 64 * 64 * 2);
    let output = f64::from(128 * 128 * 4);
    assert_eq!(found.global_bytes, operands + output);
    // The tiles stored by cp.async once, then each warp's 2 + 4 fragments
    // loaded at each of the 4 steps of 16; and the output staged through
    // shared memory, stored there once and read back once (D151).
    let fragments = f64::from(4 * 4 * 4 * (2 * 16 * 16 + 4 * 16 * 8) * 2);
    assert_eq!(found.shared_bytes, operands + fragments + output + output);
    // Each output element passes through a run's accumulators and outputs,
    // each written and read once.
    assert_eq!(found.local_bytes, 4.0 * output);
    // The cp.async copies, read from global and written to shared, run
    // 8 elements each, and the staged output's reads and stores 4; the
    // fragment loads and the staged output's stores to shared don't.
    let moved = found.global_bytes + found.shared_bytes;
    assert_eq!(found.vectorized, 2.0 * (operands + output) / moved);
    // A lane's share of 8 accumulators of 16 by 8 in f32 and 2 + 4
    // operand fragments in f16, and a run's 4 accumulators and 4 outputs:
    // 32 + 8 + 8 + 8 registers over the base 24.
    assert_eq!(found.registers_per_thread, 80.0);
}

#[test]
fn an_sm_holds_as_many_blocks_as_its_tightest_limit_allows() {
    // 256 threads, 72 registers a thread and 48 KiB of shared memory a
    // block: shared memory allows 2, registers 3, threads 6.
    let tiled = lowered(&matmul(DType::F32, [64, 64, 32]));
    let limits = *target().limits();
    let with_sm = |sm: SmLimits| Limits { sm, ..limits };
    let plenty = SmLimits { smem: SmemBytes::new(1 << 20), ..limits.sm };
    let blocks = |limits: &Limits| KernelFeatures::of(&tiled, limits).blocks_per_sm;

    assert_eq!(blocks(&limits), 2.0);
    assert_eq!(blocks(&with_sm(plenty)), 3.0);
    assert_eq!(
        blocks(&with_sm(SmLimits { registers: RegisterCount::new(1 << 20), ..plenty })),
        6.0
    );
    assert_eq!(blocks(&with_sm(SmLimits { blocks: BlockCount::new(1), ..plenty })), 1.0);
    assert_eq!(features(&lowered(&add(1024))).blocks_per_sm, 6.0);
}

#[test]
fn features_list_in_a_fixed_order() {
    let found = features(&lowered(&add(1024)));

    let listed = found.to_vec();

    assert_eq!(listed.len(), 11);
    assert_eq!((listed[0], listed[7]), (found.flops, found.blocks));
}

#[test]
fn tau_of_a_model_that_orders_like_the_measurements_is_one() {
    assert_eq!(kendall_tau(&[3.0, 1.0, 2.0], &[30.0, 10.0, 20.0]), Some(1.0));
}

/// FlashAttention-2's kernel of 16 rows, 32 keys in two steps of 16, and 8
/// output elements, on one warp. Per lane and key step: 4 elements of each
/// score tile scaled (1 op) and exponentiated (2), each row reduction of a
/// tile its 4 elements and 2 shuffles, half an element of each per-row
/// update (2 ops for the shift and the rescale, 1 for the total), the
/// output's 4 elements rescaled, and the 8 halves packed: 62.5. The
/// epilogue divides the output's 4 elements: 129 a lane in all.
#[test]
fn flash_attention_counts_each_lane_s_part_of_its_fragment_math() {
    let extents = Attention { rows: 16, keys: 32, depth: 16, width: 8 };
    let compute = typed_attention(extents, false, DType::F16);
    let kernel = flash(&compute, at_key_steps).validate(&target()).unwrap().lower();

    let found = features(&kernel);

    assert_eq!(found.flops, 129.0 * 32.0);
    assert_eq!(found.tensor_flops, 2.0 * 3.0 * 2.0 * 16.0 * 8.0 * 16.0);
}
