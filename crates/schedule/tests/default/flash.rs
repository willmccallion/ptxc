//! How much of a block's shared memory the default attention tiles take.

use crate::scheduled;
use ptxc_core::DType;
use ptxc_target::{SmVersion, preset};
use ptxc_testkit::softmax_sum::{Attention, typed_attention};

#[test]
fn a_wide_heads_keys_are_staged_a_step_ahead_beside_its_queries_held_once() {
    let wide = Attention { rows: 64, keys: 128, depth: 128, width: 128 };

    let (text, _) = scheduled(typed_attention(wide, false, DType::Bf16));

    // Q's 64 by 128 tile once, and K's and V's 32 by 128 twice each.
    let bytes = (64 * 128 + 2 * 2 * 32 * 128) * 2;
    assert!(text.contains(&format!("smem {bytes}\n")), "{text}");
}

/// The rule and point 128 queries take by default over 128 keys of `depth`
/// elements with values of `width`, once their schedule has validated.
fn default_choice(depth: u64, width: u64) -> (&'static str, Vec<u64>) {
    let target = preset(SmVersion::SM_89).unwrap();
    let extents = Attention { rows: 128, keys: 128, depth, width };
    let compute = typed_attention(extents, false, DType::Bf16);
    let _fits = scheduled(compute.clone());
    let sketch = ptxc_schedule::default_sketch(&compute, &target);
    (sketch.rule(), sketch.default_point(&target).values().to_vec())
}

#[test]
fn wide_heads_take_the_largest_tiles_that_fit_shared_memory() {
    // Tiles of 192-wide heads fill the 48 KiB exactly.
    assert_eq!(default_choice(192, 192), ("flash_attention", vec![4, 32, 2]));
    assert_eq!(default_choice(208, 208), ("flash_attention", vec![4, 16, 2]));
    assert_eq!(default_choice(256, 256), ("flash_attention", vec![4, 16, 2]));
    assert_eq!(default_choice(512, 512), ("flash_attention", vec![1, 16, 2]));
    // Values wider than the keys take their own share.
    assert_eq!(default_choice(64, 1024), ("flash_attention", vec![4, 16, 2]));
}

#[test]
fn heads_too_wide_for_the_smallest_tiles_leave_tensor_cores() {
    assert_eq!(default_choice(1024, 1024).0, "key_warps");
}
