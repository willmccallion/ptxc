//! How much of a block's shared memory the default attention tiles take.

use crate::scheduled;
use ptxc_core::DType;
use ptxc_testkit::softmax_sum::{Attention, typed_attention};

#[test]
fn a_wide_heads_keys_are_staged_a_step_ahead_beside_its_queries_held_once() {
    let wide = Attention { rows: 64, keys: 128, depth: 128, width: 128 };

    let (text, _) = scheduled(typed_attention(wide, false, DType::Bf16));

    // Q's 64 by 128 tile once, and K's and V's 32 by 128 twice each.
    let bytes = (64 * 128 + 2 * 2 * 32 * 128) * 2;
    assert!(text.contains(&format!("smem {bytes}\n")), "{text}");
}
