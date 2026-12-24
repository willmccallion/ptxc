//! The rules on shuffles, each broken by hand.

#![allow(clippy::unwrap_used, reason = "test code: a panic is a test failure")]

use super::{VerifyError, verify};
use crate::compute::VarName;
use crate::expr::{ExprArena, ExprId};
use crate::stmt::{Condition, KernelVar, LoweredKernel, Stmt};
use crate::test_kernels::shuffle_kernel;
use ptxc_core::{ByteDType, DType, Idx};
use ptxc_target::ThreadsPerBlock;

#[test]
fn a_shuffle_between_locals_of_a_whole_warp_verifies() {
    let mut warp = shuffle_kernel();
    let shuffle = warp.shuffle(warp.mine, 4);

    assert_eq!(verify(&warp.with(shuffle)), Ok(()));
}

#[test]
fn every_lane_of_a_warp_reaches_a_shuffle() {
    let mut warp = shuffle_kernel();
    let shuffle = warp.shuffle(warp.mine, 4);
    let lane = warp.kernel.exprs.var(crate::expr::VarId::new(0));
    let half = warp.kernel.exprs.constant(16);
    let divergent = Stmt::If {
        condition: Condition { index: lane, bound: half },
        then: Box::new(shuffle),
        otherwise: None,
    };
    let mut partial = shuffle_kernel();
    partial.kernel.launch.block[0] = ThreadsPerBlock::new(48);
    let shuffle = partial.shuffle(partial.mine, 4);

    assert_eq!(verify(&warp.with(divergent)), Err(VerifyError::DivergentWarp));
    assert_eq!(verify(&partial.with(shuffle)), Err(VerifyError::PartialWarp));
}

/// A kernel shuffling only where a count, loaded from the input at the
/// position `at` gives from the lane, is over 1.
fn shuffle_under_a_loaded_count(at: impl Fn(&mut ExprArena, ExprId) -> ExprId) -> LoweredKernel {
    let mut warp = shuffle_kernel();
    let shuffle = warp.shuffle(warp.mine, 4);
    warp.kernel.buffers[warp.input].dtype = ByteDType::holding(DType::I64);
    let lane = warp.kernel.exprs.var(crate::expr::VarId::new(0));
    let index = at(&mut warp.kernel.exprs, lane);
    let var = warp.kernel.vars.push(KernelVar::Loaded(VarName::new("count")));
    let (one, count) = (warp.kernel.exprs.constant(1), warp.kernel.exprs.var(var));
    let condition = Condition { index: one, bound: count };
    let guarded = Stmt::If { condition, then: Box::new(shuffle), otherwise: None };
    warp.kernel.body = Stmt::LoadIndex { var, buffer: warp.input, index, body: Box::new(guarded) };
    warp.kernel
}

#[test]
fn a_loaded_count_is_every_lanes_only_where_its_position_is() {
    let alone = shuffle_under_a_loaded_count(|exprs, _| exprs.constant(0));
    let by_lane = shuffle_under_a_loaded_count(|_, lane| lane);

    // The locals shuffled are not allocated, which is found only once the
    // lanes are known to agree.
    assert!(matches!(verify(&alone), Err(VerifyError::NotAllocated(_))));
    assert_eq!(verify(&by_lane), Err(VerifyError::DivergentWarp));
}

#[test]
fn a_shuffle_moves_only_between_locals_of_one_type() {
    let mut global = shuffle_kernel();
    let from_global = global.shuffle(global.input, 4);
    let mut mixed = shuffle_kernel();
    mixed.kernel.buffers[mixed.mine].dtype = ByteDType::holding(DType::I32);
    let from_ints = mixed.shuffle(mixed.mine, 4);

    let name = global.kernel.buffers()[global.input].name.clone();
    assert_eq!(verify(&global.with(from_global)), Err(VerifyError::ShuffleNotLocal(name)));
    assert!(matches!(verify(&mixed.with(from_ints)), Err(VerifyError::WrongType { .. })));
}
