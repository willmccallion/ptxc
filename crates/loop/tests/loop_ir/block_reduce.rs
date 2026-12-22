//! Reductions shared by whole warps along `threadIdx.x`: each warp
//! combines its lanes by shuffles, the warps meet once in shared memory,
//! and every warp combines their results by shuffles.

use crate::interp::{argmax, int_reduction, ints, run_default, target, tensor};
use crate::schedule_support::open;
use proptest::prelude::{Just, Strategy, any, prop_oneof};
use ptxc_loop::{
    ComputeDef, Primitive, Schedule, SplitFactor, ThreadAxis, TieBreak, Validated, print_kernel,
    run, verify,
};
use ptxc_testkit::golden;
use std::sync::Arc;

/// Where the reduction's rows run.
#[derive(Clone, Copy, Debug)]
enum Rows {
    /// One to a block.
    OverBlocks,
    /// In turn, outside the reduction, the warps' slots reused by each.
    InTurn,
}

/// `compute`'s last loop split across `lanes` threads on `threadIdx.x`,
/// its other loops placed as `rows` says.
fn block_reduced(compute: &Arc<ComputeDef>, lanes: u64, rows: Rows) -> Schedule<Validated> {
    let (mut schedule, nest) = open(compute);
    let split = vec![SplitFactor::new(lanes).unwrap()];
    let parts = schedule.split(*nest.last().unwrap(), split).unwrap();
    schedule.apply(Primitive::Bind { loop_: parts[1], axis: ThreadAxis::ThreadX }).unwrap();
    match rows {
        Rows::OverBlocks => {
            let rows = Primitive::Bind { loop_: nest[0], axis: ThreadAxis::BlockX };
            schedule.apply(rows).unwrap();
        }
        Rows::InTurn => {}
    }
    schedule.validate(&target()).unwrap()
}

fn rows() -> impl Strategy<Value = Rows> {
    prop_oneof![Just(Rows::OverBlocks), Just(Rows::InTurn)]
}

/// Whole warps, which combine by shuffles, and lane counts that are not,
/// which keep the shared tree.
fn lanes() -> impl Strategy<Value = u64> {
    prop_oneof![Just(64_u64), Just(96), Just(128), Just(256), Just(48), Just(80)]
}

#[test]
fn whole_warps_meet_once_in_shared_memory() {
    let compute = int_reduction([2, 3, 200]);

    let kernel = block_reduced(&compute, 64, Rows::OverBlocks).lower();

    verify(&kernel).unwrap();
    golden::check("lower/block_reduce.txt", &print_kernel(&kernel)).unwrap();
}

proptest::proptest! {
    #![proptest_config(crate::cases(64))]

    /// A sum shared by whole warps gives the default schedule's result
    /// exactly, whether threads have several elements each or some none.
    #[test]
    fn a_sum_across_whole_warps_agrees(
        depth in 1_u64..=600,
        lanes in lanes(),
        rows in rows(),
        data in proptest::collection::vec(-1000_i32..=1000, 2 * 3 * 600),
    ) {
        let compute = int_reduction([2, 3, depth]);
        let count = usize::try_from(6 * depth).unwrap();
        let input = tensor(&[2, 3, depth], data[..count].to_vec());
        let expected = run_default(&compute, std::slice::from_ref(&input)).unwrap();

        let actual = run(&block_reduced(&compute, lanes, rows).lower(), &[input]).unwrap();

        proptest::prop_assert_eq!(ints(&actual[0]), ints(&expected[0]));
    }

    /// An arg-reduction shared by whole warps finds the same position,
    /// ties and NaNs included.
    #[test]
    fn an_argmax_across_whole_warps_agrees(
        columns in 1_u64..=300,
        lanes in lanes(),
        rows in rows(),
        values in proptest::collection::vec(prop_oneof![
            (-3_i16..=3).prop_map(f32::from),
            Just(f32::NAN),
            Just(f32::NEG_INFINITY),
        ], 900),
        last in any::<bool>(),
    ) {
        let tie = if last { TieBreak::Last } else { TieBreak::First };
        let compute = argmax(3, columns, tie);
        let count = usize::try_from(3 * columns).unwrap();
        let input = tensor(&[3, columns], values[..count].to_vec());
        let expected = run_default(&compute, std::slice::from_ref(&input)).unwrap();

        let actual = run(&block_reduced(&compute, lanes, rows).lower(), &[input]).unwrap();

        proptest::prop_assert_eq!(ints(&actual[0]), ints(&expected[0]));
    }
}
