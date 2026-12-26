//! Staged inputs held in registers with `cache_local`: where a schedule may hold
//! them, the copies a thread makes from the shared tile, and that holding
//! an input never changes a result.

use crate::cache::{a, agrees_with_default, b, matmul, operands, stage};
use crate::interp::target;
use crate::lower::lower;
use crate::schedule_support::open;
use proptest::prelude::*;
use ptxc_core::Idx;
use ptxc_loop::{
    ComputeDef, LoopId, Open, Primitive, RowPadding, Schedule, ScheduleError, SplitFactor,
    StageCount, TensorName, TensorParamId, ThreadAxis, VarName, print_kernel, print_schedule,
};
use ptxc_testkit::golden;
use std::sync::Arc;

/// The loops of a register-tiled product: the depth's steps and the
/// elements of a step, and a thread's own rows and columns.
struct Nest {
    step: LoopId,
    depth: LoopId,
    rows: LoopId,
    columns: LoopId,
}

/// `compute`, a `matmul`, on blocks of 4 by 4 threads each summing 4 by 4
/// outputs, as CUTLASS's SIMT tiles are: the depth split by `depth`, both
/// operands staged at its steps, and inside each step its elements, then
/// the thread's rows and columns.
fn register_tiled(compute: &Arc<ComputeDef>, depth: u64) -> (Schedule<Open>, Nest) {
    let (mut schedule, nest) = open(compute);
    let factors = |factors: &[u64]| factors.iter().map(|&f| SplitFactor::new(f).unwrap()).collect();
    let i = schedule.split(nest[0], factors(&[4, 4])).unwrap();
    let j = schedule.split(nest[1], factors(&[4, 4])).unwrap();
    let k = schedule.split(nest[2], factors(&[depth])).unwrap();
    let order = vec![i[0], j[0], i[1], j[1], k[0], k[1], i[2], j[2]];
    schedule.apply(Primitive::Reorder { order }).unwrap();
    let binds = [
        (i[0], ThreadAxis::BlockY),
        (j[0], ThreadAxis::BlockX),
        (i[1], ThreadAxis::ThreadY),
        (j[1], ThreadAxis::ThreadX),
    ];
    for (loop_, axis) in binds {
        schedule.apply(Primitive::Bind { loop_, axis }).unwrap();
    }
    stage(&mut schedule, a(), k[0]);
    stage(&mut schedule, b(), k[0]);
    (schedule, Nest { step: k[0], depth: k[1], rows: i[2], columns: j[2] })
}

fn hold(schedule: &mut Schedule<Open>, tensor: TensorParamId, at: LoopId) {
    schedule.apply(Primitive::CacheLocal { tensor, at }).unwrap();
}

/// `register_tiled` with both operands held at each element of a step,
/// and the step's loops unrolled.
pub(crate) fn held(compute: &Arc<ComputeDef>, depth: u64) -> Schedule<Open> {
    let (mut schedule, nest) = register_tiled(compute, depth);
    hold(&mut schedule, a(), nest.depth);
    hold(&mut schedule, b(), nest.depth);
    for loop_ in [nest.depth, nest.rows, nest.columns] {
        schedule.apply(Primitive::Unroll { loop_ }).unwrap();
    }
    schedule
}

#[test]
fn a_thread_copies_the_operands_of_each_step_into_registers_first() {
    let compute = matmul([16, 16, 8]);

    let schedule = held(&compute, 4);

    let printed = print_schedule(&schedule);
    assert!(printed.contains("cache_local a %k.1"), "{printed}");
    golden::check("lower/register_tiled_matmul.txt", &print_kernel(&lower(schedule))).unwrap();
}

#[test]
fn holding_operands_in_registers_keeps_an_overhanging_product() {
    let extents = [37, 45, 70];
    let compute = matmul(extents);
    let mut schedule = held(&compute, 8);
    let stages = StageCount::new(3).unwrap();
    let step = schedule.loops().nest()[4];
    schedule.apply(Primitive::Pipeline { loop_: step, stages }).unwrap();

    agrees_with_default(&compute, schedule, &operands(extents));
}

/// The step's last iteration, alone past the depth's end, runs apart from
/// the loop, so it makes a copy of its own.
#[test]
fn a_last_step_run_apart_copies_what_is_held_at_its_loop() {
    let extents = [3, 5, 22];
    let compute = matmul(extents);
    let held_at_step = |hold_lhs: fn(&mut Schedule<Open>, LoopId)| {
        let (mut schedule, nest) = open(&compute);
        let k = schedule.split(nest[2], vec![SplitFactor::new(4).unwrap()]).unwrap();
        hold_lhs(&mut schedule, k[0]);
        hold(&mut schedule, b(), k[0]);
        schedule
    };

    let serial = held_at_step(|schedule, step| hold(schedule, a(), step));
    let pipelined = held_at_step(|schedule, step| {
        stage(schedule, a(), step);
        let stages = StageCount::new(2).unwrap();
        schedule.apply(Primitive::Pipeline { loop_: step, stages }).unwrap();
    });

    for schedule in [serial, pipelined] {
        agrees_with_default(&compute, schedule, &operands(extents));
    }
}

/// Whether `tensor`'s copy into registers is a vectorized loop in the
/// kernel `schedule` lowers to.
fn copies_vectorized(schedule: Schedule<Open>, tensor: &str) -> bool {
    let printed = print_kernel(&lower(schedule));
    printed
        .lines()
        .any(|line| line.contains(&format!("{tensor}_local_")) && line.contains("vectorize"))
}

#[test]
fn a_run_of_adjacent_aligned_elements_copies_as_one_vectorized_loop() {
    // A thread holds 4 adjacent i32 columns of `b`, 16 aligned bytes, but
    // 4 rows of `a`, a row of the tile apart.
    let compute = matmul([16, 16, 8]);

    let schedule = held(&compute, 4);

    assert!(copies_vectorized(schedule.clone(), "b"));
    assert!(!copies_vectorized(schedule, "a"));
}

#[test]
fn a_box_one_element_deep_copies_its_elements_one_at_a_time() {
    // Steps of one element: a thread holds 4 rows of `a`, each a row of the
    // tile one element long.
    let extents = [16, 16, 8];
    let compute = matmul(extents);

    let schedule = held(&compute, 1);

    assert!(!copies_vectorized(schedule.clone(), "a"));
    agrees_with_default(&compute, schedule, &operands(extents));
}

#[test]
fn rows_padded_off_the_run_s_alignment_copy_shorter_runs() {
    let compute = matmul([16, 16, 8]);
    let padded = |elements| {
        let mut schedule = held(&compute, 4);
        let padding = RowPadding::new(elements).unwrap();
        schedule.apply(Primitive::PadRows { tensor: b(), padding }).unwrap();
        print_kernel(&lower(schedule))
    };

    let [pairs, singles] = [2, 1].map(padded);

    assert!(pairs.contains("for %b_local_1 in 2 vectorize"), "{pairs}");
    assert!(!singles.contains("vectorize"), "{singles}");
}

#[test]
fn a_box_narrower_than_a_run_copies_shorter_runs_however_aligned() {
    // A thread holds one row of `a`'s steps, 2 elements, inside its own
    // rows; the tile's rows are padded to 4, so the box starts 16 bytes
    // aligned but is only 8 long.
    let extents = [16, 16, 8];
    let compute = matmul(extents);
    let (mut schedule, nest) = register_tiled(&compute, 2);
    let threads = schedule.loops().nest()[..4].to_vec();
    let order = [threads, vec![nest.step, nest.rows, nest.depth, nest.columns]].concat();
    schedule.apply(Primitive::Reorder { order }).unwrap();
    let padding = RowPadding::new(2).unwrap();
    schedule.apply(Primitive::PadRows { tensor: a(), padding }).unwrap();
    hold(&mut schedule, a(), nest.rows);

    let printed = print_kernel(&lower(schedule.clone()));

    assert!(printed.contains("for %a_local_0 in 2 vectorize"), "{printed}");
    agrees_with_default(&compute, schedule, &operands(extents));
}

#[test]
fn a_known_input_is_held_in_registers_only_once() {
    let compute = matmul([16, 16, 8]);
    let (mut schedule, nest) = register_tiled(&compute, 4);

    let unknown =
        schedule.apply(Primitive::CacheLocal { tensor: TensorParamId::new(5), at: nest.depth });
    hold(&mut schedule, a(), nest.depth);
    let again = schedule.apply(Primitive::CacheLocal { tensor: a(), at: nest.rows });

    assert_eq!(unknown, Err(ScheduleError::UnknownTensor(TensorParamId::new(5))));
    assert_eq!(again, Err(ScheduleError::AlreadyCachedLocal(TensorName::new("a"))));
}

#[test]
fn an_input_is_held_inside_its_own_tile_s_loop_whatever_another_tile_s_is() {
    // `a` staged at the steps, `b` at each element of a step: holding `a`
    // there is inside its tile's loop, though at `b`'s.
    let extents = [16, 16, 8];
    let compute = matmul(extents);
    let (mut schedule, nest) = open(&compute);
    let k = schedule.split(nest[2], vec![SplitFactor::new(4).unwrap()]).unwrap();
    stage(&mut schedule, a(), k[0]);
    stage(&mut schedule, b(), k[1]);
    hold(&mut schedule, a(), k[1]);

    agrees_with_default(&compute, schedule, &operands(extents));
}

#[test]
fn an_input_is_held_only_inside_the_loop_its_tile_is_staged_at() {
    let compute = matmul([16, 16, 8]);
    let (mut schedule, nest) = register_tiled(&compute, 4);
    hold(&mut schedule, a(), nest.step);

    let validated = schedule.validate(&target()).err();

    let at = VarName::new("k.0");
    assert_eq!(validated, Some(ScheduleError::LocalNotInside { tensor: TensorName::new("a"), at }));
}

#[test]
fn a_loop_bound_or_vectorized_holds_no_input() {
    let compute = matmul([16, 16, 8]);
    let (mut schedule, nest) = register_tiled(&compute, 4);
    schedule.apply(Primitive::Vectorize { loop_: nest.columns }).unwrap();
    let thread = schedule.loops().nest()[3];

    let bound = schedule.apply(Primitive::CacheLocal { tensor: a(), at: thread });
    let vectorized = schedule.apply(Primitive::CacheLocal { tensor: a(), at: nest.columns });

    let rejected = |at: &str| {
        Err(ScheduleError::LocalNotInside { tensor: TensorName::new("a"), at: VarName::new(at) })
    };
    assert_eq!(bound, rejected("j.1"));
    assert_eq!(vectorized, rejected("j.2"));
}

#[test]
fn an_input_held_at_a_loop_later_split_away_is_rejected() {
    let compute = matmul([16, 16, 8]);
    let (mut schedule, nest) = register_tiled(&compute, 4);
    hold(&mut schedule, a(), nest.depth);
    let _parts = schedule.split(nest.depth, vec![SplitFactor::new(2).unwrap()]).unwrap();

    let validated = schedule.validate(&target()).err();

    let at = VarName::new("k.1");
    assert_eq!(validated, Some(ScheduleError::LocalNotInside { tensor: TensorName::new("a"), at }));
}

proptest! {
    #![proptest_config(crate::cases(32))]

    /// Holding either operand, at any loop inside the step, unrolled or
    /// not, never changes a product, even where tiles overhang it.
    #[test]
    fn holding_operands_in_registers_never_changes_a_product(
        extents in [1_u64..=24, 1_u64..=24, 1_u64..=24],
        depth in 1_u64..=6,
        (hold_a, hold_b) in any::<(bool, bool)>(),
        at in 0_usize..3,
        unrolled in any::<bool>(),
    ) {
        let compute = matmul(extents);
        let (mut schedule, nest) = register_tiled(&compute, depth);
        let at = [nest.depth, nest.rows, nest.columns][at];
        for (tensor, held) in [(a(), hold_a), (b(), hold_b)] {
            if held {
                hold(&mut schedule, tensor, at);
            }
        }
        if unrolled {
            for loop_ in [nest.depth, nest.rows, nest.columns] {
                schedule.apply(Primitive::Unroll { loop_ }).unwrap();
            }
        }

        agrees_with_default(&compute, schedule, &operands(extents));
    }
}
