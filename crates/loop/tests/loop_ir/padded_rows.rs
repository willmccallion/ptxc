//! Staged tiles with padded rows: the schedules padding rejects, that it
//! never changes a result, and that a padded tile's size and copies follow
//! its padded rows.

use crate::cache::{a, agrees_with_default, b, matmul, operands, stage, tiled};
use crate::interp::target;
use crate::lower::lower;
use ptxc_core::{ByteSize, Idx};
use ptxc_loop::{
    Primitive, RowPadding, ScheduleError, SplitFactor, StageCount, TensorName, TensorParamId,
    print_kernel, print_schedule,
};

const fn pad(tensor: TensorParamId, elements: u64) -> Primitive {
    Primitive::PadRows { tensor, padding: RowPadding::new(elements).unwrap() }
}

#[test]
fn a_pipelined_matmul_with_padded_rows_computes_the_same_product() {
    // i32 tiles of 16 by 4 and 4 by 16, their rows padded to 5 and 20.
    let extents = [32, 32, 16];
    let compute = matmul(extents);
    let (mut schedule, [ko, _]) = tiled(&compute, [16, 4]);
    stage(&mut schedule, a(), ko);
    stage(&mut schedule, b(), ko);
    schedule.apply(pad(a(), 1)).unwrap();
    schedule.apply(pad(b(), 4)).unwrap();
    let stages = StageCount::new(2).unwrap();
    schedule.apply(Primitive::Pipeline { loop_: ko, stages }).unwrap();

    let kernel = lower(schedule.clone());

    assert_eq!(kernel.smem().get(), 2 * (16 * 5 + 4 * 20) * 4);
    assert!(print_schedule(&schedule).contains("pad_rows a 1"), "{}", print_schedule(&schedule));
    agrees_with_default(&compute, schedule, &operands(extents));
}

#[test]
fn a_padded_tile_copies_runs_that_divide_its_padded_rows() {
    // `b`'s 4 by 16 i32 tile copies 16-byte runs; rows of 18 hold 8-byte ones.
    let compute = matmul([32, 32, 16]);
    let (mut schedule, [ko, _]) = tiled(&compute, [16, 4]);
    stage(&mut schedule, b(), ko);
    let unpadded = print_kernel(&lower(schedule.clone()));
    schedule.apply(pad(b(), 2)).unwrap();

    let padded = print_kernel(&lower(schedule));

    assert!(unpadded.contains("run 4"), "{unpadded}");
    assert!(padded.contains("run 2") && !padded.contains("run 4"), "{padded}");
}

#[test]
fn only_a_staged_tile_pads_its_rows_and_only_once() {
    let compute = matmul([32, 32, 16]);
    let (mut schedule, [ko, _]) = tiled(&compute, [16, 4]);
    let unstaged = schedule.apply(pad(a(), 1));
    let unknown = schedule.apply(pad(TensorParamId::new(5), 1));
    stage(&mut schedule, a(), ko);
    schedule.apply(pad(a(), 1)).unwrap();
    let again = schedule.apply(pad(a(), 1));

    assert_eq!(unstaged, Err(ScheduleError::PadUnstaged(TensorName::new("a"))));
    assert_eq!(unknown, Err(ScheduleError::UnknownTensor(TensorParamId::new(5))));
    assert_eq!(again, Err(ScheduleError::AlreadyPadded(TensorName::new("a"))));
    assert_eq!(RowPadding::new(0), None);
}

#[test]
fn padded_rows_count_against_a_blocks_shared_memory() {
    // Two stages of i32 tiles of 16 by 160 and 160 by 16 take 40 KiB; with
    // `a`'s rows padded to 256, 52 KiB.
    let compute = matmul([16, 16, 320]);
    let (mut schedule, [ko, _]) = tiled(&compute, [16, 160]);
    stage(&mut schedule, a(), ko);
    stage(&mut schedule, b(), ko);
    let stages = StageCount::new(2).unwrap();
    schedule.apply(Primitive::Pipeline { loop_: ko, stages }).unwrap();
    let unpadded = schedule.clone().validate(&target());
    schedule.apply(pad(a(), 96)).unwrap();

    let padded = schedule.validate(&target()).err();

    assert!(unpadded.is_ok(), "{:?}", unpadded.err());
    let (bytes, limit) =
        (ByteSize::new(2 * (16 * 256 + 160 * 16) * 4), target().limits().block.smem);
    assert_eq!(padded, Some(ScheduleError::SharedTooLarge { bytes, limit }));
}

#[test]
fn a_stage_of_staged_tiles_counts_their_padded_rows() {
    // i32 tiles of 16 by 4 and 4 by 16, their rows padded to 5 and 20.
    let compute = matmul([32, 32, 16]);
    let (mut schedule, [ko, _]) = tiled(&compute, [16, 4]);
    stage(&mut schedule, a(), ko);
    stage(&mut schedule, b(), ko);
    let unpadded = schedule.staged_bytes().unwrap();
    schedule.apply(pad(a(), 1)).unwrap();
    schedule.apply(pad(b(), 4)).unwrap();

    let padded = schedule.staged_bytes().unwrap();

    assert_eq!(unpadded, ByteSize::new((16 * 4 + 4 * 16) * 4));
    assert_eq!(padded, ByteSize::new((16 * 5 + 4 * 20) * 4));
}

#[test]
fn a_stage_of_one_loop_counts_only_the_tiles_staged_at_it() {
    // i32 tiles: `a`'s whole 16-deep rows held outside the steps, `b`'s 4
    // by 16 staged at each.
    let compute = matmul([32, 32, 16]);
    let (mut schedule, [ko, _]) = tiled(&compute, [16, 4]);
    let once = schedule.split(ko, vec![SplitFactor::new(4).unwrap()]).unwrap();
    stage(&mut schedule, a(), once[0]);
    stage(&mut schedule, b(), once[1]);

    let [held, step] = [once[0], once[1]].map(|at| schedule.staged_bytes_at(at).unwrap());

    assert_eq!(held, ByteSize::new(16 * 16 * 4));
    assert_eq!(step, ByteSize::new(4 * 16 * 4));
    assert_eq!(schedule.staged_bytes().unwrap(), ByteSize::new(held.get() + step.get()));
}
