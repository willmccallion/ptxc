//! A tensorized product's output staged through shared memory and drained
//! by the block's threads in runs of adjacent elements (D151).

use crate::interp::{floats, target};
use crate::tensorize::{product, tensorized};
use proptest::prelude::*;
use ptxc_core::{DType, Dim, HostTensor};
use ptxc_loop::{
    ComputeDef, LoweredKernel, Open, Primitive, Schedule, ScheduleError, StagingError, TileOrder,
    TraceError, TraceErrorKind, parse_trace, print_kernel, print_schedule, print_trace, run,
};
use ptxc_target::{MmaInstruction, MmaShape};
use ptxc_testkit::golden;
use ptxc_testkit::tensorized::{
    self, Blocks, Epilogue, Layout, ONE_TILE, TileLoops, epilogue_product, exact_inputs,
};
use std::sync::Arc;

/// `sm_89`'s m16n8k32 on i8, accumulating in i32.
fn i8_instruction() -> MmaInstruction {
    let shape = MmaShape { m: Dim::new(16), n: Dim::new(8), k: Dim::new(32) };
    target().mma_instruction(shape, DType::I8, DType::I32).unwrap()
}

/// `compute`'s staged kernel and its serial one, both lowered.
fn staged_and_serial(compute: &Arc<ComputeDef>, schedule: Schedule<Open>) -> [LoweredKernel; 2] {
    let staged = schedule.validate(&target()).unwrap().lower();
    let serial = Schedule::new(Arc::clone(compute)).validate(&target()).unwrap().lower();
    [staged, serial]
}

/// Each kernel's first output on `inputs`.
fn outputs(kernels: &[LoweredKernel; 2], inputs: &[HostTensor]) -> [HostTensor; 2] {
    kernels.each_ref().map(|kernel| run(kernel, inputs).unwrap().swap_remove(0))
}

/// `compute` tensorized as `layout`, its output staged.
fn staged(compute: &Arc<ComputeDef>, layout: Layout) -> Schedule<Open> {
    let mut schedule = tensorized(compute, layout);
    schedule.apply(Primitive::StageOutput).unwrap();
    schedule
}

#[test]
fn a_staged_output_shares_the_largest_staged_tile_after_its_last_copies() {
    // Two warps of 2 by 1 tiles: 32 rows of 8 f32 columns, each followed
    // by 4 words, fit the 64 by 16 f16 tile of `a`.
    let compute = product([32, 16, 32], TileOrder::RowMajor);
    let layout =
        Layout { tiles: [2, 1], warps: 2, blocks: Blocks::Bound, tile_loops: TileLoops::Unrolled };

    let kernel = staged(&compute, layout).validate(&target()).unwrap().lower();

    assert_eq!(kernel.smem().get(), (64 * 16 + 16 * 8) * 2);
    golden::check("staged_output.txt", &print_kernel(&kernel)).unwrap();
}

#[test]
fn staging_needs_a_tensorized_nest_and_happens_once() {
    let compute = product([16, 8, 16], TileOrder::RowMajor);
    let mut untensorized = Schedule::new(Arc::clone(&compute));

    let refused = untensorized.apply(Primitive::StageOutput);
    let twice = staged(&compute, ONE_TILE).apply(Primitive::StageOutput);

    assert_eq!(refused, Err(ScheduleError::Staging(StagingError::Untensorized)));
    assert_eq!(twice, Err(ScheduleError::AlreadyStagedOutput));
}

#[test]
fn a_run_that_does_not_divide_the_columns_is_refused_by_validation() {
    // Four f32 columns a run; six columns.
    let compute = product([16, 6, 16], TileOrder::RowMajor);

    let refused = staged(&compute, ONE_TILE).validate(&target()).unwrap_err();

    assert_eq!(refused, ScheduleError::Staging(StagingError::Run { run: Dim::new(4) }));
}

#[test]
fn a_staged_schedule_prints_its_step_and_replays() {
    let compute = product([32, 16, 32], TileOrder::RowMajor);
    let schedule = staged(&compute, ONE_TILE);

    let replayed = Schedule::replay(Arc::clone(&compute), schedule.trace()).unwrap();

    let printed = print_schedule(&schedule);
    assert!(printed.contains("  stage_output\n"), "{printed}");
    assert_eq!(print_schedule(&replayed), printed);
    let lower =
        |schedule: Schedule<Open>| print_kernel(&schedule.validate(&target()).unwrap().lower());
    assert_eq!(lower(replayed), lower(schedule));
}

#[test]
fn an_epilogue_reads_runs_of_what_steps_along_them_and_the_rest_per_element() {
    // The residual and the column's value step along a run; the row's
    // value does not.
    let compute = epilogue_product(i8_instruction(), [40, 32, 64], Epilogue::Biased);
    let layout =
        Layout { tiles: [2, 2], warps: 2, blocks: Blocks::Bound, tile_loops: TileLoops::Unrolled };
    let mut schedule = tensorized::tensorized(&compute, layout, i8_instruction());
    schedule.apply(Primitive::StageOutput).unwrap();

    let kernels = staged_and_serial(&compute, schedule);

    let [staged, serial] = outputs(&kernels, &exact_inputs(&compute));
    assert_eq!(staged.data().to_le_bytes(), serial.data().to_le_bytes());
    let text = print_kernel(&kernels[0]);
    assert_eq!(text.matches("alloc %staged_in").count(), 2, "{text}");
    golden::check("staged_epilogue.txt", &text).unwrap();
}

#[test]
fn one_warp_s_rows_drain_at_a_time_where_both_warps_would_not_fit() {
    // 320 f32 columns: both warps' 32 rows fit neither `a`'s tile nor the
    // rest of a block's 48 KiB beside the tiles, one warp's 16 rows do.
    let compute = product([32, 320, 16], TileOrder::RowMajor);
    let layout =
        Layout { tiles: [1, 40], warps: 2, blocks: Blocks::Bound, tile_loops: TileLoops::Unrolled };

    let kernels = staged_and_serial(&compute, staged(&compute, layout));

    assert!(print_kernel(&kernels[0]).contains("_chunk in 2"));
    let [staged, serial] = outputs(&kernels, &exact_inputs(&compute));
    assert_eq!(floats(&staged), floats(&serial));
}

#[test]
fn an_epilogue_that_gathers_is_not_staged() {
    let compute = epilogue_product(i8_instruction(), [16, 16, 32], Epilogue::Gathered);
    let mut schedule = tensorized::tensorized(&compute, ONE_TILE, i8_instruction());
    schedule.apply(Primitive::StageOutput).unwrap();

    let refused = schedule.validate(&target()).unwrap_err();

    assert_eq!(refused, ScheduleError::Staging(StagingError::Gathers));
}

#[test]
fn a_staged_trace_reads_back_from_its_text_and_takes_no_arguments() {
    let compute = product([32, 16, 32], TileOrder::RowMajor);
    let schedule = staged(&compute, ONE_TILE);
    let text = print_trace(&schedule);

    let read = parse_trace(Arc::clone(&compute), &text).unwrap();
    let extra = parse_trace(Arc::clone(&compute), &format!("{text}stage_output now\n"));

    assert_eq!(read.trace(), schedule.trace());
    let line = text.lines().count() + 1;
    let malformed = TraceError { line, kind: TraceErrorKind::Malformed("now".to_owned()) };
    assert_eq!(extra.err(), Some(malformed));
}

proptest! {
    #![proptest_config(crate::cases(32))]

    /// Any extents whose columns a run of four divides, tiles per warp,
    /// warps per block, block loops, tile loops and storage of `b` give the
    /// serial schedule's result exactly.
    #[test]
    fn a_staged_product_matches_the_serial_product(
        (rows, runs, depth) in (1_u64..=40, 1_u64..=6, 1_u64..=48),
        tiles in [1_u64..=2, 1_u64..=2],
        warps in 1_u64..=2,
        serial_blocks in any::<bool>(),
        unrolled in any::<bool>(),
        b_order in prop_oneof![Just(TileOrder::RowMajor), Just(TileOrder::Transposed)],
    ) {
        let compute = product([rows, 4 * runs, depth], b_order);
        let blocks = if serial_blocks { Blocks::Serial } else { Blocks::Bound };
        let tile_loops = if unrolled { TileLoops::Unrolled } else { TileLoops::Rolled };
        let layout = Layout { tiles, warps, blocks, tile_loops };
        let inputs = exact_inputs(&compute);

        let lowered = staged(&compute, layout).validate(&target()).unwrap().lower();
        let serial = Schedule::new(Arc::clone(&compute)).validate(&target()).unwrap().lower();

        prop_assert!(print_kernel(&lowered).contains("%staged"));
        let [staged_out, serial_out] = [lowered, serial].map(|kernel| floats(&run(&kernel, &inputs).unwrap()[0]));
        prop_assert_eq!(staged_out, serial_out);
    }
}
