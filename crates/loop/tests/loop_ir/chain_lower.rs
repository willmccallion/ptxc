//! A chain lowered to one kernel: the root computes what the stages run
//! as kernels of their own compute, bit for bit, wherever its stages are
//! computed.

use crate::chain::{COLUMNS, ROWS, row_mean};
use crate::chain_validate::{bind, split_lanes, sum_across_lanes};
use crate::compute_at::{normalized, normalizing, rooted, row_variance};
use crate::interp::{floats, run_default, target, tensor};
use ptxc_core::{HostTensor, Idx};
use ptxc_loop::{
    ChainSchedule, ChainStageId, LoopId, Open, Schedule, SplitFactor, ThreadAxis, print_kernel, run,
};
use ptxc_testkit::golden;
use std::slice;

/// Rows whose mean and squared deviations are small integers, so every sum
/// is exact in any order: each row's mean plus deviations summing to zero.
fn rows() -> HostTensor {
    let means = [-1.0_f32, 2.0, 5.0, 8.0];
    let deviations = [0.0, 2.0, -2.0, 4.0, -4.0, 0.0];
    let values: Vec<f32> = means
        .iter()
        .flat_map(|mean| deviations.iter().map(move |deviation| mean + deviation))
        .collect();
    tensor(&[ROWS, COLUMNS], values)
}

/// The normalized rows, each stage run as a kernel of its own.
fn stage_by_stage(x: &HostTensor) -> Vec<f32> {
    let mean = run_default(&row_mean(ROWS), slice::from_ref(x)).unwrap().remove(0);
    let variance = run_default(&row_variance(), &[x.clone(), mean.clone()]).unwrap().remove(0);
    let normalized = run_default(&normalized(), &[x.clone(), mean, variance]).unwrap();
    floats(&normalized[0])
}

/// `chain` validated, lowered and run on `x`.
fn fused(chain: ChainSchedule<Open>, x: &HostTensor) -> Vec<f32> {
    let kernel = chain.validate(&target()).unwrap().lower();
    let outputs = run(&kernel, slice::from_ref(x)).unwrap_or_else(|error| {
        panic!("{error}\n{}", print_kernel(&kernel));
    });
    floats(&outputs[0])
}

/// The normalizing chain with its root shaped by `shape`, which returns the
/// loop the variance and then the mean are computed at, each shaped by
/// `stage`.
fn normalizing_at(
    shape: impl FnOnce(&mut Schedule<Open>) -> LoopId,
    stage: impl Fn(&mut Schedule<Open>),
) -> ChainSchedule<Open> {
    let (mut chain, at) = rooted(&normalizing(), shape);
    for read in [1, 0] {
        stage(chain.compute_at(ChainStageId::new(read), at).unwrap());
    }
    chain
}

fn bits(values: &[f32]) -> Vec<u32> {
    values.iter().map(|value| value.to_bits()).collect()
}

#[test]
fn a_block_per_row_summing_across_its_threads_matches_the_stages_run_apart() {
    let x = rows();
    let chain = normalizing_at(
        |root| {
            let row = root.loops().nest()[0];
            bind(root, row, ThreadAxis::BlockX);
            let [_, lanes] = split_lanes(root, 1);
            bind(root, lanes, ThreadAxis::ThreadX);
            row
        },
        sum_across_lanes,
    );
    let kernel = chain.clone().validate(&target()).unwrap().lower();

    golden::check("lower/chain_block_per_row.txt", &print_kernel(&kernel)).unwrap();
    assert_eq!(bits(&fused(chain, &x)), bits(&stage_by_stage(&x)));
}

#[test]
fn stages_computed_at_a_serial_row_loop_run_in_each_of_its_iterations() {
    let x = rows();
    let chain = normalizing_at(|root| root.loops().nest()[0], |_| {});

    let kernel = chain.clone().validate(&target()).unwrap().lower();

    golden::check("lower/chain_serial_rows.txt", &print_kernel(&kernel)).unwrap();
    assert_eq!(bits(&fused(chain, &x)), bits(&stage_by_stage(&x)));
}

#[test]
fn a_block_of_rows_inside_a_serial_loop_computes_its_rows_together() {
    // Rows split into 2 serial steps of 2 blocks, each block's row summed
    // across its threads.
    let x = rows();
    let chain = normalizing_at(
        |root| {
            let rows = root.loops().nest()[0];
            let parts = root.split(rows, vec![SplitFactor::new(2).unwrap()]).unwrap();
            bind(root, parts[1], ThreadAxis::BlockX);
            let [_, lanes] = split_lanes(root, 2);
            bind(root, lanes, ThreadAxis::ThreadX);
            parts[1]
        },
        sum_across_lanes,
    );

    assert_eq!(bits(&fused(chain, &x)), bits(&stage_by_stage(&x)));
}

#[test]
fn a_tile_of_rows_per_block_holds_each_row_s_statistics() {
    let x = rows();
    let chain = normalizing_at(
        |root| {
            let rows = root.loops().nest()[0];
            let parts = root.split(rows, vec![SplitFactor::new(2).unwrap()]).unwrap();
            bind(root, parts[0], ThreadAxis::BlockX);
            let [_, lanes] = split_lanes(root, 2);
            bind(root, lanes, ThreadAxis::ThreadX);
            parts[0]
        },
        sum_across_lanes,
    );

    assert_eq!(bits(&fused(chain, &x)), bits(&stage_by_stage(&x)));
}
