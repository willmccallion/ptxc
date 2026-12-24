//! Which steps follow which: those whose bytes conflict, in order.

use crate::{NewIndex, sample};
use ptxc_core::{ByteOffset, ByteSize, DType, ElementCount, Idx, IndexVec};
use ptxc_program::{Buffer, BufferId, KernelId, Location, Program, Step, StepIndex};

/// The earlier steps each of `steps` follows, by position. A step reads its
/// first two buffers and writes its third, and buffer `i` is 256 bytes of
/// the arena from `offsets[i]`.
fn followed(offsets: &[u64], steps: &[[usize; 3]]) -> Vec<Vec<usize>> {
    let mut parts = sample();
    let arena_buffer = |&offset| Buffer {
        dtype: DType::F32,
        elements: ElementCount::new(64),
        location: Location::Arena(ByteOffset::new(offset)),
    };
    parts.buffers = offsets.iter().map(arena_buffer).collect();
    parts.arena = ByteSize::new(offsets.iter().max().unwrap() + 256);
    parts.steps = steps
        .iter()
        .map(|args| Step::Launch {
            kernel: KernelId::new_index(0),
            args: args.iter().copied().map(BufferId::new_index).collect(),
        })
        .collect();
    (parts.inputs, parts.outputs, parts.states) =
        (IndexVec::new(), IndexVec::new(), IndexVec::new());
    let found = Program::new(parts).unwrap().dependencies().unwrap();
    let positions = |steps: &Vec<StepIndex>| steps.iter().map(|step| step.index()).collect();
    found.iter().map(positions).collect()
}

const APART: [u64; 6] = [0, 256, 512, 768, 1024, 1280];

#[test]
fn steps_that_only_read_the_same_bytes_are_independent() {
    assert_eq!(followed(&APART, &[[0, 1, 2], [0, 1, 3]]), [const { Vec::<usize>::new() }; 2]);
}

#[test]
fn a_step_follows_the_ones_that_wrote_what_it_reads() {
    assert_eq!(followed(&APART, &[[0, 0, 1], [0, 0, 2], [1, 2, 3]]), [vec![], vec![], vec![1, 0]]);
}

#[test]
fn a_write_follows_the_reads_and_the_write_of_the_bytes_before_it() {
    let read_then_written = [[1, 1, 2], [1, 0, 3], [0, 0, 1]];
    let written_twice = [[0, 0, 1], [2, 2, 1]];

    assert_eq!(followed(&APART, &read_then_written), [vec![], vec![], vec![1, 0]]);
    assert_eq!(followed(&APART, &written_twice), [vec![], vec![0]]);
}

#[test]
fn a_step_another_dependency_already_follows_is_left_out() {
    let chain_read_whole = [[0, 0, 1], [1, 1, 2], [1, 2, 3]];

    assert_eq!(followed(&APART, &chain_read_whole), [vec![], vec![0], vec![1]]);
}

#[test]
fn different_buffers_that_share_bytes_conflict() {
    let reused = followed(&[0, 256, 512, 256], &[[0, 0, 1], [1, 1, 2], [0, 0, 3]]);
    let neighbours = followed(&[0, 256, 512, 768], &[[0, 0, 1], [1, 1, 2], [0, 0, 3]]);

    assert_eq!(reused, [vec![], vec![0], vec![1]]);
    assert_eq!(neighbours, [vec![], vec![0], vec![]]);
}

#[test]
fn a_copy_reads_its_source_and_writes_its_destination() {
    let program = Program::new(sample()).unwrap();

    let found = program.dependencies().unwrap();

    assert_eq!(found[StepIndex::new_index(1)], [StepIndex::new_index(0)]);
}

#[test]
fn the_same_offset_of_different_allocations_is_not_shared() {
    let mut parts = sample();
    parts.steps[1] = Step::Copy { from: BufferId::new_index(0), to: BufferId::new_index(3) };
    let program = Program::new(parts).unwrap();

    let found = program.dependencies().unwrap();

    assert_eq!(found[StepIndex::new_index(1)], Vec::<StepIndex>::new());
}
