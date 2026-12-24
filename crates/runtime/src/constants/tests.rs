#![allow(clippy::unwrap_used, reason = "test code: a panic is a test failure")]

use super::{Division, contents, divide};
use ptxc_core::{ByteOffset, ByteSize, DType, ElementCount, IndexVec};
use ptxc_program::{Buffer, Location, Program, ProgramParts};
use ptxc_target::SmVersion;
use std::collections::BTreeMap;

const fn at(offset: u64) -> ByteOffset {
    ByteOffset::new(offset)
}

fn blob<'a>(constants: &[(u64, &'a [u8])]) -> BTreeMap<ByteOffset, &'a [u8]> {
    constants.iter().map(|&(offset, bytes)| (at(offset), bytes)).collect()
}

/// A program of nothing but `constants`, each an offset and a length, in a
/// blob whose bytes count from 0 to 250 over and over.
fn holding(constants: &[(u64, u64)]) -> Program {
    let buffers = constants.iter().map(|&(offset, length)| Buffer {
        dtype: DType::U8,
        elements: ElementCount::new(length),
        location: Location::Constant(at(offset)),
    });
    let end = constants.iter().map(|(offset, length)| offset + length).max().unwrap();
    Program::new(ProgramParts {
        target: SmVersion::SM_89,
        kernels: IndexVec::new(),
        constants: (0..end).map(|at| u8::try_from(at % 251).unwrap()).collect(),
        arena: ByteSize::new(0),
        buffers: buffers.collect(),
        steps: vec![],
        inputs: IndexVec::new(),
        outputs: IndexVec::new(),
        states: IndexVec::new(),
    })
    .unwrap()
}

#[test]
fn a_programs_constants_are_found_by_their_offsets() {
    let program = holding(&[(0, 3), (256, 2)]);

    assert_eq!(contents(&program).unwrap(), blob(&[(0, &[0, 1, 2]), (256, &[5, 6])]));
}

#[test]
fn an_empty_constant_gives_way_to_the_one_at_its_offset() {
    for constants in [[(256, 0), (256, 2)], [(256, 2), (256, 0)]] {
        assert_eq!(contents(&holding(&constants)).unwrap(), blob(&[(256, &[5, 6])]));
    }
}

#[test]
fn a_constant_equal_to_one_held_is_shared_wherever_it_is() {
    let own = blob(&[(0, &[1, 2, 3]), (256, &[4, 5])]);
    let held = blob(&[(0, &[4, 5]), (256, &[9, 9, 9]), (512, &[1, 2, 3])]);

    let division = divide(&own, &held).unwrap();

    let shared = vec![(at(0), at(512)), (at(256), at(0))];
    assert_eq!(division, Division { shared, own: vec![], bytes: vec![] });
}

#[test]
fn constants_held_nowhere_are_packed_at_aligned_offsets() {
    let own = blob(&[(0, &[1, 2, 3]), (256, &[7]), (512, &[8, 8])]);
    let held = blob(&[(0, &[7])]);

    let division = divide(&own, &held).unwrap();

    assert_eq!(division.shared, [(at(256), at(0))]);
    assert_eq!(division.own, [(at(0), at(0)), (at(512), at(256))]);
    assert_eq!(division.bytes.len(), 258);
    assert_eq!((&division.bytes[..3], &division.bytes[256..]), (&[1, 2, 3][..], &[8, 8][..]));
}

#[test]
fn a_prefix_of_a_constant_held_is_not_shared() {
    let division = divide(&blob(&[(0, &[1, 2])]), &blob(&[(0, &[1, 2, 3])])).unwrap();

    assert_eq!(division.shared, []);
}
