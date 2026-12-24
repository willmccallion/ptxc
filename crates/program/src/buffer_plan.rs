//! `Buffer`: every tensor a program's steps touch, and where it lives: in
//! the arena of intermediates, in the constant blob, in memory the caller
//! gives for an input or output, or in a tensor kept between runs.

use ptxc_core::{Alignment, ByteOffset, DType, ElementCount, define_index};

define_index!(
    /// A buffer in a program.
    pub BufferId
);

define_index!(
    /// A program input, by position.
    pub InputIndex
);

define_index!(
    /// A program output, by position.
    pub OutputIndex
);

define_index!(
    /// A tensor a program keeps between its runs, by position.
    pub StateIndex
);

/// The alignment of every arena and constant offset: `cudaMalloc`'s, so a
/// buffer at an offset is as aligned as a buffer of its own.
pub const BUFFER_ALIGNMENT: Alignment = Alignment::CUDA_MALLOC;

/// Where a buffer's bytes are.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Location {
    /// At this offset in the arena.
    Arena(ByteOffset),
    /// At this offset in the constant blob, uploaded once at load.
    Constant(ByteOffset),
    /// The caller's memory for this input.
    Input(InputIndex),
    /// The caller's memory for this output.
    Output(OutputIndex),
    /// The tensor kept between runs for this state: zeros before the first
    /// run, then what the last run of any program sharing it left.
    State(StateIndex),
}

/// A tensor's storage: its element type, its length and where it is.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Buffer {
    /// The element type.
    pub dtype: DType,
    /// The number of elements.
    pub elements: ElementCount,
    /// Where its bytes are.
    pub location: Location,
}
