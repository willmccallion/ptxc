//! `Reader`: one of a decoder's programs on the device, reading a chunk of
//! tokens a run.

use super::chunk::Chunk;
use crate::error::RuntimeError;
use crate::executor::{Executor, Graphed};
use crate::load::LoadedProgram;
use ptxc_core::{HostTensor, TokenId};

/// One of a decoder's programs, recorded as a CUDA graph.
#[derive(Debug)]
pub(super) struct Reader {
    pub(super) chunk: Chunk,
    executor: Executor<Graphed>,
}

impl Reader {
    /// `program`, whose runs read `chunk`, recorded.
    pub(super) fn record(chunk: Chunk, program: LoadedProgram) -> Result<Self, RuntimeError> {
        Ok(Self { chunk, executor: Executor::eager(program).capture()? })
    }

    /// Reads `tokens`, at least one and no more than the chunk, into the
    /// cache from position `start`, and waits until they are, so another
    /// reader's run on its own stream sees them.
    pub(super) fn read(&mut self, tokens: &[TokenId], start: usize) -> Result<(), RuntimeError> {
        self.executor.stage(&self.chunk.inputs(tokens, start)?)?;
        self.executor.enqueue()?;
        Ok(self.executor.stream().synchronize()?)
    }

    /// The logits after the last token read.
    pub(super) fn logits(&self) -> Result<HostTensor, RuntimeError> {
        self.executor.outputs()?.pop().ok_or(RuntimeError::NoLogits)
    }
}
