//! `Decoder`: a language model reading tokens into its cache, in runs of
//! whichever of its programs' lengths suit them.

mod chunk;
mod plan;
mod reader;

use crate::error::RuntimeError;
use crate::load::{LoadedProgram, load};
use chunk::Chunk;
use plan::plan;
use ptxc_core::{Dim, HostTensor, TokenId};
use ptxc_cuda::Device;
use ptxc_program::Program;
use reader::Reader;
use std::cmp::Reverse;

/// A model's cached programs, each reading its own number of tokens a run,
/// taking turns on one cache and one copy of the weights.
#[derive(Debug)]
pub struct Decoder {
    /// Longest chunk first.
    readers: Vec<Reader>,
    /// The positions the cache has.
    context: Dim,
    /// The tokens read so far.
    held: usize,
}

impl Decoder {
    /// `programs` loaded onto `device` and recorded as CUDA graphs: one
    /// decoder's cached forms, all over `context` positions, one of them
    /// reading a single token.
    pub fn load(
        programs: Vec<Program>,
        context: Dim,
        device: &Device,
    ) -> Result<Self, RuntimeError> {
        let chunks = programs.iter().map(Chunk::of).collect::<Result<Vec<_>, _>>()?;
        if !chunks.iter().any(|chunk| chunk.length == 1) {
            return Err(RuntimeError::NoOneToken);
        }
        let mut readers = chunks
            .into_iter()
            .zip(load_together(programs, device)?)
            .map(|(chunk, program)| Reader::record(chunk, program))
            .collect::<Result<Vec<_>, _>>()?;
        readers.sort_by_key(|reader| Reverse(reader.chunk.length));
        Ok(Self { readers, context, held: 0 })
    }

    /// Reads `tokens` after those read before, and gives the logits after
    /// the last of them. After an error it holds the tokens of the runs that
    /// finished.
    pub fn read(&mut self, tokens: &[TokenId]) -> Result<HostTensor, RuntimeError> {
        let runs = self.runs(tokens.len())?;
        let last = runs.last().ok_or(RuntimeError::NoTokens)?.reader;
        let mut unread = tokens;
        for run in runs {
            let (now, later) = unread.split_at(run.tokens);
            self.readers[run.reader].read(now, self.held)?;
            self.held += run.tokens;
            unread = later;
        }
        self.readers[last].logits()
    }

    /// The tokens read so far.
    pub const fn held(&self) -> usize {
        self.held
    }

    /// The runs that read the next `tokens`.
    fn runs(&self, tokens: usize) -> Result<Vec<plan::Run>, RuntimeError> {
        let context = usize::try_from(self.context.get()).map_err(|_| RuntimeError::TooLarge)?;
        let chunks: Vec<usize> = self.readers.iter().map(|reader| reader.chunk.length).collect();
        plan(&chunks, tokens, context.saturating_sub(self.held)).ok_or(RuntimeError::ContextFull {
            held: self.held,
            given: tokens,
            context: self.context,
        })
    }
}

/// `programs` loaded onto `device`, each after the first beside it.
fn load_together(
    programs: Vec<Program>,
    device: &Device,
) -> Result<Vec<LoadedProgram>, RuntimeError> {
    let mut loaded: Vec<LoadedProgram> = Vec::with_capacity(programs.len());
    for program in programs {
        loaded.push(match loaded.first() {
            Some(first) => first.load_beside(program)?,
            None => load(program, device)?,
        });
    }
    Ok(loaded)
}
