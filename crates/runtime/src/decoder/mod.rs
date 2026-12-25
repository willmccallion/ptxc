//! `Decoder`: a language model reading tokens into its cache, in runs of
//! whichever of its programs' lengths suit them.

mod chunk;
mod plan;
mod reader;

use crate::error::RuntimeError;
use crate::load::load_together;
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
    /// The tokens the cache holds.
    held: Vec<TokenId>,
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
        Ok(Self { readers, context, held: Vec::new() })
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
            self.readers[run.reader].read(now, self.held.len())?;
            self.held.extend_from_slice(now);
            unread = later;
        }
        self.readers[last].logits()
    }

    /// Reads `tokens` as all there is, and gives the logits after the last
    /// of them. What the cache holds of their start is kept, and the rest of
    /// it forgotten, as llama.cpp's prompt cache does; after an error too.
    pub fn read_whole(&mut self, tokens: &[TokenId]) -> Result<HostTensor, RuntimeError> {
        let kept = kept_start(&self.held, tokens);
        self.held.truncate(kept);
        self.read(&tokens[kept..])
    }

    /// How many tokens the cache holds.
    pub const fn held(&self) -> usize {
        self.held.len()
    }

    /// The runs that read the next `tokens`.
    fn runs(&self, tokens: usize) -> Result<Vec<plan::Run>, RuntimeError> {
        let context = usize::try_from(self.context.get()).map_err(|_| RuntimeError::TooLarge)?;
        let chunks: Vec<usize> = self.readers.iter().map(|reader| reader.chunk.length).collect();
        plan(&chunks, tokens, context.saturating_sub(self.held.len())).ok_or(
            RuntimeError::ContextFull {
                held: self.held.len(),
                given: tokens,
                context: self.context,
            },
        )
    }
}

/// How many of the first `tokens` need not be read again by a cache holding
/// `held`: all it shares with them but the last token, whose logits only
/// reading it gives.
fn kept_start(held: &[TokenId], tokens: &[TokenId]) -> usize {
    let shared = held.iter().zip(tokens).take_while(|(held, token)| held == token).count();
    shared.min(tokens.len().saturating_sub(1))
}

#[cfg(test)]
mod tests {
    use super::kept_start;
    use ptxc_core::TokenId;

    #[test]
    fn a_cache_keeps_the_start_it_shares_with_a_text_but_for_the_texts_last_token() {
        let tokens = |ids: &[i64]| ids.iter().copied().map(TokenId::new).collect::<Vec<_>>();
        let kept = |held: &[i64], whole: &[i64]| kept_start(&tokens(held), &tokens(whole));

        assert_eq!(kept(&[1, 2, 3], &[1, 2, 4, 3]), 2);
        assert_eq!(kept(&[1, 2], &[1, 2, 3]), 2);
        assert_eq!(kept(&[1, 2, 3], &[1, 2]), 1);
        assert_eq!(kept(&[1, 2], &[1, 2]), 1);
        assert_eq!(kept(&[5], &[1, 2]), 0);
        assert_eq!(kept(&[], &[1]), 0);
        assert_eq!(kept(&[1], &[]), 0);
    }
}
