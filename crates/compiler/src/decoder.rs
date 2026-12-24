//! A decoder's programs: its cached forms of a few fixed run lengths,
//! compiled one by one.

use crate::compilation::{Compilation, Optimized};
use crate::error::CompileError;
use ptxc_core::Dim;
use ptxc_graph_opt::{cached, decoder_context};
use ptxc_program::Program;

/// The tokens a run of each prompt program reads, a few sizes far apart: each
/// is one more program to compile and hold (D168).
const PROMPT_CHUNKS: [Dim; 3] = [Dim::new(128), Dim::new(512), Dim::new(2048)];

impl Compilation<Optimized> {
    /// The programs that generate text with the graph, a decoder reading its
    /// whole context: one reading a token a run, then one for each prompt
    /// chunk its context has room for, all keeping the same caches.
    pub fn decoder_programs(self) -> Result<Vec<Program>, CompileError> {
        let whole = self.graph();
        let context = decoder_context(whole)?;
        chunks(context)
            .map(|chunk| {
                Compilation::from_graph(cached(whole, chunk)?, *self.target())
                    .optimize()?
                    .partition()?
                    .lower()?
                    .schedule()?
                    .emit()
            })
            .collect()
    }
}

/// The run lengths compiled for a decoder of `context` positions, shortest
/// first.
fn chunks(context: Dim) -> impl Iterator<Item = Dim> {
    let prompts = PROMPT_CHUNKS.into_iter().filter(move |&chunk| chunk <= context);
    std::iter::once(Dim::new(1)).chain(prompts)
}

#[cfg(test)]
mod tests {
    use super::chunks;
    use ptxc_core::Dim;

    #[test]
    fn a_decoder_reads_single_tokens_and_the_chunks_its_context_has_room_for() {
        let lengths = |context| chunks(Dim::new(context)).map(Dim::get).collect::<Vec<_>>();

        assert_eq!(lengths(127), [1]);
        assert_eq!(lengths(128), [1, 128]);
        assert_eq!(lengths(2047), [1, 128, 512]);
        assert_eq!(lengths(4096), [1, 128, 512, 2048]);
    }
}
