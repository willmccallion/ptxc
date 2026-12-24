//! `Chunk`: the tokens a run of a decoder's program reads, as its inputs.

use crate::error::RuntimeError;
use ptxc_core::{Dim, HostTensor, Shape, TokenId};
use ptxc_program::Program;

/// What fills a run given fewer tokens than it reads. Nothing attends to it.
const FILLER: TokenId = TokenId::new(0);

/// How many tokens a run of a decoder's program reads, and their shape.
#[derive(Debug)]
pub(super) struct Chunk {
    pub(super) length: usize,
    shape: Shape,
}

impl Chunk {
    /// What a run of `program` reads, if it takes one sequence's tokens and
    /// where they start, and, where it reads several, which is the last,
    /// and keeps a cache.
    pub(super) fn of(program: &Program) -> Result<Self, RuntimeError> {
        let inputs = program.inputs();
        let found = inputs.iter().next().and_then(|tokens| {
            let &[batch, chunk] = tokens.shape.dims() else { return None };
            let length = usize::try_from(chunk.get()).ok()?;
            let expected = if length > 1 { 3 } else { 2 };
            let fits = batch == Dim::new(1) && length > 0 && inputs.len() == expected;
            fits.then(|| Self { length, shape: tokens.shape.clone() })
        });
        let keeps_cache = !program.states().is_empty();
        found.filter(|_| keeps_cache).ok_or_else(|| {
            RuntimeError::NotReader(inputs.iter().map(|input| input.name.clone()).collect())
        })
    }

    /// The inputs of a run over `tokens`, no more than the chunk, from
    /// position `start`.
    pub(super) fn inputs(
        &self,
        tokens: &[TokenId],
        start: usize,
    ) -> Result<Vec<HostTensor>, RuntimeError> {
        let filler = std::iter::repeat_n(&FILLER, self.length - tokens.len());
        let ids: Vec<i64> = tokens.iter().chain(filler).map(|token| token.get()).collect();
        let mut inputs = vec![HostTensor::new(self.shape.clone(), ids.into())?, position(start)?];
        if self.length > 1 {
            inputs.push(position(tokens.len() - 1)?);
        }
        Ok(inputs)
    }
}

/// `position` as a program takes it.
fn position(position: usize) -> Result<HostTensor, RuntimeError> {
    let position = i64::try_from(position).map_err(|_| RuntimeError::TooLarge)?;
    Ok(HostTensor::vector(vec![position].into()))
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used, clippy::panic, reason = "test code: a panic is a test failure")]

    use super::{Chunk, TokenId};
    use crate::error::RuntimeError;
    use ptxc_core::{ByteSize, DType, Dim, HostTensor, Idx, IndexVec, Layout, Shape, TensorData};
    use ptxc_program::{Buffer, BufferId, InputIndex, IoBinding, Location, StateIndex};
    use ptxc_program::{Program, ProgramParts};
    use ptxc_target::SmVersion;

    fn shape(dims: &[u64]) -> Shape {
        Shape::new(dims.iter().copied().map(Dim::new).collect()).unwrap()
    }

    /// `name`, an i64 tensor of `dims` at `location`, among `buffers`.
    fn bound(
        buffers: &mut IndexVec<BufferId, Buffer>,
        (name, dims): (&str, &[u64]),
        location: Location,
    ) -> IoBinding {
        let shape = shape(dims);
        let elements = shape.element_count();
        let buffer = buffers.push(Buffer { dtype: DType::I64, elements, location });
        IoBinding { name: name.to_owned(), shape, buffer, layout: Layout::RowMajor }
    }

    /// A program of no steps taking `inputs` and keeping `states` tensors.
    fn taking(inputs: &[&[u64]], states: usize) -> Program {
        let mut buffers = IndexVec::new();
        let names = ["tokens", "start", "last", "more"];
        let inputs = names
            .into_iter()
            .zip(inputs)
            .enumerate()
            .map(|(at, (name, &dims))| {
                bound(&mut buffers, (name, dims), Location::Input(InputIndex::new(at)))
            })
            .collect();
        let states = (0..states)
            .map(|at| bound(&mut buffers, ("keys", &[4]), Location::State(StateIndex::new(at))))
            .collect();
        Program::new(ProgramParts {
            target: SmVersion::SM_89,
            kernels: IndexVec::new(),
            constants: vec![],
            arena: ByteSize::new(0),
            buffers,
            steps: vec![],
            inputs,
            outputs: IndexVec::new(),
            states,
        })
        .unwrap()
    }

    fn tokens(ids: &[i64]) -> Vec<TokenId> {
        ids.iter().copied().map(TokenId::new).collect()
    }

    /// Each input's dims and elements.
    fn plain(inputs: &[HostTensor]) -> Vec<(Vec<u64>, &[i64])> {
        let dims = |input: &HostTensor| input.shape().dims().iter().map(|dim| dim.get()).collect();
        inputs
            .iter()
            .map(|input| {
                let TensorData::I64(elements) = input.data() else { panic!("{input:?}") };
                (dims(input), &elements[..])
            })
            .collect()
    }

    #[test]
    fn a_short_run_is_filled_and_told_which_token_is_its_last() {
        let chunk = Chunk::of(&taking(&[&[1, 4], &[1], &[1]], 1)).unwrap();

        let short = chunk.inputs(&tokens(&[7, 8]), 5).unwrap();
        let full = chunk.inputs(&tokens(&[7, 8, 9, 6]), 0).unwrap();

        assert_eq!(chunk.length, 4);
        let expected = [(vec![1, 4], &[7, 8, 0, 0][..]), (vec![1], &[5]), (vec![1], &[1])];
        assert_eq!(plain(&short), expected);
        let expected = [(vec![1, 4], &[7, 8, 9, 6][..]), (vec![1], &[0]), (vec![1], &[3])];
        assert_eq!(plain(&full), expected);
    }

    #[test]
    fn a_run_of_one_token_is_told_only_where_it_starts() {
        let chunk = Chunk::of(&taking(&[&[1, 1], &[1]], 2)).unwrap();

        let inputs = chunk.inputs(&tokens(&[3]), 9).unwrap();

        assert_eq!(chunk.length, 1);
        assert_eq!(plain(&inputs), [(vec![1, 1], &[3][..]), (vec![1], &[9])]);
    }

    #[test]
    fn a_program_that_is_no_reader_is_refused_by_its_inputs() {
        let programs = [
            // No inputs, tokens of one axis, two sequences, and no tokens.
            taking(&[], 1),
            taking(&[&[4], &[1], &[1]], 1),
            taking(&[&[2, 4], &[1], &[1]], 1),
            taking(&[&[1, 0], &[1]], 1),
            // One input too few for several tokens and one too many, for
            // one token and for several.
            taking(&[&[1, 4], &[1]], 1),
            taking(&[&[1, 1], &[1], &[1]], 1),
            taking(&[&[1, 2], &[1], &[1], &[1]], 1),
            // No cache.
            taking(&[&[1, 1], &[1]], 0),
        ];

        for program in programs {
            let refused = Chunk::of(&program).unwrap_err();

            let expected: Vec<String> =
                program.inputs().iter().map(|input| input.name.clone()).collect();
            assert!(
                matches!(&refused, RuntimeError::NotReader(names) if *names == expected),
                "{refused}"
            );
        }
    }
}
