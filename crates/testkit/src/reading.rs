//! Reading a context through a decoder's cached forms, in runs of any
//! lengths.
//!
//! NOTE: test code shared as a library, so it panics rather than returning
//! an error (D52).

#![expect(
    clippy::unwrap_used,
    clippy::missing_panics_doc,
    reason = "test helpers panic on cases they build wrong (D52)"
)]

use crate::families::cases::single_node;
use crate::families::values::shape;
use ptxc_core::{Axis, Evaluate, HostTensor};
use ptxc_graph::Op;
use ptxc_interp::Interpreter;

/// Sequences read together, each of a token for every position.
pub type Batch = Vec<Vec<i64>>;

/// A token to fill a run that has fewer than it reads. No sequence holds
/// it, so logits differ if it is ever attended to.
pub const FILLER: i64 = 10;

/// `tokens`, `[batch, position]`, as the whole decoder takes them.
pub fn whole_input(tokens: &Batch) -> HostTensor {
    integers([tokens.len(), tokens[0].len()], tokens.concat())
}

/// The logits after position `at` of `[batch, position, token]` ones.
pub fn row(logits: &HostTensor, at: usize) -> HostTensor {
    let inputs = [logits.clone(), position(at)];
    let graph = single_node(Op::Gather(Axis::new(1)), &inputs);
    Interpreter::new(&graph).evaluate(&inputs).unwrap().remove(0)
}

/// The logits after each run of `tokens` read from the first in runs of
/// `lengths`, with the position they are after.
///
/// `run` is given how many tokens the graph to run reads, `chunk` or 1, and
/// that graph's inputs but its caches. A run is of one token where `chunk`
/// would pass the end, and the last is before one that would.
pub fn read_in_runs(
    (tokens, chunk): (&Batch, usize),
    lengths: &[usize],
    mut run: impl FnMut(usize, &[HostTensor]) -> HostTensor,
) -> Vec<(usize, HostTensor)> {
    let context = tokens[0].len();
    let (mut start, mut logits) = (0, Vec::new());
    for &length in lengths {
        let reads = if length > 1 && start + chunk <= context { chunk } else { 1 };
        let count = length.min(reads);
        if start + count > context {
            break;
        }
        logits.push((start + count - 1, run(reads, &run_inputs(tokens, [start, count], reads))));
        start += count;
    }
    logits
}

/// The inputs but the caches of a run over the `count` tokens at `start`,
/// by a graph that `reads` as many or more.
fn run_inputs(tokens: &Batch, [start, count]: [usize; 2], reads: usize) -> Vec<HostTensor> {
    let mut chunk = Vec::new();
    for sequence in tokens {
        chunk.extend_from_slice(&sequence[start..start + count]);
        chunk.extend(std::iter::repeat_n(FILLER, reads - count));
    }
    let last = (reads > 1).then(|| position(count - 1));
    [integers([tokens.len(), reads], chunk), position(start)].into_iter().chain(last).collect()
}

fn integers(dims: [usize; 2], values: Vec<i64>) -> HostTensor {
    let dims = dims.map(|dim| u64::try_from(dim).unwrap());
    HostTensor::new(shape(&dims), values.into()).unwrap()
}

fn position(position: usize) -> HostTensor {
    HostTensor::new(shape(&[1]), vec![i64::try_from(position).unwrap()].into()).unwrap()
}
