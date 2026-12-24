//! Reading a context in runs: which graph each run is given to, on which
//! tokens.

use ptxc_core::{HostTensor, TensorData};
use ptxc_testkit::reading::{Batch, FILLER, read_in_runs};

const CHUNK: usize = 3;

/// Two sequences of a token for each of 8 positions.
fn tokens() -> Batch {
    vec![(0..8).collect(), (20..28).collect()]
}

/// A graph's input, its extents and elements.
type Input = (Vec<u64>, Vec<i64>);

fn integers(tensor: &HostTensor) -> Input {
    let TensorData::I64(elements) = tensor.data() else { panic!("{:?}", tensor.dtype()) };
    (tensor.shape().dims().iter().map(|dim| dim.get()).collect(), elements.clone())
}

/// A run: the position it ends at, how many tokens its graph reads and that
/// graph's inputs.
struct Run {
    end: usize,
    reads: usize,
    inputs: Vec<Input>,
}

fn runs(lengths: &[usize]) -> Vec<Run> {
    let mut given = Vec::new();
    let logits = read_in_runs((&tokens(), CHUNK), lengths, |reads, inputs| {
        given.push((reads, inputs.iter().map(integers).collect()));
        inputs[0].clone()
    });
    assert_eq!(logits.len(), given.len());
    let runs = logits.into_iter().zip(given);
    runs.map(|((end, _), (reads, inputs))| Run { end, reads, inputs }).collect()
}

/// Each run of `lengths`: the position it starts at, the one it ends at and
/// how many tokens its graph reads.
fn spans(lengths: &[usize]) -> Vec<(i64, usize, usize)> {
    runs(lengths).into_iter().map(|run| (run.inputs[1].1[0], run.end, run.reads)).collect()
}

#[test]
fn runs_of_several_tokens_read_a_chunk_where_one_fits_and_the_rest_read_one() {
    assert_eq!(spans(&[2, 1, 3, 2, 3]), [(0, 1, 3), (2, 2, 1), (3, 5, 3), (6, 6, 1), (7, 7, 1)]);
}

#[test]
fn a_chunk_may_end_where_the_context_does() {
    assert_eq!(spans(&[3, 2, 3]), [(0, 2, 3), (3, 4, 3), (5, 7, 3)]);
}

#[test]
fn a_run_past_the_context_ends_the_reading() {
    assert_eq!(spans(&[3, 3, 1, 1, 1, 1]), [(0, 2, 3), (3, 5, 3), (6, 6, 1), (7, 7, 1)]);
}

#[test]
fn a_run_short_of_its_chunk_is_filled_and_says_which_token_is_last() {
    let run = runs(&[2]).remove(0);

    let chunk = vec![0, 1, FILLER, 20, 21, FILLER];
    assert_eq!(run.inputs, [(vec![2, 3], chunk), (vec![1], vec![0]), (vec![1], vec![1])]);
}
