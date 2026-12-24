//! A decoder's cached forms on the GPU: a prompt and a one-token program
//! taking turns on one set of caches and one copy of the weights.

use crate::device::device;
use crate::programs::compiled;
use ptxc_core::{Dim, Evaluate, HostTensor};
use ptxc_graph::Graph;
use ptxc_graph_opt::cached;
use ptxc_interp::Interpreter;
use ptxc_runtime::{Executor, LoadedProgram, load};
use ptxc_testkit::compare::{Tolerance, compare};
use ptxc_testkit::decoder::decoder;
use ptxc_testkit::reading::{Batch, read_in_runs, row, whole_input};

/// The tokens the prompt program reads.
const CHUNK: usize = 3;

/// Runs with a full prompt, one short of full, and single tokens between
/// and after.
const LENGTHS: [usize; 4] = [3, 1, 2, 1];

/// The prompt program of `whole`, and its one-token program beside it.
fn loaded(whole: &Graph) -> [LoadedProgram; 2] {
    let program =
        |chunk: usize| compiled(cached(whole, Dim::new(u64::try_from(chunk).unwrap())).unwrap());
    let several = load(program(CHUNK), device()).unwrap();
    let one = several.load_beside(program(1)).unwrap();
    [several, one]
}

/// Two sequences of a token for each of 8 positions.
fn tokens() -> Batch {
    vec![vec![1, 5, 2, 8, 0, 3, 9, 4], vec![7, 7, 1, 0, 6, 2, 5, 3]]
}

/// Checks runs of `LENGTHS`, each by `run`, against the reference
/// interpreter reading the context whole.
fn check(run: impl FnMut(usize, &[HostTensor]) -> HostTensor) {
    let expected = Interpreter::new(&decoder(2)).evaluate(&[whole_input(&tokens())]).unwrap();
    let logits = read_in_runs((&tokens(), CHUNK), &LENGTHS, run);
    assert_eq!(logits.len(), LENGTHS.len());
    for (at, after) in logits {
        compare(&after, &row(&expected[0], at), Tolerance::for_dtype(after.dtype()))
            .unwrap_or_else(|mismatch| panic!("after {at}: {mismatch}"));
    }
}

#[test]
fn a_prompt_and_tokens_after_it_give_the_logits_of_a_whole_run() {
    let [several, one] = loaded(&decoder(2)).map(Executor::eager);

    check(|reads, inputs| {
        let executor = if reads == 1 { &one } else { &several };
        executor.run(inputs).unwrap().remove(0)
    });
}

#[test]
fn cuda_graphs_of_them_do_too() {
    let [mut several, mut one] =
        loaded(&decoder(2)).map(|loaded| Executor::eager(loaded).capture().unwrap());

    check(|reads, inputs| {
        let executor = if reads == 1 { &mut one } else { &mut several };
        executor.run(inputs).unwrap().remove(0)
    });
}

/// The vocabulary's weights alone are 704 bytes; what the one-token program
/// adds are its own small constants.
#[test]
fn the_second_program_uploads_no_weight_again() {
    let [several, one] = loaded(&decoder(2));

    let [prompt, token] = [&several, &one].map(|loaded| loaded.uploaded_constants().get());
    assert!(prompt > 4096, "{prompt} bytes");
    assert!(token < 704, "{token} bytes");
}
