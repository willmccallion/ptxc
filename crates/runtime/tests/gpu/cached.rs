//! A decoder's cached forms on the GPU: a prompt and a one-token program
//! taking turns on one set of caches and one copy of the weights.

use crate::device::device;
use crate::programs::compiled;
use ptxc_core::{Dim, Evaluate, HostTensor, TokenId};
use ptxc_graph::Graph;
use ptxc_graph_opt::cached;
use ptxc_interp::Interpreter;
use ptxc_program::Program;
use ptxc_runtime::{Decoder, Executor, LoadedProgram, RuntimeError, load_together};
use ptxc_testkit::compare::{Tolerance, compare};
use ptxc_testkit::decoder::decoder;
use ptxc_testkit::reading::{Batch, read_in_runs, row, whole_input};

/// The tokens the prompt program reads.
const CHUNK: usize = 3;

/// Runs with a full prompt, one short of full, and single tokens between
/// and after.
const LENGTHS: [usize; 4] = [3, 1, 2, 1];

/// The prompt program of `whole` and its one-token program, loaded together.
fn loaded(whole: &Graph) -> [LoadedProgram; 2] {
    let program =
        |chunk: usize| compiled(cached(whole, Dim::new(u64::try_from(chunk).unwrap())).unwrap());
    load_together(vec![program(CHUNK), program(1)], device()).unwrap().try_into().unwrap()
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

#[test]
fn no_programs_load_as_none() {
    assert!(load_together(Vec::new(), device()).unwrap().is_empty());
}

/// One sequence of a token for each of the 8 positions of `decoder(1)`.
const SEQUENCE: [i64; 8] = [1, 5, 2, 8, 0, 3, 9, 4];

/// `decoder(1)`'s programs reading each of `chunks` tokens a run.
fn programs(chunks: &[u64]) -> Vec<Program> {
    let whole = decoder(1);
    chunks.iter().map(|&chunk| compiled(cached(&whole, Dim::new(chunk)).unwrap())).collect()
}

fn ids(tokens: &[i64]) -> Vec<TokenId> {
    tokens.iter().copied().map(TokenId::new).collect()
}

/// Checks a decoder of `chunks` reading `SEQUENCE` in calls of `lengths`
/// tokens against the reference interpreter reading it whole.
fn check_decoder(chunks: &[u64], lengths: &[usize]) {
    let whole = whole_input(&vec![SEQUENCE.to_vec()]);
    let expected = Interpreter::new(&decoder(1)).evaluate(&[whole]).unwrap();
    let mut model = Decoder::load(programs(chunks), Dim::new(8), device()).unwrap();
    for &length in lengths {
        let start = model.held();

        let after = model.read(&ids(&SEQUENCE[start..start + length])).unwrap();

        let at = start + length - 1;
        compare(&after, &row(&expected[0], at), Tolerance::for_dtype(after.dtype()))
            .unwrap_or_else(|mismatch| panic!("{chunks:?}, after {at}: {mismatch}"));
    }
    assert_eq!(model.held(), lengths.iter().sum::<usize>());
}

#[test]
fn a_decoder_reads_a_prompt_in_runs_of_its_programs_lengths() {
    // In one run of 4 with a filler, then one of each length there is room
    // for, up to the context's end.
    check_decoder(&[1, 4, 2], &[3, 1, 4]);
    // More than any run reads, so in several.
    check_decoder(&[2, 1], &[7, 1]);
    check_decoder(&[1], &[8]);
}

#[test]
fn a_decoder_reading_another_text_whole_keeps_only_the_start_they_share() {
    let whole = whole_input(&vec![SEQUENCE.to_vec()]);
    let expected = Interpreter::new(&decoder(1)).evaluate(&[whole]).unwrap();
    let mut model = Decoder::load(programs(&[4, 1]), Dim::new(8), device()).unwrap();
    let _other = model.read(&ids(&[1, 5, 2, 7, 7, 7, 7])).unwrap();

    for length in [6, 8, 8, 3] {
        let after = model.read_whole(&ids(&SEQUENCE[..length])).unwrap();

        compare(&after, &row(&expected[0], length - 1), Tolerance::for_dtype(after.dtype()))
            .unwrap_or_else(|mismatch| panic!("after {length}: {mismatch}"));
        assert_eq!(model.held(), length);
    }
}

#[test]
fn a_decoder_refuses_tokens_past_its_context_and_goes_on_from_what_it_holds() {
    let mut model = Decoder::load(programs(&[4, 1]), Dim::new(8), device()).unwrap();
    let first = model.read(&ids(&SEQUENCE[..5])).unwrap();

    let empty = model.read(&[]).unwrap_err();
    let full = model.read(&ids(&SEQUENCE[..4])).unwrap_err();

    assert!(matches!(empty, RuntimeError::NoTokens), "{empty}");
    assert!(matches!(full, RuntimeError::ContextFull { held: 5, given: 4, .. }), "{full}");
    assert_eq!(model.held(), 5);
    assert_eq!(first.shape().dims()[0], Dim::new(1));
    let _last = model.read(&ids(&SEQUENCE[5..])).unwrap();
    assert_eq!(model.held(), 8);
}

#[test]
fn a_decoder_needs_programs_of_one_sequence_with_one_reading_a_token() {
    let refused = |programs| Decoder::load(programs, Dim::new(8), device()).unwrap_err();

    let no_token = refused(programs(&[4, 2]));
    let two_sequences = refused(vec![compiled(cached(&decoder(2), Dim::new(1)).unwrap())]);
    let uncached = refused(vec![compiled(decoder(1))]);

    assert!(matches!(no_token, RuntimeError::NoOneToken), "{no_token}");
    assert!(matches!(two_sequences, RuntimeError::NotReader(_)), "{two_sequences}");
    assert!(matches!(uncached, RuntimeError::NotReader(_)), "{uncached}");
}
