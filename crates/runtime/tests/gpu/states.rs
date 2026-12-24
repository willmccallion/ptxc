//! Tensors kept between runs: what each run finds and leaves is what the
//! graph computes as a function from the tensor before to the tensor after,
//! whichever program sharing it runs, eagerly or as a CUDA graph.

use crate::device::device;
use crate::programs::compiled;
use ptxc_core::{Dim, Evaluate, HostTensor, Shape};
use ptxc_graph::text::parse;
use ptxc_interp::Interpreter;
use ptxc_runtime::{Executor, LoadedProgram, RuntimeError, load, load_together};
use ptxc_testkit::compare::{Tolerance, compare_outputs};

const SAMPLES: u64 = 2;
const HELD: u64 = 12;
const WIDTH: u64 = 8;
/// The rows a prompt program takes at once.
const PROMPT: u64 = 5;

/// `rows` rows, halved, written into a cache of keys from each sample's
/// `%at`, then attended to as far as each has `%filled` it.
fn cached(rows: u64) -> ptxc_graph::Graph {
    let new = format!("f32[{SAMPLES}, {rows}, {WIDTH}]");
    let cache = format!("f32[{SAMPLES}, {HELD}, {WIDTH}]");
    let queries = format!("f32[{SAMPLES}, 1, {rows}, {WIDTH}]");
    let heads = format!("f32[{SAMPLES}, 1, {HELD}, {WIDTH}]");
    let text = format!(
        "\
graph(%cache: {cache}, %rows: {new}, %at: i64[{SAMPLES}], %filled: i64[{SAMPLES}]) {{
  %half = const f32[] [0.5]
  %scaled = mul %rows, %half : {new}
  %held = tensor_scatter<axis=1, mode=linear> %cache, %scaled, %at : {cache}
  %q = reshape<shape=[{SAMPLES}, 1, {rows}, {WIDTH}]> %rows : {queries}
  %k = reshape<shape=[{SAMPLES}, 1, {HELD}, {WIDTH}]> %held : {heads}
  %y = attention<layout=heads, mask=none, causality=full, past=absent, present=absent, nonpad_lengths=present, scale=0.5, precision=f32> %q, %k, %k, %filled : {queries}
  return %held into %cache, %y, %held as %all
}}
"
    );
    parse(&text, &[]).unwrap()
}

fn floats(dims: [u64; 3], value: impl Fn(u16) -> f32) -> HostTensor {
    let count = u16::try_from(dims.iter().product::<u64>()).unwrap();
    let shape = Shape::new(dims.map(Dim::new).to_vec()).unwrap();
    HostTensor::new(shape, (0..count).map(value).collect::<Vec<f32>>().into()).unwrap()
}

/// `count` new rows a sample for run `run`, written from `at`.
fn run_inputs(run: u16, count: u64, at: [i64; 2]) -> Vec<HostTensor> {
    let rows = floats([SAMPLES, count, WIDTH], |n| f32::from((n * 7 + run * 13) % 17) / 8.0 - 1.0);
    let filled = at.map(|at| at + i64::try_from(count).unwrap());
    let lengths = |lengths: [i64; 2]| HostTensor::vector(lengths.to_vec().into());
    vec![rows, lengths(at), lengths(filled)]
}

/// The runs of a conversation: a prompt, tokens after it, and a second
/// prompt written over the tail of what the first sample held.
const RUNS: [(u64, [i64; 2]); 5] =
    [(PROMPT, [0, 0]), (1, [5, 5]), (1, [6, 6]), (PROMPT, [4, 7]), (1, [9, 11])];

/// Checks each of `RUNS`, run by `run` on its rows' program, against the
/// interpreter threading the cache through the same runs.
fn check_runs(mut run: impl FnMut(u64, &[HostTensor]) -> Vec<HostTensor>) {
    let mut cache = floats([SAMPLES, HELD, WIDTH], |_| 0.0);
    for (at, &(rows, starts)) in RUNS.iter().enumerate() {
        let inputs = run_inputs(u16::try_from(at).unwrap(), rows, starts);
        let functional = [vec![cache], inputs.clone()].concat();
        let mut expected = Interpreter::new(&cached(rows)).evaluate(&functional).unwrap();
        cache = expected.remove(0);

        let actual = run(rows, &inputs);

        compare_outputs(&actual, &expected, Tolerance::for_dtype)
            .unwrap_or_else(|mismatch| panic!("run {at}: {mismatch}"));
    }
}

/// The programs writing each of `rows` rows a run, on one cache.
fn together(rows: [u64; 2]) -> [LoadedProgram; 2] {
    let programs = rows.map(|rows| compiled(cached(rows))).into();
    load_together(programs, device()).unwrap().try_into().unwrap()
}

#[test]
fn two_programs_take_turns_on_one_cache() {
    let [prompt, token] = together([PROMPT, 1]).map(Executor::eager);

    check_runs(|rows, inputs| {
        let executor = if rows == PROMPT { &prompt } else { &token };
        executor.run(inputs).unwrap()
    });
}

#[test]
fn two_cuda_graphs_take_turns_on_one_cache() {
    let [mut prompt, mut token] =
        together([PROMPT, 1]).map(|loaded| Executor::eager(loaded).capture().unwrap());

    check_runs(|rows, inputs| {
        let executor = if rows == PROMPT { &mut prompt } else { &mut token };
        executor.run(inputs).unwrap()
    });
}

#[test]
fn a_program_loaded_alone_keeps_a_cache_of_its_own() {
    let program = compiled(cached(1));
    let (first, second) =
        (load(program.clone(), device()).unwrap(), load(program, device()).unwrap());
    let (first, second) = (Executor::eager(first), Executor::eager(second));
    let written = run_inputs(1, 1, [0, 0]);
    let later = run_inputs(2, 1, [1, 1]);

    let _first_run = first.run(&written).unwrap();
    let alone = second.run(&later).unwrap();

    let cache = floats([SAMPLES, HELD, WIDTH], |_| 0.0);
    let untouched = [vec![cache], later].concat();
    let expected = Interpreter::new(&cached(1)).evaluate(&untouched).unwrap();
    compare_outputs(&alone, &expected[1..], Tolerance::for_dtype).unwrap();
}

#[test]
fn a_program_is_not_loaded_together_with_one_without_its_cache() {
    let first = compiled(cached(1));
    let renamed = ptxc_graph::text::print(&cached(1)).replace("%cache", "%other");
    let retyped = ptxc_graph::text::print(&cached(1)).replace("12", "13");

    for text in [renamed, retyped] {
        let program = compiled(parse(&text, &[]).unwrap());
        let refused = load_together(vec![first.clone(), program], device()).err();
        assert!(matches!(refused, Some(RuntimeError::State(_))), "{refused:?}");
    }
}
