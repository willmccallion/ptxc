//! Models whose positions cannot be read a few at a time are refused, with
//! what stands in the way.

use ptxc_core::Dim;
use ptxc_graph::text::parse;
use ptxc_graph_opt::{CacheError, cached, decoder_context};

const CAUSAL: &str = "layout=heads, mask=none, causality=causal, past=absent, present=absent, nonpad_lengths=absent, scale=0.5, precision=f32";

/// A graph over 4 positions of one sequence, whose body defines `%y`.
fn over(body: &str) -> String {
    format!(
        "graph(%x: f32[1, 1, 4, 2]) {{\n{body}\n  %z = reshape<shape=[1, 4, 2]> %y : f32[1, 4, 2]\n  return %z\n}}\n"
    )
}

/// `%name`, causal attention of `%x` to itself.
fn attention(name: &str) -> String {
    format!("  %{name} = attention<{CAUSAL}> %x, %x, %x : f32[1, 1, 4, 2]")
}

/// Why `text`'s graph has no form reading `chunk` tokens.
fn refusal_of(text: &str, chunk: u64) -> CacheError {
    let graph = parse(text, &[]).unwrap_or_else(|error| panic!("{error}\n{text}"));
    cached(&graph, Dim::new(chunk)).unwrap_err()
}

fn refusal(body: &str) -> String {
    refusal_of(&over(body), 2).to_string()
}

#[test]
fn a_softmax_over_the_positions_is_refused_by_name() {
    let body = format!("{}\n  %y = softmax<axis=2> %a : f32[1, 1, 4, 2]", attention("a"));

    let refusal = refusal(&body);

    assert!(refusal.starts_with("%y cannot be computed for some positions alone"), "{refusal}");
}

#[test]
fn a_mean_over_the_positions_is_refused_by_what_reads_it() {
    let body = format!(
        "{}\n  %m = reduce_mean<axes=[2], keep_dims=keep> %a : f32[1, 1, 1, 2]\n  %y = add %a, %m : f32[1, 1, 4, 2]",
        attention("a")
    );

    assert_eq!(refusal(&body), "each position of %y needs %m at every position");
}

#[test]
fn attention_that_sees_later_positions_is_refused() {
    let body = attention("y").replace("causality=causal", "causality=full");

    assert!(refusal(&body).starts_with("%y is not causal attention"), "{}", refusal(&body));
}

#[test]
fn attention_with_a_mask_is_refused() {
    let body = attention("y").replace("mask=none", "mask=additive").replace("%x :", "%x, %m :");
    let body = format!("  %m = const f32[1, 4] [0.0, 0.0, 0.0, 0.0]\n{body}");

    assert!(refusal(&body).starts_with("%y is not causal attention"), "{}", refusal(&body));
}

/// Rows along the heads, or along each head's elements, are not positions.
#[test]
fn attention_whose_positions_are_another_axis_is_refused() {
    let text = format!(
        "graph(%x: f32[1, 1, 4, 4]) {{\n  %a = attention<{CAUSAL}> %x, %x, %x : f32[1, 1, 4, 4]\n  %y = transpose<permutation=[0, 3, 2, 1]> %a : f32[1, 4, 4, 1]\n  return %y\n}}\n"
    );

    assert!(matches!(refusal_of(&text, 2), CacheError::Attention(name) if name == "%a"));
}

#[test]
fn a_model_without_attention_has_nothing_to_cache() {
    assert!(matches!(
        refusal_of(&over("  %y = relu %x : f32[1, 1, 4, 2]"), 2),
        CacheError::NoAttention
    ));
}

#[test]
fn an_input_whose_positions_run_two_ways_is_refused() {
    let text = format!(
        "graph(%x: f32[1, 4, 4]) {{\n  %h = reshape<shape=[1, 1, 4, 4]> %x : f32[1, 1, 4, 4]\n  %a = attention<{CAUSAL}> %h, %h, %h : f32[1, 1, 4, 4]\n  %b = reshape<shape=[1, 4, 4]> %a : f32[1, 4, 4]\n  %t = transpose<permutation=[0, 2, 1]> %x : f32[1, 4, 4]\n  %y = add %b, %t : f32[1, 4, 4]\n  return %y\n}}\n"
    );

    assert!(matches!(refusal_of(&text, 2), CacheError::InputTwice(name) if name == "%x"));
}

#[test]
fn a_run_reads_from_one_token_to_the_whole_context() {
    let text = over(&attention("y"));
    let graph = parse(&text, &[]).unwrap();

    assert!(matches!(refusal_of(&text, 0), CacheError::Chunk { .. }));
    assert!(matches!(refusal_of(&text, 5), CacheError::Chunk { .. }));
    assert!([1, 4].iter().all(|&chunk| cached(&graph, Dim::new(chunk)).is_ok()));
}

#[test]
fn a_graph_without_one_output_of_a_row_a_position_is_no_decoder() {
    let two = over(&attention("y")).replace("return %z", "return %z, %y");
    let flat = "graph(%x: f32[4]) {\n  %y = relu %x : f32[4]\n  return %y\n}\n";
    let single = "graph(%x: f32[4, 1]) {\n  %y = relu %x : f32[4, 1]\n  return %y\n}\n";

    for text in [two.as_str(), flat, single] {
        assert!(matches!(refusal_of(text, 1), CacheError::NotDecoder), "{text}");
    }
}

#[test]
fn a_context_of_two_positions_is_enough() {
    let text = over(&attention("y")).replace('4', "2");
    let graph = parse(&text, &[]).unwrap();

    assert_eq!(decoder_context(&graph).unwrap(), Dim::new(2));
    assert!(cached(&graph, Dim::new(1)).is_ok());
}
