//! Tensors kept between runs: which input and output may be one, which
//! node updates it in place, and their text.

use ptxc_core::Idx;
use ptxc_graph::text::{ParseErrorKind, parse, print};
use ptxc_graph::{Graph, GraphInputIndex, GraphOutputIndex, State, StateError, VerifyError};

const HEADER: &str =
    "graph(%cache: f32[2, 9, 4], %new: f32[2, 1, 4], %at: i64[2], %other: f32[2, 9, 4]) {\n";
const UPDATE: &str =
    "  %held = tensor_scatter<axis=1, mode=linear> %cache, %new, %at : f32[2, 9, 4]\n";

/// The one state every graph here has: its first input and first output.
fn state() -> State {
    State { input: GraphInputIndex::new(0), output: GraphOutputIndex::new(0) }
}

fn graph(body: &str) -> Graph {
    parse(&format!("{HEADER}{body}}}\n"), &[]).unwrap()
}

fn parse_error(body: &str) -> ParseErrorKind {
    parse(&format!("{HEADER}{body}}}\n"), &[]).unwrap_err().kind().clone()
}

#[test]
fn a_state_is_printed_after_its_output_and_read_back() {
    let text = format!("{HEADER}{UPDATE}  return %held as %left into %cache, %held\n}}\n");

    let parsed = parse(&text, &[]).unwrap();

    assert_eq!(parsed.states(), [state()]);
    assert_eq!(print(&parsed), text);
    assert_eq!(parsed.verify(), Ok(()));
}

#[test]
fn the_scatter_that_alone_reads_the_input_updates_it_in_place() {
    let kept = graph(&format!("{UPDATE}  return %held into %cache\n"));
    let functional = graph(&format!("{UPDATE}  return %held\n"));

    let node = kept.producer(kept.outputs()[GraphOutputIndex::new(0)]).unwrap();
    assert_eq!(kept.update_of(state()), Ok(node));
    assert!(kept.updates_state(node));
    assert!(!functional.updates_state(node));
}

#[test]
fn an_input_read_after_its_update_is_refused() {
    let read_again = graph(&format!(
        "{UPDATE}  %old = neg %cache : f32[2, 9, 4]\n  return %held into %cache, %old\n"
    ));
    let returned = graph(&format!("{UPDATE}  return %held into %cache, %cache\n"));

    let elsewhere = Err(StateError::ReadElsewhere(GraphInputIndex::new(0)));
    assert_eq!(read_again.update_of(state()), elsewhere);
    assert_eq!(returned.update_of(state()), elsewhere);
}

#[test]
fn an_output_that_is_not_the_input_scattered_into_is_refused() {
    let circular = UPDATE.replace("linear", "circular");
    let other_cache = UPDATE.replace("%cache", "%other");
    let bodies = [
        format!("{circular}  return %held into %cache\n"),
        format!("{other_cache}  return %held into %cache\n"),
        "  %held = neg %cache : f32[2, 9, 4]\n  return %held into %cache\n".to_owned(),
        "  return %cache into %cache\n".to_owned(),
        format!("{UPDATE}  %y = neg %held : f32[2, 9, 4]\n  return %y into %cache\n"),
    ];

    for body in bodies {
        let expected = Err(StateError::NotUpdated(GraphInputIndex::new(0)));
        assert_eq!(graph(&body).update_of(state()), expected, "{body}");
    }
}

#[test]
fn an_input_scattered_into_another_tensor_is_refused() {
    let as_update =
        "  %held = tensor_scatter<axis=1, mode=linear> %other, %cache, %at : f32[2, 9, 4]\n";

    let refused = graph(&format!("{as_update}  return %held into %cache\n")).update_of(state());

    assert_eq!(refused, Err(StateError::NotUpdated(GraphInputIndex::new(0))));
}

#[test]
fn a_state_s_ends_exist_have_one_type_and_belong_to_no_other() {
    let mut graph = graph(&format!("{UPDATE}  return %held into %cache, %held, %new\n"));
    let at = |input, output| State {
        input: GraphInputIndex::new(input),
        output: GraphOutputIndex::new(output),
    };

    assert_eq!(graph.keep(at(4, 1)), Err(StateError::Missing(at(4, 1))));
    assert_eq!(graph.keep(at(3, 3)), Err(StateError::Missing(at(3, 3))));
    assert_eq!(graph.keep(at(1, 1)), Err(StateError::Type(at(1, 1))));
    assert_eq!(graph.keep(at(0, 1)), Err(StateError::Taken(at(0, 1))));
    assert_eq!(graph.keep(at(3, 0)), Err(StateError::Taken(at(3, 0))));
    assert_eq!(graph.keep(at(3, 1)), Ok(()));
    assert_eq!(graph.states(), [state(), at(3, 1)]);
}

#[test]
fn a_state_whose_ends_came_to_be_stored_differently_does_not_verify() {
    let mut graph = parse(
        "graph(%x: f32[1, 2, 3, 4]) {\n  %y = neg %x : f32[1, 2, 3, 4]\n  return %y into %x\n}\n",
        &[],
    )
    .unwrap();
    let output = graph.outputs()[GraphOutputIndex::new(0)];

    graph.set_layout(output, ptxc_graph::Layout::ChannelsLast);

    assert_eq!(graph.verify(), Err(VerifyError::State(StateError::Type(state()))));
}

#[test]
fn a_state_keeps_its_ends_when_the_graph_is_compacted() {
    let unread = "  %unread = neg %new : f32[2, 1, 4]\n";
    let mut graph = graph(&format!("{unread}{UPDATE}  return %held into %cache\n"));
    let unread = graph.nodes().next().unwrap().0;

    let mut rewriter = graph.rewriter();
    rewriter.erase_node(unread).unwrap();
    rewriter.compact();

    assert_eq!(graph.states(), [state()]);
    assert_eq!(graph.update_of(state()), Ok(graph.nodes().next().unwrap().0));
}

#[test]
fn text_that_keeps_an_output_wrongly_does_not_parse() {
    let of_another_type = parse_error("  return %new into %cache\n");
    let in_no_input = parse_error(&format!("{UPDATE}  return %cache into %held\n"));

    assert_eq!(
        of_another_type,
        ParseErrorKind::State(StateError::Type(State {
            input: GraphInputIndex::new(0),
            output: GraphOutputIndex::new(0),
        }))
    );
    assert_eq!(in_no_input, ParseErrorKind::NotAnInput);
}
