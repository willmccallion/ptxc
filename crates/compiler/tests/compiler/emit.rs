use crate::{add, compile, compile_unfused, constant, f32s, graph};
use ptxc_compiler::CompileError;
use ptxc_core::{ByteOffset, ByteSize, Idx};
use ptxc_graph::{GraphBuilder, Op, UnaryOp};
use ptxc_program::{BufferId, InputIndex, Location, OutputIndex, StateIndex, Step, load, save};

fn location(program: &ptxc_program::Program, buffer: BufferId) -> Location {
    program.buffers()[buffer].location
}

#[test]
fn a_node_becomes_one_launch_over_its_inputs_and_output() {
    let program = compile(graph(|b, x, y| vec![add(b, x, y)])).unwrap();

    let [Step::Launch { args, .. }] = program.steps() else { panic!("{:?}", program.steps()) };
    let locations: Vec<Location> = args.iter().map(|&arg| location(&program, arg)).collect();
    assert_eq!(
        locations,
        [
            Location::Input(InputIndex::new(0)),
            Location::Input(InputIndex::new(1)),
            Location::Output(OutputIndex::new(0))
        ]
    );
    assert_eq!(program.inputs()[InputIndex::new(1)].name, "y");
    assert_eq!(program.outputs()[OutputIndex::new(0)].name, "out0");
    assert_eq!(program.arena(), ByteSize::new(0));
}

#[test]
fn a_value_between_nodes_lives_in_the_arena() {
    let program = compile_unfused(graph(|b, x, y| {
        let sum = add(b, x, y);
        vec![add(b, sum, x)]
    }))
    .unwrap();

    let [Step::Launch { args: first, .. }, Step::Launch { args: second, .. }] = program.steps()
    else {
        panic!("{:?}", program.steps());
    };
    assert_eq!(location(&program, first[2]), Location::Arena(ByteOffset::new(0)));
    assert_eq!(second[0], first[2]);
    assert_eq!(program.arena(), ByteSize::new(20));
}

#[test]
fn constants_are_placed_aligned_in_the_blob() {
    let program = compile_unfused(graph(|b, x, _| {
        let (one, two) = (constant(b, 1.0), constant(b, 2.0));
        let sum = add(b, x, one);
        vec![add(b, sum, two)]
    }))
    .unwrap();

    let constants: Vec<Location> = program
        .buffers()
        .iter()
        .map(|buffer| buffer.location)
        .filter(|location| matches!(location, Location::Constant(_)))
        .collect();
    assert_eq!(
        constants,
        [Location::Constant(ByteOffset::new(0)), Location::Constant(ByteOffset::new(256))]
    );
    assert_eq!(program.constants().len(), 256 + 20);
    assert_eq!(&program.constants()[256..260], 2.0_f32.to_le_bytes());
}

#[test]
fn an_output_that_is_an_input_or_a_repeat_is_copied() {
    let program = compile(graph(|b, x, y| {
        let sum = add(b, x, y);
        vec![x, sum, sum]
    }))
    .unwrap();

    let copies: Vec<(Location, Location)> = program
        .steps()
        .iter()
        .filter_map(|step| match *step {
            Step::Copy { from, to } => Some((location(&program, from), location(&program, to))),
            Step::Launch { .. } => None,
        })
        .collect();
    assert_eq!(
        copies,
        [
            (Location::Input(InputIndex::new(0)), Location::Output(OutputIndex::new(0))),
            (Location::Output(OutputIndex::new(1)), Location::Output(OutputIndex::new(2))),
        ]
    );
}

#[test]
fn every_emitted_kernel_assembles_and_the_program_round_trips() {
    let program = compile(graph(|b, x, y| {
        let sum = add(b, x, y);
        vec![add(b, sum, x)]
    }))
    .unwrap();

    for kernel in program.kernels() {
        ptxc_testkit::ptxas::assemble(&kernel.ptx, "sm_89").unwrap();
    }
    assert_eq!(load(&save(&program).unwrap()).unwrap(), program);
}

#[test]
fn an_unnamed_input_is_rejected() {
    let mut builder = GraphBuilder::new();
    let x = builder.add_input(f32s(5));
    let y = add(&mut builder, x, x);
    builder.set_name(y, ptxc_graph::ValueName::new("y".into()));
    let graph = builder.finish(vec![y]).unwrap();

    assert!(matches!(compile(graph), Err(CompileError::Unnamed(value)) if value == x));
}

#[test]
fn an_output_a_rewrite_redirects_keeps_its_name() {
    let mut graph = graph(|b, x, y| vec![add(b, x, y), add(b, x, y)]);
    let [first, second] = graph.outputs().iter().copied().collect::<Vec<_>>()[..] else { panic!() };
    let repeat = graph.producer(second).unwrap();
    let mut rewriter = graph.rewriter();
    rewriter.replace_all_uses(second, first).unwrap();
    rewriter.erase_node(repeat).unwrap();

    let program = compile(graph).unwrap();

    let names: Vec<&str> = program.outputs().iter().map(|output| output.name.as_str()).collect();
    assert_eq!(names, ["out0", "out1"]);
    let copies = program.steps().iter().filter(|step| matches!(step, Step::Copy { .. })).count();
    assert_eq!(copies, 1);
}

/// Fuzz seed 1835, shrunk: the graph's passes merge the repeated `neg`, and
/// the output it computed keeps its name.
#[test]
fn outputs_merged_by_the_graph_passes_keep_their_names() {
    let graph = graph(|b, x, _| {
        let first = b.add_node(Op::Unary(UnaryOp::Neg), vec![x]).unwrap()[0];
        let repeat = b.add_node(Op::Unary(UnaryOp::Neg), vec![x]).unwrap()[0];
        vec![add(b, first, x), repeat]
    });

    let program = compile(graph).unwrap();

    let names: Vec<&str> = program.outputs().iter().map(|output| output.name.as_str()).collect();
    assert_eq!(names, ["out0", "out1"]);
    let launches =
        program.steps().iter().filter(|step| matches!(step, Step::Launch { .. })).count();
    assert_eq!(launches, 2);
}

#[test]
fn a_chain_of_elementwise_nodes_compiles_to_one_launch() {
    let program = compile(graph(|b, x, y| {
        let sum = add(b, x, y);
        vec![add(b, sum, x)]
    }))
    .unwrap();

    let [Step::Launch { .. }] = program.steps() else { panic!("{:?}", program.steps()) };
    assert_eq!(program.arena(), ByteSize::new(0));
}

/// `%rows` written into `%cache`, kept between runs, and the cache summed.
const CACHED: &str = "\
graph(%cache: f32[2, 9, 4], %rows: f32[2, 1, 4], %at: i64[2]) {
  %held = tensor_scatter<axis=1, mode=linear> %cache, %rows, %at : f32[2, 9, 4]
  %sum = reduce_sum<axes=[1], keep_dims=drop> %held : f32[2, 4]
  return %held into %cache, %sum, %held as %copy
}
";

#[test]
fn a_kept_tensor_is_one_buffer_neither_given_nor_returned() {
    let program = compile(ptxc_graph::text::parse(CACHED, &[]).unwrap()).unwrap();

    let names = |bindings: Vec<&ptxc_program::IoBinding>| {
        bindings.into_iter().map(|binding| binding.name.clone()).collect::<Vec<_>>()
    };
    assert_eq!(names(program.inputs().iter().collect()), ["rows", "at"]);
    assert_eq!(names(program.outputs().iter().collect()), ["sum", "copy"]);
    assert_eq!(names(program.states().iter().collect()), ["cache"]);
    let cache = Location::State(StateIndex::new(0));
    let [
        Step::Launch { args: update, .. },
        Step::Launch { args: sum, .. },
        Step::Copy { from, .. },
    ] = program.steps()
    else {
        panic!("{:?}", program.steps());
    };
    assert_eq!(update.iter().filter(|&&arg| location(&program, arg) == cache).count(), 1);
    assert_eq!(location(&program, sum[0]), cache);
    assert_eq!(location(&program, *from), cache);
    assert_eq!(program.arena(), ByteSize::new(0));
    assert_eq!(load(&save(&program).unwrap()).unwrap(), program);
}

#[test]
fn a_kept_tensor_no_node_updates_in_place_is_refused() {
    let text = CACHED.replace("linear", "circular");

    let error = compile(ptxc_graph::text::parse(&text, &[]).unwrap()).unwrap_err();

    assert!(error.to_string().contains("not updated by one linear TensorScatter"), "{error}");
}
