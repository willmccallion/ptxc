//! Every op family's kernels emitted as PTX and assembled by ptxas: a few
//! cases drawn from each family's strategy, every stage under its default
//! schedule. And index arithmetic a kernel's loads, or a fragment's
//! elements, share, computed once.

use proptest::strategy::{Strategy, ValueTree};
use proptest::test_runner::TestRunner;
use ptxc_codegen::generate;
use ptxc_core::float::Bf16;
use ptxc_core::{Dim, HostTensor, Shape, TensorData};
use ptxc_graph::Graph;
use ptxc_graph_opt::{GreedyPartitioner, Partitioner};
use ptxc_schedule::default_schedule;
use ptxc_target::{SmVersion, preset};
use ptxc_testkit::families;
use ptxc_testkit::lowered::run_lowered;
use std::sync::Arc;

/// Graphs drawn per family; each stage is one ptxas run.
const CASES_PER_FAMILY: usize = 6;

/// Emits and assembles every stage of `graph`, each run in the loop
/// interpreter for the next stage's inputs.
fn assemble_stages(family: &str, (graph, inputs): (Graph, Vec<HostTensor>)) {
    let target = preset(SmVersion::SM_89).unwrap();
    let gpu = target.sm().to_string();
    let ran = run_lowered(graph, &inputs, |kernel, arguments| {
        let module = generate(kernel, &target).unwrap_or_else(|error| panic!("{family}: {error}"));
        if let Err(error) = ptxc_testkit::ptxas::assemble(&module.to_string(), &gpu) {
            panic!("{family}: {error}");
        }
        ptxc_loop::run(kernel, arguments)
    });
    if let Err(error) = ran {
        panic!("{family}: {error}");
    }
}

#[test]
fn every_family_emits_kernels_ptxas_accepts() {
    let mut runner = TestRunner::deterministic();
    for family in families::all() {
        for _ in 0..CASES_PER_FAMILY {
            let case = family.graphs.new_tree(&mut runner).unwrap().current();
            assemble_stages(family.name, case);
        }
    }
}

/// The output column of an average pool over a 3-wide row is a remainder
/// by 3 that only its loads read, in its window loops and after them to
/// count its taps: one, before the loops.
#[test]
fn an_average_pool_finds_its_output_column_once_before_its_window_loops() {
    let text = "\
graph(%x0: bf16[2, 1, 4, 3]) {
  %y0 = average_pool<pads=include, rounding=ceil, axes=[[2, 2, 1, 1, 0], [2, 1, 2, 2, 1]]> %x0 : bf16[2, 1, 3, 4]
  return %y0
}
";
    let graph = ptxc_graph::text::parse(text, &[]).unwrap();
    let data: TensorData = vec![Bf16::from_f64(1.0); 24].into();
    let input = HostTensor::new(Shape::new([2, 1, 4, 3].map(Dim::new).to_vec()).unwrap(), data);
    let target = preset(SmVersion::SM_89).unwrap();
    let mut modules = Vec::new();

    let _outputs = run_lowered(graph, &[input.unwrap()], |kernel, arguments| {
        modules.push(generate(kernel, &target).unwrap().to_string());
        ptxc_loop::run(kernel, arguments)
    })
    .unwrap();

    let [module] = &modules[..] else { panic!("{} kernels", modules.len()) };
    let lines: Vec<&str> = module.lines().collect();
    let remainders: Vec<usize> = (0..lines.len())
        .filter(|&at| lines[at].contains("rem.u32") && lines[at].ends_with(", 3;"))
        .collect();
    let first_loop = lines.iter().position(|line| line.starts_with("$L__")).unwrap();
    assert_eq!(remainders.len(), 1, "{module}");
    assert!(remainders[0] < first_loop, "{module}");
}

/// A 1 by 1 convolution over 28 by 28 images in 128 by 128 tiles: each
/// lane's accumulators lie on 8 output rows, two in each of its 4 tiles of
/// 16 rows. Storing them NCHW finds each row's image and place in it: a
/// quotient by the image's 784 pixels, and by 28 for its row, and two
/// remainders by 28. Those 32 divisions are each made once, however many of
/// the row's columns the lane stores.
#[test]
fn a_convolutions_epilogue_divides_each_of_a_lanes_rows_once() {
    let text = "\
graph(%x0: f16[8, 64, 28, 28], %x1: f16[128, 64, 1, 1]) {
  %y0 = conv<groups=1, axes=[[1, 1, 0, 0], [1, 1, 0, 0]]> %x0, %x1 : f16[8, 128, 28, 28]
  return %y0
}
";
    let graph = ptxc_graph::text::parse(text, &[]).unwrap();
    let partitioned = GreedyPartitioner.partition(graph).unwrap();
    let target = preset(SmVersion::SM_89).unwrap();
    let groups = ptxc_lower::lower(&partitioned).unwrap();
    let [stage] = groups.iter().flat_map(ptxc_lower::LoweredGroup::stages).collect::<Vec<_>>()[..]
    else {
        panic!("one stage expected")
    };
    let kernel = default_schedule(Arc::clone(stage.compute()), &target).unwrap().lower();

    let module = generate(&kernel, &target).unwrap().to_string();

    let epilogue = &module[module.rfind("mma.sync").unwrap()..];
    let divides = |line: &&str| line.contains("div.u32") || line.contains("rem.u32");
    assert_eq!(epilogue.lines().filter(divides).count(), 32, "{module}");
}
