//! The kernels a group's stages run as: a run of stages whose intermediates
//! only later stages of it read is one chain, and every other stage runs
//! alone.

use crate::{add_one, tensor_type};
use ptxc_core::{Axis, DType};
use ptxc_graph::{
    F32Attr, Graph, GraphBuilder, LayerNormAttrs, LayerNormKind, NormOutputs, Op, Partitioned,
    SoftmaxAttrs, SoftmaxKind, StashType,
};
use ptxc_lower::{Binding, GroupKernel, KernelBindings, lower};

/// Each kernel of each group: `"stage"` alone, or `"chain of n"`.
fn kernels(graph: Graph) -> Vec<String> {
    let partitioned = Partitioned::one_node_per_group(graph).unwrap();
    let groups = lower(&partitioned).unwrap();
    groups
        .iter()
        .flat_map(|group| {
            group.kernels().into_iter().map(|kernel| match kernel {
                GroupKernel::Stage(_) => "stage".to_owned(),
                GroupKernel::Chain(chain) => format!("chain of {}", chain.stages().len()),
            })
        })
        .collect()
}

fn layer_norm(kind: LayerNormKind) -> Graph {
    let attrs = LayerNormAttrs {
        kind,
        axis: Axis::new(1),
        epsilon: F32Attr::new(1e-5),
        stash: StashType::F32,
    };
    let mut builder = GraphBuilder::new();
    let x = builder.add_input(tensor_type(DType::F16, &[2, 8]));
    let scale = builder.add_input(tensor_type(DType::F16, &[8]));
    let outputs = builder.add_node(Op::LayerNorm(attrs), vec![x, scale]).unwrap();
    builder.finish(outputs).unwrap()
}

#[test]
fn a_normalisation_s_statistics_and_its_result_are_one_chain() {
    let layer = kernels(layer_norm(LayerNormKind::Layer(NormOutputs::Normalized)));
    let rms = kernels(layer_norm(LayerNormKind::Rms));

    assert_eq!(layer, ["chain of 3"]);
    assert_eq!(rms, ["chain of 2"]);
}

#[test]
fn softmax_s_maximum_sum_and_result_are_one_chain() {
    let mut builder = GraphBuilder::new();
    let x = builder.add_input(tensor_type(DType::F32, &[2, 8]));
    let attrs = SoftmaxAttrs { kind: SoftmaxKind::Softmax, axis: Axis::new(1) };
    let out = add_one(&mut builder, Op::Softmax(attrs), &[x]);

    assert_eq!(kernels(builder.finish(vec![out]).unwrap()), ["chain of 3"]);
}

#[test]
fn statistics_read_after_the_result_keep_every_stage_alone() {
    let kinds = kernels(layer_norm(LayerNormKind::Layer(NormOutputs::WithStatistics)));

    assert_eq!(kinds, ["stage"; 4]);
}

#[test]
fn a_chain_reads_each_tensor_once_and_writes_its_root_s_outputs() {
    let graph = layer_norm(LayerNormKind::Layer(NormOutputs::Normalized));
    let inputs: Vec<_> = graph.inputs().iter().copied().collect();
    let output = *graph.outputs().iter().next().unwrap();
    let partitioned = Partitioned::one_node_per_group(graph).unwrap();
    let groups = lower(&partitioned).unwrap();
    let kernels = groups.iter().next().unwrap().kernels();

    let [GroupKernel::Chain(chain)] = &kernels[..] else { panic!("one chain") };

    let reads = inputs.iter().map(|&value| Binding::Value(value)).collect();
    assert_eq!(chain.bindings(), KernelBindings { reads, writes: vec![Binding::Value(output)] });
    assert_eq!(chain.chain().params().len(), 2);
}
