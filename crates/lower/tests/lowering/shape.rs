use crate::elementwise::lowered;
use crate::{add_one, stages, tensor_type};
use ptxc_core::{Axis, DType, Dim, Shape};
use ptxc_graph::{
    AxisPadding, DiagonalOffset, GraphBuilder, Op, PadAttrs, PadMode, Padding, RepeatCount,
    SliceAttrs, SliceAxis, SliceStep, SplitAttrs, TensorType, TileAttrs, TransposeAttrs,
    TriangularPart, TriluAttrs, UnaryOp,
};
use ptxc_graph::{Layout, Partitioned};
use ptxc_loop::print_compute;
use ptxc_lower::{LoweredGroup, lower};
use ptxc_testkit::golden;

fn tile(repeats: &[u64]) -> TileAttrs {
    TileAttrs { repeats: repeats.iter().copied().map(RepeatCount::new).collect() }
}

const fn padding(begin: u64, end: u64) -> AxisPadding {
    AxisPadding { begin: Padding::new(begin), end: Padding::new(end) }
}

/// A reshape of a channels-last `[2, 3, 2]` tensor to `[3, 4]`, whose
/// elements it reads in another order than they are stored, so it runs.
fn channels_last_reshape() -> String {
    let mut builder = GraphBuilder::new();
    let ty = tensor_type(DType::F32, &[2, 3, 2]).with_layout(Layout::ChannelsLast);
    let x = builder.add_input(ty);
    let target = Shape::new(vec![Dim::new(3), Dim::new(4)]).unwrap();
    let out = add_one(&mut builder, Op::Reshape(target), &[x]);
    let graph = builder.finish(vec![out]).unwrap();
    stages(graph).unwrap().iter().map(|stage| print_compute(stage.compute())).collect()
}

/// Whether `op` on an input of type `ty` lowers to a view of that input,
/// with no stages, rather than to stages alone.
fn is_view(op: Op, ty: TensorType) -> bool {
    let mut builder = GraphBuilder::new();
    let x = builder.add_input(ty);
    let out = add_one(&mut builder, op, &[x]);
    let graph = builder.finish(vec![out]).unwrap();
    let partitioned = Partitioned::one_node_per_group(graph).unwrap();
    let groups = lower(&partitioned).unwrap();
    let group = groups.iter().next().unwrap();
    let view = group.as_view().map(|view| (view.input(), view.output()));
    assert_eq!(view.is_some(), group.stages().is_empty());
    assert!(view.is_none_or(|ends| ends == (x, out)));
    view.is_some()
}

fn transpose(permutation: &[usize]) -> Op {
    let permutation = permutation.iter().copied().map(Axis::new).collect();
    Op::Transpose(TransposeAttrs { permutation })
}

#[test]
fn a_reshape_between_row_major_tensors_is_a_view_with_no_stages() {
    let target = Shape::new(vec![Dim::new(3), Dim::new(2)]).unwrap();

    assert!(is_view(Op::Reshape(target), tensor_type(DType::F32, &[2, 3])));
}

#[test]
fn a_transpose_that_moves_only_axes_of_length_1_is_a_view() {
    let one_token = tensor_type(DType::Bf16, &[1, 1, 16, 128]);
    let unit_moved_far = tensor_type(DType::F32, &[1, 3, 3]);

    assert!(is_view(transpose(&[0, 2, 1, 3]), one_token));
    assert!(is_view(transpose(&[1, 2, 0]), unit_moved_far));
}

#[test]
fn a_transpose_that_reorders_longer_axes_runs_though_others_have_length_1() {
    assert!(!is_view(transpose(&[0, 2, 1]), tensor_type(DType::F32, &[1, 3, 3])));
    assert!(!is_view(transpose(&[2, 1, 0]), tensor_type(DType::F32, &[2, 1, 2])));
}

#[test]
fn a_transpose_is_a_view_by_the_order_its_input_is_stored_in() {
    let channels_last =
        |dims: &[u64]| tensor_type(DType::F32, dims).with_layout(Layout::ChannelsLast);

    assert!(is_view(transpose(&[0, 2, 3, 1]), channels_last(&[2, 3, 4, 5])));
    assert!(!is_view(transpose(&[0, 1, 3, 2]), channels_last(&[2, 3, 4, 1])));
}

#[test]
fn views_and_permutations_read_through_index_arithmetic() {
    let definitions = [
        channels_last_reshape(),
        lowered(transpose(&[2, 0, 1]), &[(DType::I8, &[2, 3, 4])]),
        lowered(
            Op::Expand(Shape::new(vec![Dim::new(2), Dim::new(1)]).unwrap()),
            &[(DType::Bool, &[3])],
        ),
        lowered(Op::Tile(tile(&[2, 3])), &[(DType::F16, &[0, 2])]),
    ];

    golden::check("shape/views.txt", &definitions.join("\n")).unwrap();
}

#[test]
fn concat_and_slice_select_and_step_through_their_inputs() {
    let backwards = SliceAxis {
        axis: Axis::new(0),
        start: 4,
        step: SliceStep::new(-2).unwrap(),
        length: Dim::new(3),
    };
    let definitions = [
        lowered(
            Op::Concat(Axis::new(1)),
            &[(DType::F16, &[2, 1]), (DType::F16, &[2, 0]), (DType::F16, &[2, 3])],
        ),
        lowered(Op::Slice(SliceAttrs { axes: vec![backwards] }), &[(DType::F32, &[5])]),
    ];

    golden::check("shape/concat_slice.txt", &definitions.join("\n")).unwrap();
}

#[test]
fn split_is_a_stage_per_piece() {
    let attrs = SplitAttrs { axis: Axis::new(0), sizes: vec![Dim::new(1), Dim::new(3)] };
    let mut builder = GraphBuilder::new();
    let x = builder.add_input(tensor_type(DType::F32, &[4]));
    let pieces = builder.add_node(Op::Split(attrs), vec![x]).unwrap();
    let graph = builder.finish(pieces).unwrap();

    let definitions: String =
        stages(graph).unwrap().iter().map(|stage| print_compute(stage.compute())).collect();

    golden::check("shape/split.txt", &definitions).unwrap();
}

#[test]
fn padding_clamps_folds_or_reflects_its_reads() {
    let constant = PadAttrs { mode: PadMode::Constant, axes: vec![padding(1, 0), padding(0, 0)] };
    let reflect = PadAttrs {
        mode: PadMode::Reflect,
        axes: vec![padding(2, 1), padding(1, 0), padding(0, 0)],
    };
    let edge = PadAttrs { mode: PadMode::Edge, axes: vec![padding(0, 2)] };
    let wrap = PadAttrs { mode: PadMode::Wrap, axes: vec![padding(1, 2)] };
    let lower = TriluAttrs { part: TriangularPart::Lower, diagonal: DiagonalOffset::new(-1) };
    let definitions = [
        lowered(Op::Pad(constant), &[(DType::F32, &[2, 2]), (DType::F32, &[])]),
        lowered(Op::Pad(reflect), &[(DType::F32, &[4, 1, 2])]),
        lowered(Op::Pad(edge), &[(DType::F32, &[3])]),
        lowered(Op::Pad(wrap), &[(DType::F32, &[3])]),
        lowered(Op::Trilu(lower), &[(DType::I32, &[3, 3])]),
    ];

    golden::check("shape/pad_trilu.txt", &definitions.join("\n")).unwrap();
}

/// The one stage a reshape of `from` to `to` and a negation of it lower to
/// as one group: the reshape inlined into the negation's read.
fn negated_reshape(from: &[u64], to: &[u64]) -> String {
    let mut builder = GraphBuilder::new();
    let x = builder.add_input(tensor_type(DType::F32, from));
    let shape = Shape::new(to.iter().copied().map(Dim::new).collect()).unwrap();
    let reshaped = add_one(&mut builder, Op::Reshape(shape), &[x]);
    let out = add_one(&mut builder, Op::Unary(UnaryOp::Neg), &[reshaped]);
    let graph = builder.finish(vec![out]).unwrap();
    let nodes = graph.topological_order().unwrap();
    let partitioned = Partitioned::from_groups(graph, &[nodes]).unwrap();
    let groups = lower(&partitioned).unwrap();
    groups
        .iter()
        .flat_map(LoweredGroup::stages)
        .map(|stage| print_compute(stage.compute()))
        .collect()
}

#[test]
fn a_reshape_splitting_axes_reads_each_at_its_parts_row_major_position() {
    let split = negated_reshape(&[2, 8, 16], &[2, 8, 2, 8]);
    let merged = negated_reshape(&[2, 8, 2, 8], &[2, 8, 16]);
    let unit_in = negated_reshape(&[2, 8, 16, 1], &[2, 8, 2, 8]);
    let unit_out = negated_reshape(&[2, 8, 16], &[2, 8, 1, 2, 8]);

    assert!(split.contains("%i2 * 8 + %i3"), "{split}");
    for affine in [&split, &unit_in, &unit_out] {
        assert!(!affine.contains("floordiv"), "{affine}");
    }
    assert!(merged.contains("floordiv"), "{merged}");
}
