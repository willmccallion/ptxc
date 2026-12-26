//! The rule whose warps share a row's keys: which softmax sums take it, what
//! a lane holds in registers, and that it never changes a result.

use crate::shape;
use ptxc_core::{DType, Dim, HostTensor, TensorData};
use ptxc_loop::{
    BinaryOp, ComputeBuilder, ComputeDef, ComputeName, ExprId, LoweredKernel, ReduceOp, TensorExpr,
    TensorName, VarName, print_kernel, run,
};
use ptxc_schedule::{Point, Sketch, default_sketch, sketches};
use ptxc_target::{SmVersion, Target, preset};
use ptxc_testkit::golden;
use ptxc_testkit::softmax_sum::{Attention, AttentionInputs, attention, typed_attention};
use std::sync::Arc;

fn target() -> Target {
    preset(SmVersion::SM_89).unwrap()
}

/// `compute`'s kernel under `rule` at `point`, or its default without one.
fn kernel(compute: &Arc<ComputeDef>, rule: &str, point: Option<Point>) -> LoweredKernel {
    let found = sketches(compute, &target());
    let sketch = found.iter().find(|sketch| sketch.rule() == rule).unwrap();
    let point = point.unwrap_or_else(|| sketch.default_point(&target()));
    sketch.sketched(&point, &target()).unwrap().kernel
}

/// The rule and point `rows` rows of f32 attention over `keys` keys of
/// `size` elements take by default.
fn default_choice([rows, keys, size]: [u64; 3]) -> (&'static str, Vec<u64>) {
    let extents = Attention { rows, keys, depth: size, width: size };
    let sketch: Sketch = default_sketch(&attention(extents, false), &target());
    (sketch.rule(), sketch.default_point(&target()).values().to_vec())
}

#[test]
fn few_rows_share_their_keys_between_warps_and_many_take_a_thread_each() {
    assert_eq!(default_choice([1, 64, 64]), ("key_warps", vec![32, 2]));
    assert_eq!(default_choice([33, 64, 64]), ("key_warps", vec![16, 2]));
    assert_eq!(default_choice([4096, 64, 64]), ("key_warps", vec![4, 2]));
    assert_eq!(default_choice([4097, 64, 64]).0, "thread_per_row");
    // Elements and depth shorter than a warp leave lanes idle.
    assert_eq!(default_choice([1, 64, 31]).0, "thread_per_row");
    assert_eq!(default_choice([1, 0, 64]).0, "thread_per_row");
}

#[test]
fn a_lane_loads_its_share_of_the_query_once_and_of_each_key_and_value() {
    let extents = Attention { rows: 1, keys: 64, depth: 128, width: 128 };
    let compute = typed_attention(extents, false, DType::Bf16);

    let text = print_kernel(&kernel(&compute, "key_warps", None));

    golden::check("key_warps.txt", &text).unwrap();
}

/// The elements of each vectorized load, of Q, of K and of V, in the kernel
/// of attention in `dtype` over a `depth` and elements `width` long.
fn load_lengths(dtype: DType, [depth, width]: [u64; 2]) -> Vec<String> {
    let extents = Attention { rows: 1, keys: 64, depth, width };
    let compute = typed_attention(extents, false, dtype);
    // Few warps, as the widest outputs' partial sums outgrow shared memory.
    let text = print_kernel(&kernel(&compute, "key_warps", Some(Point::new(vec![4, 2]))));
    let vectors = text.lines().filter(|line| line.trim_end().ends_with("vectorize {"));
    vectors.map(|line| line.split_whitespace().nth(3).unwrap().to_owned()).collect()
}

#[test]
fn a_lane_takes_its_share_in_the_longest_loads_that_divide_it() {
    assert_eq!(load_lengths(DType::Bf16, [128, 64]), ["4", "4", "2"]);
    // 16 bytes are the longest load: 8 elements of bf16 and 4 of f32.
    assert_eq!(load_lengths(DType::Bf16, [512, 512]), ["8", "8", "8"]);
    assert_eq!(load_lengths(DType::F32, [512, 512]), ["4", "4", "4"]);
    // A share of 6 elements is three loads of 2.
    assert_eq!(load_lengths(DType::Bf16, [192, 128]), ["2", "2", "4"]);
}

#[test]
fn lanes_whose_shares_are_uneven_hold_nothing() {
    for [depth, width] in [[40, 64], [64, 40]] {
        let extents = Attention { rows: 1, keys: 64, depth, width };
        let compute = typed_attention(extents, false, DType::Bf16);

        let text = print_kernel(&kernel(&compute, "key_warps", None));

        assert!(!text.contains("_local"), "{text}");
    }
}

/// `kernel`'s output on `inputs`, in f32.
fn floats(kernel: &LoweredKernel, inputs: &[HostTensor]) -> Vec<f32> {
    match run(kernel, inputs).unwrap()[0].data() {
        TensorData::F32(values) => values.clone(),
        TensorData::F16(values) => values.iter().map(|value| value.to_f32()).collect(),
        other => panic!("{other:?}"),
    }
}

/// Checks that `compute` gives on `inputs` at each of `points` of the rule
/// what a thread per row does, within `tolerance`, as the sums' order differs.
fn check_points(
    points: &[[u64; 2]],
    compute: &Arc<ComputeDef>,
    inputs: &[HostTensor],
    tolerance: f32,
) {
    let expected = floats(&kernel(compute, "thread_per_row", None), inputs);
    for point in points {
        let shared = kernel(compute, "key_warps", Some(Point::new(point.to_vec())));
        let actual = floats(&shared, inputs);
        let close = actual.iter().zip(&expected).all(|(a, e)| (a - e).abs() <= tolerance);
        assert!(close, "{point:?}");
    }
}

/// Checks every point on attention of f32 or f16 inputs `depth` deep and
/// `width` wide.
fn check_every_point([depth, width]: [u64; 2]) {
    let points = [4, 8, 16, 32].map(|warps| [1, 2, 4, 8].map(|key_tile| [warps, key_tile]));
    let extents = Attention { rows: 2, keys: 37, depth, width };
    let inputs = AttentionInputs::new(extents, None);
    let single = attention(extents, false);
    let half = typed_attention(extents, false, DType::F16);

    check_points(points.as_flattened(), &single, &inputs.tensors(extents), 1e-5);
    check_points(points.as_flattened(), &half, &inputs.half_tensors(extents), 4e-3);
}

#[test]
fn every_point_computes_the_thread_per_row_result_where_shares_are_uneven() {
    check_every_point([40, 33]);
}

#[test]
fn every_point_computes_the_thread_per_row_result_where_a_share_is_one_load() {
    check_every_point([64, 128]);
}

#[test]
fn every_point_computes_the_thread_per_row_result_where_a_share_is_several_loads() {
    check_every_point([192, 96]);
}

#[test]
fn every_point_computes_the_thread_per_row_result_where_a_share_is_one_element() {
    check_every_point([32, 32]);
}

/// The axes of an `indexed` attention.
#[derive(Clone, Copy)]
struct Axes {
    row: ExprId,
    key: ExprId,
    depth: ExprId,
    element: ExprId,
}

/// Where an attention reads its queries, keys and values.
type Indices = fn(&mut ComputeBuilder, Axes) -> [[ExprId; 2]; 3];

/// The rows and columns every operand of an `indexed` attention has.
const STORED: [u64; 2] = [37, 128];

/// What an `indexed` attention sums.
#[derive(Clone, Copy)]
enum Values {
    /// An input of their own.
    Own,
    /// The keys.
    Keys,
}

/// f32 attention of 2 rows over 35 keys, 64 deep and wide, summing `values`,
/// on operands of `STORED` read at `indices`.
fn indexed(indices: Indices, values: Values) -> Arc<ComputeDef> {
    let mut compute = ComputeBuilder::new(ComputeName::new("attention"));
    let mut input = |name| compute.input(TensorName::new(name), DType::F32, shape(&STORED));
    let (q, k) = (input("q"), input("k"));
    let v = match values {
        Values::Own => input("v"),
        Values::Keys => k,
    };
    let (_, row) = compute.spatial(VarName::new("row"), Dim::new(2));
    let (_, element) = compute.spatial(VarName::new("e"), Dim::new(64));
    let (key_axis, key) = compute.reduce_axis(VarName::new("key"), Dim::new(35));
    let (depth_axis, depth) = compute.reduce_axis(VarName::new("d"), Dim::new(64));
    let [at_q, at_k, at_v] = indices(&mut compute, Axes { row, key, depth, element });
    let load = |tensor, at: [ExprId; 2]| Box::new(TensorExpr::load(tensor, at.to_vec()));
    let body = Box::new(TensorExpr::Binary(BinaryOp::Mul, load(q, at_q), load(k, at_k)));
    let logit = TensorExpr::Reduce { op: ReduceOp::Sum, axes: vec![depth_axis], body };
    let weighted = TensorExpr::SoftmaxSum {
        axis: key_axis,
        logit: Box::new(logit),
        value: load(v, at_v),
        visible: None,
    };
    compute.output(TensorName::new("y"), weighted);
    Arc::new(compute.finish().unwrap())
}

/// Checks the default point of `compute`, an `indexed` attention, and says
/// whether its lanes hold their operands.
fn holds_operands(compute: &Arc<ComputeDef>) -> bool {
    let [rows, columns] = STORED;
    let extents = Attention { rows, keys: rows, depth: columns, width: columns };
    let mut inputs = AttentionInputs::new(extents, None).tensors(extents);
    inputs.truncate(compute.inputs().len());
    check_points(&[[32, 2]], compute, &inputs, 1e-5);
    print_kernel(&kernel(compute, "key_warps", None)).contains("_local")
}

const fn plain(_: &mut ComputeBuilder, axes: Axes) -> [[ExprId; 2]; 3] {
    let Axes { row, key, depth, element } = axes;
    [[row, depth], [key, depth], [key, element]]
}

/// `index mod 32`, which a run of adjacent elements does not follow.
fn wrapped(compute: &mut ComputeBuilder, index: ExprId) -> ExprId {
    let lanes = compute.exprs().constant(32);
    compute.exprs().floor_mod(index, lanes)
}

/// `index` past the first 64 elements.
fn shifted(compute: &mut ComputeBuilder, index: ExprId) -> ExprId {
    let first = compute.exprs().constant(64);
    compute.exprs().add(index, first)
}

#[test]
fn lanes_hold_operands_whose_runs_are_adjacent() {
    let offset: Indices = |compute, axes| {
        let [q, [key, depth], v] = plain(compute, axes);
        [q, [key, shifted(compute, depth)], v]
    };

    assert!(holds_operands(&indexed(plain, Values::Own)));
    assert!(holds_operands(&indexed(offset, Values::Own)));
}

#[test]
fn lanes_hold_nothing_where_an_operand_s_runs_are_not_adjacent() {
    let wrapped_query: Indices = |compute, axes| {
        let [[row, depth], k, v] = plain(compute, axes);
        [[row, wrapped(compute, depth)], k, v]
    };
    let wrapped_key: Indices = |compute, axes| {
        let [q, [key, depth], v] = plain(compute, axes);
        let depth = wrapped(compute, depth);
        [q, [key, shifted(compute, depth)], v]
    };
    let wrapped_value: Indices = |compute, axes| {
        let [q, k, [key, element]] = plain(compute, axes);
        [q, k, [key, wrapped(compute, element)]]
    };
    let every_other: Indices = |compute, axes| {
        let [q, [key, depth], v] = plain(compute, axes);
        let two = compute.exprs().constant(2);
        [q, [key, compute.exprs().mul(depth, two)], v]
    };

    for indices in [wrapped_query, wrapped_key, wrapped_value, every_other] {
        assert!(!holds_operands(&indexed(indices, Values::Own)));
    }
}

#[test]
fn lanes_hold_nothing_of_a_tensor_read_twice_or_a_query_that_changes_with_the_key() {
    let query_per_key: Indices = |compute, axes| {
        let [[row, depth], k, v] = plain(compute, axes);
        [[compute.exprs().add(row, axes.key), depth], k, v]
    };

    assert!(!holds_operands(&indexed(plain, Values::Keys)));
    assert!(!holds_operands(&indexed(query_per_key, Values::Own)));
}
