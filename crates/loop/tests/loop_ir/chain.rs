//! Chains of stages one kernel runs: which wirings make one.

use crate::compute_build::{binary, f32_const, load, shape};
use ptxc_core::Idx;
use ptxc_core::{DType, Dim, IndexVec, Layout};
use ptxc_loop::{
    BinaryOp, ChainError, ChainInput, ChainParamId, ChainStageId, ComputeBuilder, ComputeChain,
    ComputeDef, ComputeName, ReduceOp, TensorExpr, TensorName, TensorParam, TensorParamId, VarName,
    WorkloadKey,
};
use std::sync::Arc;

pub(crate) const ROWS: u64 = 4;
pub(crate) const COLUMNS: u64 = 6;

/// `mean[r] = sum over c of x[r, c] / COLUMNS` over `rows` rows.
pub(crate) fn row_mean(rows: u64) -> Arc<ComputeDef> {
    let mut compute = ComputeBuilder::new(ComputeName::new("mean"));
    let x = compute.input(TensorName::new("x"), DType::F32, shape(&[rows, COLUMNS]));
    let (_, row) = compute.spatial(VarName::new("r"), Dim::new(rows));
    let (axis, column) = compute.reduce_axis(VarName::new("c"), Dim::new(COLUMNS));
    let sum = TensorExpr::Reduce {
        op: ReduceOp::Sum,
        axes: vec![axis],
        body: Box::new(load(x, &[row, column])),
    };
    compute.output(TensorName::new("mean"), binary(BinaryOp::Div, sum, f32_const(6.0)));
    Arc::new(compute.finish().unwrap())
}

/// `y[r, c] = x[r, c] - mean[r]` over `rows` rows.
pub(crate) fn centered(rows: u64) -> Arc<ComputeDef> {
    let mut compute = ComputeBuilder::new(ComputeName::new("centered"));
    let x = compute.input(TensorName::new("x"), DType::F32, shape(&[rows, COLUMNS]));
    let mean = compute.input(TensorName::new("mean"), DType::F32, shape(&[rows]));
    let (_, row) = compute.spatial(VarName::new("r"), Dim::new(rows));
    let (_, column) = compute.spatial(VarName::new("c"), Dim::new(COLUMNS));
    let centred = binary(BinaryOp::Sub, load(x, &[row, column]), load(mean, &[row]));
    compute.output(TensorName::new("y"), centred);
    Arc::new(compute.finish().unwrap())
}

/// The kernel's one global input, `x`, of `rows` rows.
pub(crate) fn params(rows: u64) -> IndexVec<ChainParamId, TensorParam> {
    let x = TensorParam {
        name: TensorName::new("x"),
        dtype: DType::F32,
        shape: shape(&[rows, COLUMNS]),
        layout: Layout::RowMajor,
    };
    std::iter::once(x).collect()
}

/// The input reading `x`.
pub(crate) fn x() -> ChainInput {
    ChainInput::Param(ChainParamId::new(0))
}

/// The input reading the mean, the first stage's output.
pub(crate) fn mean() -> ChainInput {
    ChainInput::Stage(ChainStageId::new(0))
}

#[test]
fn a_row_statistic_and_the_stage_reading_it_make_a_chain() {
    let chain = ComputeChain::new(
        params(ROWS),
        vec![(row_mean(ROWS), vec![x()]), (centered(ROWS), vec![x(), mean()])],
    )
    .unwrap();

    assert_eq!(chain.root(), ChainStageId::new(1));
    assert_eq!(
        chain.readers(ChainStageId::new(0)),
        [(ChainStageId::new(1), TensorParamId::new(1))]
    );
}

#[test]
fn an_input_of_another_shape_than_the_tensor_it_reads_is_refused() {
    let stages = vec![(row_mean(ROWS + 1), vec![x()]), (centered(ROWS), vec![x(), mean()])];

    let refused = ComputeChain::new(params(ROWS), stages);

    assert_eq!(refused.unwrap_err(), ChainError::Mismatched { stage: 0, input: 0 });
}

#[test]
fn a_stage_reads_only_earlier_stages_and_the_chain_s_params() {
    let later = vec![
        (row_mean(ROWS), vec![x()]),
        (centered(ROWS), vec![x(), ChainInput::Stage(ChainStageId::new(1))]),
    ];
    let unknown = vec![
        (row_mean(ROWS), vec![ChainInput::Param(ChainParamId::new(1))]),
        (centered(ROWS), vec![x(), mean()]),
    ];

    assert_eq!(
        ComputeChain::new(params(ROWS), later).unwrap_err(),
        ChainError::NotEarlier { stage: 1, read: 1 }
    );
    assert_eq!(
        ComputeChain::new(params(ROWS), unknown).unwrap_err(),
        ChainError::UnknownParam { stage: 0, param: 1 }
    );
}

#[test]
fn every_stage_but_the_root_is_read_and_every_input_is_given() {
    let unread = vec![(row_mean(ROWS), vec![x()]), (row_mean(ROWS), vec![x()])];
    let short = vec![(row_mean(ROWS), vec![x()]), (centered(ROWS), vec![x()])];

    assert_eq!(ComputeChain::new(params(ROWS), unread).unwrap_err(), ChainError::Unread(0));
    assert_eq!(
        ComputeChain::new(params(ROWS), short).unwrap_err(),
        ChainError::Arity { stage: 1, given: 1, expected: 2 }
    );
    assert_eq!(ComputeChain::new(params(ROWS), Vec::new()).unwrap_err(), ChainError::Empty);
}

/// The mean, then the centred rows reading it, over `rows` rows.
fn centring(rows: u64) -> ComputeChain {
    ComputeChain::new(
        params(rows),
        vec![(row_mean(rows), vec![x()]), (centered(rows), vec![x(), mean()])],
    )
    .unwrap()
}

#[test]
fn a_chain_s_key_is_its_stages_and_their_wiring_and_no_stage_s_alone() {
    let key = WorkloadKey::of_chain(&centring(ROWS));

    assert_eq!(key, WorkloadKey::of_chain(&centring(ROWS)));
    assert_ne!(key, WorkloadKey::of_chain(&centring(ROWS + 1)));
    assert_ne!(key, WorkloadKey::of(&centered(ROWS)));
    assert_ne!(key, WorkloadKey::of(&row_mean(ROWS)));
}
