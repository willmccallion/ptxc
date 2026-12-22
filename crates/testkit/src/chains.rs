//! A chain of stages one kernel runs (D142): each row's sum, then the row
//! with its sum taken away.
//!
//! NOTE: test code shared as a library. A builder handed a case it cannot
//! build has a bug, so it panics rather than returning an error (D52).

#![expect(
    clippy::unwrap_used,
    clippy::missing_panics_doc,
    reason = "test builders panic on cases they build wrong (D52)"
)]

use ptxc_core::{DType, Dim, Idx, Layout, Shape};
use ptxc_loop::{
    BinaryOp, ChainInput, ChainParamId, ChainStageId, ComputeBuilder, ComputeChain, ComputeName,
    ReduceOp, TensorExpr, TensorName, TensorParam, VarName,
};
use std::sync::Arc;

fn shape(dims: &[u64]) -> Shape {
    Shape::new(dims.iter().copied().map(Dim::new).collect()).unwrap()
}

/// `sum[r] = sum over c of x[r, c]`, then `y[r, c] = x[r, c] - sum[r]`,
/// over `[rows, columns]` of f32, as one chain.
pub fn centring([rows, columns]: [u64; 2]) -> Arc<ComputeChain> {
    let mut sum = ComputeBuilder::new(ComputeName::new("sum"));
    let x = sum.input(TensorName::new("x"), DType::F32, shape(&[rows, columns]));
    let (_, row) = sum.spatial(VarName::new("r"), Dim::new(rows));
    let (axis, column) = sum.reduce_axis(VarName::new("c"), Dim::new(columns));
    let body = Box::new(TensorExpr::load(x, vec![row, column]));
    sum.output(
        TensorName::new("sum"),
        TensorExpr::Reduce { op: ReduceOp::Sum, axes: vec![axis], body },
    );

    let mut centred = ComputeBuilder::new(ComputeName::new("centred"));
    let x = centred.input(TensorName::new("x"), DType::F32, shape(&[rows, columns]));
    let sums = centred.input(TensorName::new("sum"), DType::F32, shape(&[rows]));
    let (_, row) = centred.spatial(VarName::new("r"), Dim::new(rows));
    let (_, column) = centred.spatial(VarName::new("c"), Dim::new(columns));
    let difference = TensorExpr::Binary(
        BinaryOp::Sub,
        Box::new(TensorExpr::load(x, vec![row, column])),
        Box::new(TensorExpr::load(sums, vec![row])),
    );
    centred.output(TensorName::new("y"), difference);

    let param = TensorParam {
        name: TensorName::new("x"),
        dtype: DType::F32,
        shape: shape(&[rows, columns]),
        layout: Layout::RowMajor,
    };
    let x = ChainInput::Param(ChainParamId::new(0));
    let first = ChainInput::Stage(ChainStageId::new(0));
    let stages = vec![
        (Arc::new(sum.finish().unwrap()), vec![x]),
        (Arc::new(centred.finish().unwrap()), vec![x, first]),
    ];
    Arc::new(ComputeChain::new(std::iter::once(param).collect(), stages).unwrap())
}
