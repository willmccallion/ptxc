//! Attention as one softmax sum (D111), as a compute definition the loop IR,
//! schedule, codegen and device tests share, with inputs for it.
//!
//! NOTE: test code shared as a library. A builder handed a case it cannot
//! build has a bug, so it panics rather than returning an error (D52).

#![expect(
    clippy::unwrap_used,
    clippy::missing_panics_doc,
    reason = "test builders panic on cases they build wrong (D52)"
)]

use ptxc_core::{DType, Dim, HostTensor, Shape, TensorData};
use ptxc_loop::{
    BinaryOp, ComputeBuilder, ComputeDef, ComputeName, ReduceOp, Scalar, TensorExpr, TensorName,
    VarName,
};
use std::sync::Arc;

/// `rows` queries attending over `keys` keys of `depth` elements, each with
/// a value of `width` elements.
#[derive(Clone, Copy, Debug)]
pub struct Attention {
    /// The queries, each an output row.
    pub rows: u64,
    /// The keys.
    pub keys: u64,
    /// The elements of a query and a key.
    pub depth: u64,
    /// The elements of a value and an output row.
    pub width: u64,
}

/// The factor scaling each query and key's product.
pub const SCALE: f64 = 0.5;

fn shape(dims: &[u64]) -> Shape {
    Shape::new(dims.iter().copied().map(Dim::new).collect()).unwrap()
}

fn mul(lhs: TensorExpr, rhs: TensorExpr) -> TensorExpr {
    TensorExpr::Binary(BinaryOp::Mul, Box::new(lhs), Box::new(rhs))
}

/// `y[row, e] = softmax sum over key of SCALE * q[row] . k[key], v[key, e]`,
/// with a key hidden (its logit negative infinity) where `hidden[row, key]`
/// holds, if `masked`.
pub fn attention(extents: Attention, masked: bool) -> Arc<ComputeDef> {
    let Attention { rows, keys, depth, width } = extents;
    let mut compute = ComputeBuilder::new(ComputeName::new("attention"));
    let query = compute.input(TensorName::new("q"), DType::F32, shape(&[rows, depth]));
    let key_input = compute.input(TensorName::new("k"), DType::F32, shape(&[keys, depth]));
    let value = compute.input(TensorName::new("v"), DType::F32, shape(&[keys, width]));
    let hidden =
        masked.then(|| compute.input(TensorName::new("hidden"), DType::Bool, shape(&[rows, keys])));
    let (_, row) = compute.spatial(VarName::new("row"), Dim::new(rows));
    let (_, element) = compute.spatial(VarName::new("e"), Dim::new(width));
    let (key_axis, key) = compute.reduce_axis(VarName::new("key"), Dim::new(keys));
    let (depth_axis, at) = compute.reduce_axis(VarName::new("d"), Dim::new(depth));
    let product =
        mul(TensorExpr::load(query, vec![row, at]), TensorExpr::load(key_input, vec![key, at]));
    let sum =
        TensorExpr::Reduce { op: ReduceOp::Sum, axes: vec![depth_axis], body: Box::new(product) };
    let scaled = mul(TensorExpr::Const(Scalar::float(DType::F32, SCALE).unwrap()), sum);
    let logit = match hidden {
        Some(hidden) => TensorExpr::Select {
            condition: Box::new(TensorExpr::load(hidden, vec![row, key])),
            then: Box::new(TensorExpr::Const(Scalar::lowest(DType::F32))),
            otherwise: Box::new(scaled),
        },
        None => scaled,
    };
    let weighted = TensorExpr::SoftmaxSum {
        axis: key_axis,
        logit: Box::new(logit),
        value: Box::new(TensorExpr::load(value, vec![key, element])),
    };
    compute.output(TensorName::new("y"), weighted);
    Arc::new(compute.finish().unwrap())
}

/// `count` values in `[-2, 2)`, the same for each `seed`.
fn values(count: u64, seed: u32) -> Vec<f32> {
    let mut state = seed;
    (0..count)
        .map(|_| {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            let high = u16::try_from(state >> 16).unwrap();
            f32::from(high) / 16384.0 - 2.0
        })
        .collect()
}

/// An attention's inputs: queries, keys and values, and which keys each
/// row hides, row-major.
#[derive(Clone, Debug)]
pub struct AttentionInputs {
    /// The queries, `[rows, depth]`.
    pub q: Vec<f32>,
    /// The keys, `[keys, depth]`.
    pub k: Vec<f32>,
    /// The values, `[keys, width]`.
    pub v: Vec<f32>,
    /// Whether each row hides each key, `[rows, keys]`, if masked.
    pub hidden: Option<Vec<bool>>,
}

impl AttentionInputs {
    /// Fixed pseudo-random queries, keys and values in `[-2, 2)`, and
    /// `hidden`.
    pub fn new(extents: Attention, hidden: Option<Vec<bool>>) -> Self {
        let Attention { rows, keys, depth, width } = extents;
        Self {
            q: values(rows * depth, 1),
            k: values(keys * depth, 2),
            v: values(keys * width, 3),
            hidden,
        }
    }

    /// The inputs as tensors, in the definition's order.
    pub fn tensors(&self, extents: Attention) -> Vec<HostTensor> {
        let Attention { rows, keys, depth, width } = extents;
        let tensor = |dims: &[u64], data: TensorData| HostTensor::new(shape(dims), data).unwrap();
        let mut tensors = vec![
            tensor(&[rows, depth], TensorData::F32(self.q.clone())),
            tensor(&[keys, depth], TensorData::F32(self.k.clone())),
            tensor(&[keys, width], TensorData::F32(self.v.clone())),
        ];
        if let Some(hidden) = &self.hidden {
            tensors.push(tensor(&[rows, keys], TensorData::Bool(hidden.clone())));
        }
        tensors
    }
}
