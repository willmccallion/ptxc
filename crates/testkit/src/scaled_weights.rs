//! Products by small integers each multiplied by a scale, as a model's
//! dequantized weights are, for the loop, schedule and GPU tests.
//!
//! NOTE: these are test code shared as a library. A builder handed a case
//! it cannot build has a bug, so it panics rather than returning an error
//! (D52).

#![expect(
    clippy::unwrap_used,
    clippy::missing_panics_doc,
    reason = "test builders panic on cases they build wrong (D52)"
)]

use ptxc_core::float::Overflow;
use ptxc_core::{DType, Dim, Shape};
use ptxc_loop::{
    BinaryOp, ComputeBuilder, ComputeDef, ComputeName, ExprId, ReduceOp, TensorExpr, TensorName,
    TileOrder, VarName,
};
use std::sync::Arc;

/// Which weights share a scale.
#[derive(Clone, Copy, Debug)]
pub enum Scales {
    /// Each run of this many along the depth of a column.
    Blocks(u64),
    /// Each column.
    Columns,
}

/// `out[i, j] = sum over k of a[i, k] * (b * s)`, each weight of `b` times
/// its scale of `s` rounded to a float before the product.
#[derive(Clone, Copy, Debug)]
pub struct ScaledProduct {
    /// The type of `a`, of `s`, and of each scaled weight.
    pub float: DType,
    /// The type of `b`.
    pub weights: DType,
    /// The rows, columns and depth.
    pub extents: [u64; 3],
    /// How `b` and `s` hold their matrices of depth by columns: transposed,
    /// their depth is innermost.
    pub order: TileOrder,
    /// Which weights share a scale.
    pub scales: Scales,
}

impl ScaledProduct {
    /// The product's definition.
    pub fn compute(&self) -> Arc<ComputeDef> {
        let [rows, columns, depth] = self.extents;
        let scale_dims = match self.scales {
            Scales::Blocks(block) => self.stored(depth.div_ceil(block), columns).to_vec(),
            Scales::Columns => vec![columns],
        };
        let mut compute = ComputeBuilder::new(ComputeName::new("product"));
        let inputs = [
            ("a", self.float, vec![rows, depth]),
            ("b", self.weights, self.stored(depth, columns).to_vec()),
            ("s", self.float, scale_dims),
        ];
        let [lhs, weights, scales] = inputs
            .map(|(name, dtype, dims)| compute.input(TensorName::new(name), dtype, shape(&dims)));
        let (_, row) = compute.spatial(VarName::new("i"), Dim::new(rows));
        let (_, column) = compute.spatial(VarName::new("j"), Dim::new(columns));
        let (k_axis, k) = compute.reduce_axis(VarName::new("k"), Dim::new(depth));
        let scale_index = self.scale_index(&mut compute, [column, k]);
        let weight = TensorExpr::load(weights, self.stored(k, column).to_vec());
        let scaled = times(
            cast(self.weights, DType::F32, weight),
            cast(self.float, DType::F32, TensorExpr::load(scales, scale_index)),
        );
        let rounded = cast(DType::F32, self.float, scaled);
        let left = cast(self.float, DType::F32, TensorExpr::load(lhs, vec![row, k]));
        let body = Box::new(times(left, cast(self.float, DType::F32, rounded)));
        let sum = TensorExpr::Reduce { op: ReduceOp::Sum, axes: vec![k_axis], body };
        compute.output(TensorName::new("out"), sum);
        Arc::new(compute.finish().unwrap())
    }

    /// What `b` or `s` has `along_depth` and along its columns, in the order
    /// it stores them.
    const fn stored<T: Copy>(&self, along_depth: T, columns: T) -> [T; 2] {
        match self.order {
            TileOrder::RowMajor => [along_depth, columns],
            TileOrder::Transposed => [columns, along_depth],
        }
    }

    /// Where `s` holds the scale of the weight at `k` of `column`.
    fn scale_index(&self, compute: &mut ComputeBuilder, [column, k]: [ExprId; 2]) -> Vec<ExprId> {
        let Scales::Blocks(block) = self.scales else { return vec![column] };
        let block = compute.exprs().constant(i64::try_from(block).unwrap());
        let of_block = compute.exprs().floor_div(k, block);
        self.stored(of_block, column).to_vec()
    }
}

fn shape(dims: &[u64]) -> Shape {
    Shape::new(dims.iter().copied().map(Dim::new).collect()).unwrap()
}

/// `value`, of type `from`, as `to`.
fn cast(from: DType, to: DType, value: TensorExpr) -> TensorExpr {
    if from == to {
        return value;
    }
    TensorExpr::Cast { to, overflow: Overflow::Saturate, value: Box::new(value) }
}

fn times(a: TensorExpr, b: TensorExpr) -> TensorExpr {
    TensorExpr::Binary(BinaryOp::Mul, Box::new(a), Box::new(b))
}
