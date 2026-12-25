//! Products tensorized onto `mma`, and inputs whose every sum of products
//! is exact in any order, so a tensorized kernel matches the serial one bit
//! for bit (D58). The loop, codegen and GPU tests share them.
//!
//! NOTE: these are test code shared as a library. A builder handed a case
//! it cannot build has a bug, so it panics rather than returning an error
//! (D52).

#![expect(
    clippy::unwrap_used,
    clippy::panic,
    clippy::missing_panics_doc,
    reason = "test builders panic on cases they build wrong (D52)"
)]

use ptxc_core::float::{Bf16, F8E4M3Fn, F8E5M2, F16, Overflow};
use ptxc_core::{DType, Dim, HostTensor, I4, Idx, Shape, TensorData};
use ptxc_loop::{
    BinaryOp, ComputeBuilder, ComputeDef, ComputeName, ExprId, LoopId, Open, Primitive, ReduceOp,
    Schedule, SplitFactor, TensorExpr, TensorName, TensorParamId, ThreadAxis, TileOrder, VarName,
};
use ptxc_target::MmaInstruction;
use std::fmt;
use std::sync::Arc;

/// The loads a product multiplies, from its inputs `a` and `b` and its
/// `i`, `j` and `k`, in the order it multiplies them.
pub type Loads = dyn FnOnce(
    &mut ComputeBuilder,
    [TensorParamId; 2],
    [ExprId; 3],
) -> [(TensorParamId, Vec<ExprId>); 2];

/// The inputs of a product, by their shapes, and the loads it multiplies.
pub struct Operands {
    /// The shapes of `a` and `b`.
    pub shapes: [Vec<u64>; 2],
    /// The loads.
    pub loads: Box<Loads>,
}

impl fmt::Debug for Operands {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Operands").field("shapes", &self.shapes).finish_non_exhaustive()
    }
}

impl Operands {
    /// `a[i, k]` and `b[k, j]` over `extents`, `b` holding its `k × n`
    /// matrix in `b_order`.
    pub fn matmul([rows, columns, depth]: [u64; 3], b_order: TileOrder) -> Self {
        let b_shape = match b_order {
            TileOrder::RowMajor => vec![depth, columns],
            TileOrder::Transposed => vec![columns, depth],
        };
        let loads =
            move |_: &mut ComputeBuilder, [a, b]: [TensorParamId; 2], [i, j, k]: [ExprId; 3]| {
                let b_index = match b_order {
                    TileOrder::RowMajor => vec![k, j],
                    TileOrder::Transposed => vec![j, k],
                };
                [(a, vec![i, k]), (b, b_index)]
            };
        Self { shapes: [vec![rows, depth], b_shape], loads: Box::new(loads) }
    }
}

fn shape(dims: &[u64]) -> Shape {
    Shape::new(dims.iter().copied().map(Dim::new).collect()).unwrap()
}

/// `out[i, j] = sum over k of x * y` over `extents`, `x` and `y` the loads
/// of `operands`, of `instruction`'s multiplicand type, each widened to its
/// accumulator's.
pub fn product(
    instruction: MmaInstruction,
    extents: [u64; 3],
    operands: Operands,
) -> Arc<ComputeDef> {
    stored_product(instruction, [instruction.multiplicands; 2], extents, operands)
}

/// `product` of `a` and `b` in the types `stored`, one of another type than
/// `instruction`'s multiplicands cast to it as it is loaded.
pub fn stored_product(
    instruction: MmaInstruction,
    stored: [DType; 2],
    [rows, columns, depth]: [u64; 3],
    operands: Operands,
) -> Arc<ComputeDef> {
    let mut compute = ComputeBuilder::new(ComputeName::new("product"));
    let [a_shape, b_shape] = &operands.shapes;
    let [a_dtype, b_dtype] = stored;
    let inputs = [("a", a_dtype, a_shape), ("b", b_dtype, b_shape)]
        .map(|(name, dtype, dims)| compute.input(TensorName::new(name), dtype, shape(dims)));
    let (_, row) = compute.spatial(VarName::new("i"), Dim::new(rows));
    let (_, column) = compute.spatial(VarName::new("j"), Dim::new(columns));
    let (k_axis, k) = compute.reduce_axis(VarName::new("k"), Dim::new(depth));
    let widened = |to: DType, value: TensorExpr| TensorExpr::Cast {
        to,
        overflow: Overflow::Saturate,
        value: Box::new(value),
    };
    let [x, y] = (operands.loads)(&mut compute, inputs, [row, column, k]).map(|(tensor, index)| {
        let read = TensorExpr::load(tensor, index);
        let is_multiplicand = stored[tensor.index()] == instruction.multiplicands;
        let multiplicand =
            if is_multiplicand { read } else { widened(instruction.multiplicands, read) };
        Box::new(widened(instruction.accumulator, multiplicand))
    });
    let body = Box::new(TensorExpr::Binary(BinaryOp::Mul, x, y));
    let sum = TensorExpr::Reduce { op: ReduceOp::Sum, axes: vec![k_axis], body };
    compute.output(TensorName::new("out"), sum);
    Arc::new(compute.finish().unwrap())
}

/// What an 8-bit product adds to its sum before saturating it to `i8`
/// (`epilogue_product`).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Epilogue {
    /// `r[i, j]`, `i8`, read at the output's own position; `c[j]`, `i32`, a
    /// value per column, and `c[0]`, the same tensor's first; and `s[i]`,
    /// `i32`, a value per row.
    Biased,
    /// `c[g[j]]`, the column's value gathered through `g`, `i64`.
    Gathered,
}

/// `out[i, j] = saturate_i8(sum over k of a[i, k] * b[k, j] + epilogue)`
/// over `extents`, `a` and `b` of `instruction`'s 8-bit multiplicand type,
/// summed in `i32`.
pub fn epilogue_product(
    instruction: MmaInstruction,
    [rows, columns, depth]: [u64; 3],
    epilogue: Epilogue,
) -> Arc<ComputeDef> {
    let mut compute = ComputeBuilder::new(ComputeName::new("product"));
    let multiplicands = instruction.multiplicands;
    let lhs = compute.input(TensorName::new("a"), multiplicands, shape(&[rows, depth]));
    let rhs = compute.input(TensorName::new("b"), multiplicands, shape(&[depth, columns]));
    let (_, row) = compute.spatial(VarName::new("i"), Dim::new(rows));
    let (_, column) = compute.spatial(VarName::new("j"), Dim::new(columns));
    let (sum_axis, step) = compute.reduce_axis(VarName::new("k"), Dim::new(depth));
    let wide = |value: TensorExpr| TensorExpr::Cast {
        to: DType::I32,
        overflow: Overflow::Saturate,
        value: Box::new(value),
    };
    let body = TensorExpr::Binary(
        BinaryOp::Mul,
        Box::new(wide(TensorExpr::load(lhs, vec![row, step]))),
        Box::new(wide(TensorExpr::load(rhs, vec![step, column]))),
    );
    let sum = TensorExpr::Reduce { op: ReduceOp::Sum, axes: vec![sum_axis], body: Box::new(body) };
    let add = |first: TensorExpr, second: TensorExpr| {
        TensorExpr::Binary(BinaryOp::Add, Box::new(first), Box::new(second))
    };
    let added = match epilogue {
        Epilogue::Biased => {
            let residual = compute.input(TensorName::new("r"), DType::I8, shape(&[rows, columns]));
            let by_column = compute.input(TensorName::new("c"), DType::I32, shape(&[columns]));
            let by_row = compute.input(TensorName::new("s"), DType::I32, shape(&[rows]));
            let with_residual = add(sum, wide(TensorExpr::load(residual, vec![row, column])));
            let with_column = add(with_residual, TensorExpr::load(by_column, vec![column]));
            let first = compute.exprs().constant(0);
            let with_first = add(with_column, TensorExpr::load(by_column, vec![first]));
            add(with_first, TensorExpr::load(by_row, vec![row]))
        }
        Epilogue::Gathered => {
            let by_column = compute.input(TensorName::new("c"), DType::I32, shape(&[columns]));
            let gather = compute.input(TensorName::new("g"), DType::I64, shape(&[columns]));
            let gathered = compute.loaded_index(VarName::new("gathered"), gather, vec![column]);
            add(sum, TensorExpr::load(by_column, vec![gathered]))
        }
    };
    let saturated =
        TensorExpr::Cast { to: DType::I8, overflow: Overflow::Saturate, value: Box::new(added) };
    compute.output(TensorName::new("out"), saturated);
    Arc::new(compute.finish().unwrap())
}

/// Whether a tensorized nest's block loops are bound to the grid.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Blocks {
    /// On `blockIdx.y` (rows) and `blockIdx.x` (columns).
    Bound,
    /// Run one after another in a single block.
    Serial,
}

/// How a warp's array of tiles is looped over.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum TileLoops {
    /// As counted loops.
    Rolled,
    /// Unrolled, so each tile's fragments are at constant places.
    Unrolled,
}

/// How a tensorized product's work is laid out: tiles per warp along rows
/// and columns, warps per block along rows, the block loops and the loops
/// over each warp's tiles.
#[derive(Clone, Copy, Debug)]
pub struct Layout {
    /// Tiles per warp along rows and columns.
    pub tiles: [u64; 2],
    /// Warps per block, along rows.
    pub warps: u64,
    /// The block loops.
    pub blocks: Blocks,
    /// The loops over each warp's tiles.
    pub tile_loops: TileLoops,
}

/// One warp of one tile per block.
pub const ONE_TILE: Layout =
    Layout { tiles: [1, 1], warps: 1, blocks: Blocks::Bound, tile_loops: TileLoops::Rolled };

fn split(schedule: &mut Schedule<Open>, loop_: LoopId, factors: &[u64]) -> Vec<LoopId> {
    let factors = factors.iter().map(|&factor| SplitFactor::new(factor).unwrap()).collect();
    schedule.split(loop_, factors).unwrap()
}

/// `compute`, a product, tensorized with `instruction`.
///
/// Rows split into blocks, warps on `threadIdx.y`, tiles and the
/// instruction's `m`; columns into blocks, tiles and its `n`; the
/// reduction into steps of its `k` staging both operands; the tile's loops
/// innermost.
pub fn tensorized(
    compute: &Arc<ComputeDef>,
    layout: Layout,
    instruction: MmaInstruction,
) -> Schedule<Open> {
    let mut schedule = Schedule::new(Arc::clone(compute));
    let nest = schedule.loops().nest().to_vec();
    let shape = instruction.shape;
    let rows = split(&mut schedule, nest[0], &[layout.warps, layout.tiles[0], shape.m.get()]);
    let columns = split(&mut schedule, nest[1], &[layout.tiles[1], shape.n.get()]);
    let depth = split(&mut schedule, nest[2], &[shape.k.get()]);
    let order = vec![
        rows[0], columns[0], rows[1], depth[0], rows[2], columns[1], rows[3], columns[2], depth[1],
    ];
    schedule.apply(Primitive::Reorder { order }).unwrap();
    let mut binds = vec![(rows[1], ThreadAxis::ThreadY)];
    if layout.blocks == Blocks::Bound {
        binds.extend([(rows[0], ThreadAxis::BlockY), (columns[0], ThreadAxis::BlockX)]);
    }
    for (loop_, axis) in binds {
        schedule.apply(Primitive::Bind { loop_, axis }).unwrap();
    }
    if layout.tile_loops == TileLoops::Unrolled {
        for loop_ in [rows[2], columns[1]] {
            schedule.apply(Primitive::Unroll { loop_ }).unwrap();
        }
    }
    for tensor in [0, 1].map(TensorParamId::new) {
        schedule.apply(Primitive::CacheRead { tensor, at: depth[0] }).unwrap();
    }
    let tile = Primitive::Tensorize { m: rows[3], n: columns[2], k: depth[1], instruction };
    schedule.apply(tile).unwrap();
    schedule
}

/// The inputs of `compute`, each an `exact_tensor` salted by its place.
pub fn exact_inputs(compute: &ComputeDef) -> Vec<HostTensor> {
    let inputs = compute.inputs().iter().zip(0_u64..);
    inputs.map(|(input, salt)| exact_tensor(input.dtype, input.shape.clone(), salt)).collect()
}

/// A `dtype` tensor of `shape` holding integers from -4 to 4, or 0 to 8 if
/// unsigned, varied by `salt`, so every sum of products of such tensors is
/// exact in any order, and no float is subnormal.
pub fn exact_tensor(dtype: DType, shape: Shape, salt: u64) -> HostTensor {
    let count = shape.element_count().get();
    let values = (0..count).map(|n| i64::try_from((3 * n + 7 * salt) % 9).unwrap());
    HostTensor::new(shape, small_integers(dtype, values)).unwrap()
}

/// `values`, each from 0 to 8, as `dtype`: shifted to -4 to 4 unless
/// `dtype` is unsigned.
fn small_integers(dtype: DType, values: impl Iterator<Item = i64>) -> TensorData {
    let centred = values.map(|value| value - 4);
    match dtype {
        DType::F32 => {
            centred.map(|value| f32::from(i8::try_from(value).unwrap())).collect::<Vec<_>>().into()
        }
        DType::F16 => centred.map(F16::from_i64).collect::<Vec<_>>().into(),
        DType::Bf16 => centred.map(Bf16::from_i64).collect::<Vec<_>>().into(),
        DType::F8E4M3Fn => centred
            .map(|value| F8E4M3Fn::from_i64(value, Overflow::Saturate))
            .collect::<Vec<_>>()
            .into(),
        DType::F8E5M2 => centred
            .map(|value| F8E5M2::from_i64(value, Overflow::Saturate))
            .collect::<Vec<_>>()
            .into(),
        DType::I4 => centred
            .map(|value| I4::new(i8::try_from(value).unwrap()).unwrap())
            .collect::<Vec<_>>()
            .into(),
        DType::I8 => centred.map(|value| i8::try_from(value).unwrap()).collect::<Vec<_>>().into(),
        DType::I32 => centred.map(|value| i32::try_from(value).unwrap()).collect::<Vec<_>>().into(),
        DType::U8 => {
            centred.map(|value| u8::try_from(value + 4).unwrap()).collect::<Vec<_>>().into()
        }
        other => panic!("{other:?} has no small integers here"),
    }
}
