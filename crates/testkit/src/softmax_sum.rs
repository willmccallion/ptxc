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

use crate::families::cases::single_node;
use ptxc_core::float::{F16, Overflow};
use ptxc_core::{DType, Dim, HostTensor, Idx, Shape, TensorData};
use ptxc_graph::{
    AttentionAttrs, AttentionLayout, AttentionMask, Causality, F32Attr, Graph, Op, Presence,
};
use ptxc_loop::{
    BinaryOp, ComputeBuilder, ComputeDef, ComputeName, LoopId, Open, Primitive, ReduceOp, Scalar,
    Schedule, SplitFactor, TensorExpr, TensorName, TensorParamId, ThreadAxis, VarName,
};
use ptxc_target::{MmaShape, SmVersion, preset};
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

/// `value`, of `from`, as `to`: itself where they are one type.
fn widened(value: TensorExpr, from: DType, to: DType) -> TensorExpr {
    if from == to {
        return value;
    }
    TensorExpr::Cast { to, overflow: Overflow::NonFinite, value: Box::new(value) }
}

fn mul(lhs: TensorExpr, rhs: TensorExpr) -> TensorExpr {
    TensorExpr::Binary(BinaryOp::Mul, Box::new(lhs), Box::new(rhs))
}

/// `y[row, e] = softmax sum over key of SCALE * q[row] . k[key], v[key, e]`,
/// with a key hidden (its logit negative infinity) where `hidden[row, key]`
/// holds, if `masked`, on f32 inputs.
pub fn attention(extents: Attention, masked: bool) -> Arc<ComputeDef> {
    typed_attention(extents, masked, DType::F32)
}

/// As `attention`, on inputs of `dtype` widened to f32, as `ptxc-lower`
/// widens attention's operands, and an output of `dtype`.
pub fn typed_attention(extents: Attention, masked: bool, dtype: DType) -> Arc<ComputeDef> {
    keyed_attention(extents, (masked, Keys::All), dtype)
}

/// Which keys each row of a `keyed_attention` sees.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Keys {
    /// Every key.
    All,
    /// The keys up to the row's own position plus `past`, as causal
    /// attention's queries see after a cache of `past` keys (D119).
    UpToRow {
        /// The keys before the rows' first.
        past: u64,
    },
    /// The first keys, as many as a last input, `i64[1]`, counts, as a
    /// query sees a cache as far as it is filled (D162).
    Filled,
}

/// As `typed_attention`, each row seeing `keys`.
pub fn keyed_attention(
    extents: Attention,
    (masked, keys_seen): (bool, Keys),
    dtype: DType,
) -> Arc<ComputeDef> {
    let Attention { rows, keys, depth, width } = extents;
    let mut compute = ComputeBuilder::new(ComputeName::new("attention"));
    let query = compute.input(TensorName::new("q"), dtype, shape(&[rows, depth]));
    let key_input = compute.input(TensorName::new("k"), dtype, shape(&[keys, depth]));
    let value = compute.input(TensorName::new("v"), dtype, shape(&[keys, width]));
    let wide = |read: TensorExpr| widened(read, dtype, DType::F32);
    let hidden =
        masked.then(|| compute.input(TensorName::new("hidden"), DType::Bool, shape(&[rows, keys])));
    let (_, row) = compute.spatial(VarName::new("row"), Dim::new(rows));
    let (_, element) = compute.spatial(VarName::new("e"), Dim::new(width));
    let (key_axis, key) = compute.reduce_axis(VarName::new("key"), Dim::new(keys));
    let (depth_axis, at) = compute.reduce_axis(VarName::new("d"), Dim::new(depth));
    let product = mul(
        wide(TensorExpr::load(query, vec![row, at])),
        wide(TensorExpr::load(key_input, vec![key, at])),
    );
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
        value: Box::new(wide(TensorExpr::load(value, vec![key, element]))),
        visible: match keys_seen {
            Keys::All => None,
            Keys::UpToRow { past } => {
                let past = compute.exprs().constant(i64::try_from(past).unwrap());
                Some(compute.exprs().add(row, past))
            }
            Keys::Filled => {
                let filled = compute.input(TensorName::new("filled"), DType::I64, shape(&[1]));
                let first = compute.exprs().constant(0);
                let count = compute.loaded_index(VarName::new("count"), filled, vec![first]);
                let before = compute.exprs().constant(-1);
                Some(compute.exprs().add(count, before))
            }
        },
    };
    compute.output(TensorName::new("y"), widened(weighted, DType::F32, dtype));
    Arc::new(compute.finish().unwrap())
}

/// `count` multiples of 1/256 in `[-2, 2)`, which f16 holds exactly, the
/// same for each `seed`.
fn values(count: u64, seed: u32) -> Vec<f32> {
    let mut state = seed;
    (0..count)
        .map(|_| {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            let steps = u16::try_from(state >> 22).unwrap();
            f32::from(steps) / 256.0 - 2.0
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

    /// The inputs as f32 tensors, in the definition's order.
    pub fn tensors(&self, extents: Attention) -> Vec<HostTensor> {
        self.encoded(extents, |values| TensorData::F32(values.to_vec()))
    }

    /// The inputs as tensors whose queries, keys and values are f16, which
    /// holds them exactly, in the definition's order.
    pub fn half_tensors(&self, extents: Attention) -> Vec<HostTensor> {
        self.encoded(extents, |values| {
            TensorData::F16(values.iter().map(|&value| F16::from_f32(value)).collect())
        })
    }

    /// The inputs as tensors, queries, keys and values as `encode` stores
    /// them.
    fn encoded(
        &self,
        extents: Attention,
        encode: impl Fn(&[f32]) -> TensorData,
    ) -> Vec<HostTensor> {
        let Attention { rows, keys, depth, width } = extents;
        let tensor =
            |dims: &[u64], values: &[f32]| HostTensor::new(shape(dims), encode(values)).unwrap();
        let mut tensors = vec![
            tensor(&[rows, depth], &self.q),
            tensor(&[keys, depth], &self.k),
            tensor(&[keys, width], &self.v),
        ];
        if let Some(hidden) = &self.hidden {
            let data = TensorData::Bool(hidden.clone());
            tensors.push(HostTensor::new(shape(&[rows, keys]), data).unwrap());
        }
        tensors
    }
}

/// The loops of a FlashAttention-2 nest, by role.
#[derive(Clone, Copy, Debug)]
pub struct FlashNest {
    /// A warp's 16 rows each, bound to `threadIdx.y`.
    pub warps: LoopId,
    /// Steps of 16 keys.
    pub key_steps: LoopId,
    /// Steps of 16 of the product's depth.
    pub depth_steps: LoopId,
    /// Steps of 8 output elements.
    pub element_steps: LoopId,
    /// The tile's 16 rows.
    pub rows: LoopId,
    /// The tile's 8 output elements.
    pub elements: LoopId,
    /// The tile's 16 keys.
    pub keys: LoopId,
    /// The product's 16-deep step.
    pub depth: LoopId,
}

fn split(schedule: &mut Schedule<Open>, loop_: LoopId, factor: u64) -> [LoopId; 2] {
    let parts = schedule.split(loop_, vec![SplitFactor::new(factor).unwrap()]).unwrap();
    [parts[0], parts[1]]
}

/// `attention`'s nest split into a warp per 16 rows, steps of 16 keys and
/// depth and of 8 elements, and the tile innermost.
pub fn flash_nest(compute: &Arc<ComputeDef>) -> (Schedule<Open>, FlashNest) {
    let mut schedule = Schedule::new(Arc::clone(compute));
    let [row, element, key, at]: [LoopId; 4] = schedule.loops().nest().try_into().unwrap();
    let [warps, rows] = split(&mut schedule, row, 16);
    let [element_steps, elements] = split(&mut schedule, element, 8);
    let [key_steps, keys] = split(&mut schedule, key, 16);
    let [depth_steps, depth] = split(&mut schedule, at, 16);
    let order = vec![warps, key_steps, depth_steps, element_steps, rows, elements, keys, depth];
    schedule.apply(Primitive::Reorder { order }).unwrap();
    let nest =
        FlashNest { warps, key_steps, depth_steps, element_steps, rows, elements, keys, depth };
    (schedule, nest)
}

/// The nest with its warps bound, Q, K and V staged at the loops
/// `staged_at` picks, and the tile tensorized as FlashAttention-2's
/// kernel computes it (D115).
pub fn flash(
    compute: &Arc<ComputeDef>,
    staged_at: impl Fn(&FlashNest) -> [LoopId; 3],
) -> Schedule<Open> {
    let (mut schedule, nest) = flash_nest(compute);
    let bind = Primitive::Bind { loop_: nest.warps, axis: ThreadAxis::ThreadY };
    schedule.apply(bind).unwrap();
    for (tensor, at) in staged_at(&nest).into_iter().enumerate() {
        let cache = Primitive::CacheRead { tensor: TensorParamId::new(tensor), at };
        schedule.apply(cache).unwrap();
    }
    schedule.apply(tensorize(&nest)).unwrap();
    schedule
}

/// The nest's tile tensorized by `sm_89`'s f16 `m16n8k16` with an f32 sum.
pub fn tensorize(nest: &FlashNest) -> Primitive {
    let shape = MmaShape { m: Dim::new(16), n: Dim::new(8), k: Dim::new(16) };
    let target = preset(SmVersion::SM_89).unwrap();
    let instruction = target.mma_instruction(shape, DType::F16, DType::F32).unwrap();
    Primitive::Tensorize { m: nest.rows, n: nest.elements, k: nest.keys, instruction }
}

/// Q, K and V each staged at the key steps.
pub const fn at_key_steps(nest: &FlashNest) -> [LoopId; 3] {
    [nest.key_steps; 3]
}

/// `dims` of f16, each element in `[-1, 1)` from its position and `salt`,
/// as halves hold exactly.
fn halves(dims: &[u64], salt: u64) -> HostTensor {
    let count: u64 = dims.iter().product();
    let element = |at: u64| {
        let steps = u16::try_from((at * 37 + salt * 11) % 64).unwrap();
        F16::from_f32(f32::from(steps) / 32.0 - 1.0)
    };
    HostTensor::new(shape(dims), TensorData::F16((0..count).map(element).collect())).unwrap()
}

/// How a `half_attention` hides keys.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Hiding {
    /// BERT's way: an additive mask hiding every 13th key of each batch.
    Mask,
    /// GPT-2's way: each query sees its own key and those before it.
    Causal,
}

/// The 4-D layouts a `half_attention` takes its operands in.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HalfLayout {
    /// `[batch, heads, sequence, size]`, as ONNX's 4-D `Attention`.
    Heads,
    /// `[batch, sequence, heads, size]`, as the attention rules leave
    /// BERT's and GPT-2's.
    SequenceMajor,
}

/// BERT's or GPT-2's attention in miniature: a graph of one f16
/// `Attention` of `[batch, heads, sequence, size]` extents laid out as
/// `layout` says, hiding keys as `hiding` says; its inputs, and those
/// extents.
pub fn half_attention(hiding: Hiding, layout: HalfLayout) -> ([u64; 4], (Graph, Vec<HostTensor>)) {
    let (mask, causality) = match hiding {
        Hiding::Mask => (AttentionMask::Additive, Causality::Full),
        Hiding::Causal => (AttentionMask::None, Causality::Causal),
    };
    let attrs = AttentionAttrs {
        layout: match layout {
            HalfLayout::Heads => AttentionLayout::Heads,
            HalfLayout::SequenceMajor => AttentionLayout::SequenceMajor,
        },
        mask,
        causality,
        past: Presence::Absent,
        present: Presence::Absent,
        nonpad_lengths: Presence::Absent,
        qk_output: None,
        scale: F32Attr::new(0.125),
        softcap: None,
        softmax_precision: DType::F32,
    };
    let extents = [2, 2, 64, 64];
    let [batch, heads, sequence, size] = extents;
    let dims = match layout {
        HalfLayout::Heads => extents,
        HalfLayout::SequenceMajor => [batch, sequence, heads, size],
    };
    let hidden = |at: u64| F16::from_f32(if at.is_multiple_of(13) { -10_000.0 } else { 0.0 });
    let mask = TensorData::F16((0..batch * sequence).map(hidden).collect());
    let mask = HostTensor::new(shape(&[batch, 1, 1, sequence]), mask).unwrap();
    let mut inputs: Vec<HostTensor> = (0..3).map(|salt| halves(&dims, salt)).collect();
    if hiding == Hiding::Mask {
        inputs.push(mask);
    }
    (extents, (single_node(Op::Attention(attrs), &inputs), inputs))
}
