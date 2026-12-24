//! A small decoder over a whole context, as exports write one.
//!
//! NOTE: test code shared as a library, so it panics rather than returning
//! an error (D52).

#![expect(
    clippy::unwrap_used,
    clippy::missing_panics_doc,
    reason = "test generators panic on cases they build wrong (D52)"
)]

use crate::families::values::shape;

use ptxc_core::float::Overflow;
use ptxc_core::{Axis, DType, Dim, HostTensor, TensorData};
use ptxc_graph::{
    Activation, AttentionAttrs, AttentionLayout, AttentionMask, BinaryOp, CastAttrs, Causality,
    F32Attr, Graph, GraphBuilder, LayerNormAttrs, LayerNormKind, Layout, Op, Presence, SliceAttrs,
    SliceAxis, SliceStep, StashType, TensorType, TransposeAttrs, UnaryOp, ValueId, ValueName,
};

/// The context's positions.
pub const CONTEXT: u64 = 8;

/// The tokens the model knows.
pub const VOCABULARY: u64 = 11;

const WIDTH: u64 = 8;
const HEADS: u64 = 2;
const HEAD_SIZE: u64 = 4;

/// Each layer's attention has two query heads sharing one of keys and
/// values.
const LAYERS: usize = 2;

/// Weights that differ from each other, the same each time.
struct Weights(u32);

impl Weights {
    fn next(&mut self, dims: &[u64]) -> HostTensor {
        let count = dims.iter().product::<u64>();
        let values: Vec<f32> = (0..count).map(|_| self.draw()).collect();
        HostTensor::new(shape(dims), TensorData::F32(values)).unwrap()
    }

    /// One in -0.5 to 0.5, of a linear congruential generator (Knuth's
    /// MMIX-style constants for 32 bits, from Numerical Recipes).
    fn draw(&mut self) -> f32 {
        self.0 = self.0.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        let high = u16::try_from(self.0 >> 16).unwrap();
        f32::from(high) / f32::from(u16::MAX) - 0.5
    }
}

struct Builder {
    graph: GraphBuilder,
    weights: Weights,
    batch: u64,
}

impl Builder {
    fn add(&mut self, op: Op, operands: &[ValueId]) -> ValueId {
        self.graph.add_node(op, operands.to_vec()).unwrap()[0]
    }

    fn weight(&mut self, dims: &[u64]) -> ValueId {
        let weight = self.weights.next(dims);
        self.graph.add_constant(weight)
    }

    fn project(&mut self, x: ValueId, [from, to]: [u64; 2]) -> ValueId {
        let weight = self.weight(&[from, to]);
        self.add(Op::MatMul, &[x, weight])
    }

    fn norm(&mut self, x: ValueId) -> ValueId {
        let scale = self.weight(&[WIDTH]);
        let attrs = LayerNormAttrs {
            kind: LayerNormKind::Rms,
            axis: Axis::new(2),
            epsilon: F32Attr::new(1e-6),
            stash: StashType::F32,
        };
        self.add(Op::LayerNorm(attrs), &[x, scale])
    }

    fn swap_heads(&mut self, x: ValueId) -> ValueId {
        let permutation = [0, 2, 1, 3].map(Axis::new).to_vec();
        self.add(Op::Transpose(TransposeAttrs { permutation }), &[x])
    }

    /// `x` as `[batch, heads, position, size]`.
    fn heads(&mut self, x: ValueId, heads: u64) -> ValueId {
        let split = shape(&[self.batch, CONTEXT, heads, HEAD_SIZE]);
        let split = self.add(Op::Reshape(split), &[x]);
        self.swap_heads(split)
    }

    /// The rotary tables, cosines and sines, of `[1, 1, position, size]`.
    fn rotary_tables(&mut self) -> [ValueId; 2] {
        let positions: Vec<i64> = (0..).take(usize::try_from(CONTEXT).unwrap()).collect();
        let positions = HostTensor::new(shape(&[CONTEXT]), positions.into()).unwrap();
        let positions = self.graph.add_constant(positions);
        let rows = self.add(Op::Reshape(shape(&[1, CONTEXT, 1])), &[positions]);
        let angles = self.add(Op::Cast(CastAttrs::new(DType::F32, Overflow::Saturate)), &[rows]);
        let frequencies = self.weight(&[HEAD_SIZE]);
        let angles = self.add(Op::Binary(BinaryOp::Mul), &[angles, frequencies]);
        [UnaryOp::Cos, UnaryOp::Sin].map(|function| {
            let table = self.add(Op::Unary(function), &[angles]);
            self.add(Op::Reshape(shape(&[1, 1, CONTEXT, HEAD_SIZE])), &[table])
        })
    }

    fn half(&mut self, x: ValueId, start: u64) -> ValueId {
        let half = SliceAxis {
            axis: Axis::new(3),
            start,
            step: SliceStep::one(),
            length: Dim::new(HEAD_SIZE / 2),
        };
        self.add(Op::Slice(SliceAttrs { axes: vec![half] }), &[x])
    }

    /// `x` turned by its positions' angles.
    fn rotate(&mut self, x: ValueId, [cos, sin]: [ValueId; 2]) -> ValueId {
        let [first, second] = [0, HEAD_SIZE / 2].map(|start| self.half(x, start));
        let negated = self.add(Op::Unary(UnaryOp::Neg), &[second]);
        let turned = self.add(Op::Concat(Axis::new(3)), &[negated, first]);
        let along = self.add(Op::Binary(BinaryOp::Mul), &[x, cos]);
        let across = self.add(Op::Binary(BinaryOp::Mul), &[turned, sin]);
        self.add(Op::Binary(BinaryOp::Add), &[along, across])
    }

    fn attention(&mut self, x: ValueId, tables: [ValueId; 2]) -> ValueId {
        let query = self.project(x, [WIDTH, HEADS * HEAD_SIZE]);
        let [key, value] = [(); 2].map(|()| self.project(x, [WIDTH, HEAD_SIZE]));
        let query = self.heads(query, HEADS);
        let [key, value] = [key, value].map(|x| self.heads(x, 1));
        let [query, key] = [query, key].map(|x| self.rotate(x, tables));
        let attended = self.add(Op::Attention(causal()), &[query, key, value]);
        let attended = self.swap_heads(attended);
        let joined = shape(&[self.batch, CONTEXT, WIDTH]);
        let attended = self.add(Op::Reshape(joined), &[attended]);
        self.project(attended, [WIDTH, WIDTH])
    }

    fn layer(&mut self, x: ValueId, tables: [ValueId; 2]) -> ValueId {
        let normed = self.norm(x);
        let attended = self.attention(normed, tables);
        let x = self.add(Op::Binary(BinaryOp::Add), &[x, attended]);
        let normed = self.norm(x);
        let wide = self.project(normed, [WIDTH, 2 * WIDTH]);
        let gate = self.add(Op::Activation(Activation::Sigmoid), &[wide]);
        let wide = self.add(Op::Binary(BinaryOp::Mul), &[wide, gate]);
        let narrow = self.project(wide, [2 * WIDTH, WIDTH]);
        self.add(Op::Binary(BinaryOp::Add), &[x, narrow])
    }
}

const fn causal() -> AttentionAttrs {
    AttentionAttrs {
        layout: AttentionLayout::Heads,
        mask: AttentionMask::None,
        causality: Causality::Causal,
        past: Presence::Absent,
        present: Presence::Absent,
        nonpad_lengths: Presence::Absent,
        qk_output: None,
        scale: F32Attr::new(0.5),
        softcap: None,
        softmax_precision: DType::F32,
    }
}

/// Logits `[batch, position, token]` of `tokens`, `[batch, position]`: two
/// layers of grouped attention with learned and rotary positions.
pub fn decoder(batch: u64) -> Graph {
    let mut builder = Builder { graph: GraphBuilder::new(), weights: Weights(1), batch };
    let tokens = TensorType::new(DType::I64, shape(&[batch, CONTEXT]), Layout::RowMajor);
    let tokens = builder.graph.add_input(tokens);
    builder.graph.set_name(tokens, ValueName::new("tokens".to_owned()));
    let embedding = builder.weight(&[VOCABULARY, WIDTH]);
    let embedded = builder.add(Op::Gather(Axis::new(0)), &[embedding, tokens]);
    let learned = builder.weight(&[CONTEXT, WIDTH]);
    let mut x = builder.add(Op::Binary(BinaryOp::Add), &[embedded, learned]);
    let tables = builder.rotary_tables();
    for _ in 0..LAYERS {
        x = builder.layer(x, tables);
    }
    let x = builder.norm(x);
    let logits = builder.project(x, [WIDTH, VOCABULARY]);
    builder.graph.set_name(logits, ValueName::new("logits".to_owned()));
    builder.graph.finish(vec![logits]).unwrap()
}

#[cfg(test)]
mod tests {
    use super::{Builder, HEAD_SIZE, Weights, shape};
    use crate::compare::{Tolerance, compare};
    use ptxc_core::{Evaluate, HostTensor, TensorData};
    use ptxc_graph::GraphBuilder;
    use ptxc_interp::Interpreter;

    #[test]
    fn weights_spread_over_a_half_to_either_side_of_zero() {
        let mut weights = Weights(1);

        let drawn: Vec<f32> = (0..1000).map(|_| weights.draw()).collect();

        let least = drawn.iter().copied().fold(f32::INFINITY, f32::min);
        let most = drawn.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        assert!((-0.5..-0.49).contains(&least), "{least}");
        assert!((0.49..=0.5).contains(&most), "{most}");
        assert!(drawn.windows(2).all(|pair| pair[0].to_bits() != pair[1].to_bits()));
    }

    /// Turned by a right angle, `(first, second)` is `(-second, first)`.
    #[test]
    fn a_right_angle_swaps_a_heads_halves_and_negates_the_second() {
        let mut builder = Builder { graph: GraphBuilder::new(), weights: Weights(1), batch: 1 };
        let row = |values: [f32; 4]| {
            HostTensor::new(shape(&[1, 1, 1, HEAD_SIZE]), TensorData::F32(values.to_vec())).unwrap()
        };
        let [x, cos, sin] = [[1.0, 2.0, 3.0, 4.0], [0.0; 4], [1.0; 4]]
            .map(|values| builder.graph.add_constant(row(values)));

        let turned = builder.rotate(x, [cos, sin]);

        let graph = builder.graph.finish(vec![turned]).unwrap();
        let outputs = Interpreter::new(&graph).evaluate(&[]).unwrap();
        let expected = row([-3.0, -4.0, 1.0, 2.0]);
        assert_eq!(compare(&outputs[0], &expected, Tolerance::Exact), Ok(()));
    }
}
