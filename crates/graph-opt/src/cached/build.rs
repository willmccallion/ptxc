//! `Derivation`: the cached graph, built node by node from the parts of
//! each value a run needs.

use super::demand::{Demands, operand_parts, output_shape};
use super::rows::{Part, Rows, with_extent, with_rows};
use super::{CacheError, OUTPUT_POSITIONS, Window, label};
use crate::known::constant_value;
use ptxc_core::{Axis, DType, Dim, HostTensor, Shape, TensorData};
use ptxc_graph::{
    BinaryOp, Graph, GraphBuilder, Layout, Node, NodeError, Op, State, TensorType, ValueDef,
    ValueId, ValueName,
};
use std::collections::HashMap;

/// The input giving the position of a run's first token.
const START: &str = "start";

/// The input giving which of a run's tokens the output is wanted after.
const LAST: &str = "last";

/// A cached graph being built.
#[derive(Debug)]
pub(super) struct Derivation<'g> {
    pub(super) source: &'g Graph,
    pub(super) window: &'g Window,
    demands: &'g Demands,
    pub(super) builder: GraphBuilder,
    /// What each part of a source value is here.
    made: HashMap<(ValueId, Part), ValueId>,
    /// The source values known before the graph runs, as they are evaluated.
    known: HashMap<ValueId, HostTensor>,
    /// `start`, and which token's output is wanted: `last`, or a run's only
    /// token.
    pub(super) start: ValueId,
    pub(super) last: Option<ValueId>,
    /// Each cache as it is after a run, in the order of the inputs giving
    /// it before.
    pub(super) caches: Vec<ValueId>,
}

impl<'g> Derivation<'g> {
    /// The graph with its inputs but the caches.
    pub(super) fn new(
        source: &'g Graph,
        window: &'g Window,
        demands: &'g Demands,
    ) -> Result<Self, CacheError> {
        let mut builder = GraphBuilder::new();
        let mut made = HashMap::new();
        for &input in source.inputs() {
            match demands.parts(input)[..] {
                [] => {}
                [part] => {
                    let given = add_chunk_input(&mut builder, (source, window), (input, part))?;
                    let _: Option<ValueId> = made.insert((input, part), given);
                }
                _ => return Err(CacheError::InputTwice(label(source, input))),
            }
        }
        let start = add_scalar_input(&mut builder, START);
        let last =
            (window.output_rows() == Rows::Last).then(|| add_scalar_input(&mut builder, LAST));
        let (known, caches) = (HashMap::new(), Vec::new());
        Ok(Self { source, window, demands, builder, made, known, start, last, caches })
    }

    /// The finished graph.
    pub(super) fn run(mut self) -> Result<Graph, CacheError> {
        for &id in self.demands.order() {
            let Some(node) = self.source.node(id) else { continue };
            for part in self.demands.node_parts(node) {
                self.add_node(node, part)?;
            }
        }
        if self.caches.is_empty() {
            return Err(CacheError::NoAttention);
        }
        let rows = self.window.output_rows();
        let output = self.part(self.window.output, Part::Rows { axis: OUTPUT_POSITIONS, rows })?;
        let given = self.source.outputs().ids().next();
        if let Some(name) = given.and_then(|output| self.source.output_name(output)) {
            self.builder.set_name(output, name.clone());
        }
        self.finish(output)
    }

    /// The graph returning `output` and each cache, which it keeps.
    fn finish(self, output: ValueId) -> Result<Graph, CacheError> {
        let caches = self.caches.len();
        let mut graph = self.builder.finish([vec![output], self.caches].concat())?;
        let first = graph.inputs().len() - caches;
        let pairs = graph.inputs().ids().skip(first).zip(graph.outputs().ids().skip(1));
        let states: Vec<State> = pairs.map(|(input, output)| State { input, output }).collect();
        for state in states {
            graph.keep(state)?;
        }
        Ok(graph)
    }

    /// Adds what computes `part` of `node`'s outputs.
    fn add_node(&mut self, node: &Node, part: Part) -> Result<(), CacheError> {
        let needed = operand_parts(self.source, node, part)?;
        let read = node.operands().iter().copied().zip(needed);
        let (op, operands) = match (node.op(), part) {
            (Op::Attention(attrs), Part::Rows { axis, rows }) => {
                self.attention(*attrs, read.collect(), (axis, rows))?
            }
            (op, Part::Rows { axis, rows }) => {
                let output = (output_shape(self.source, node), axis);
                (with_rows(op, output, self.window.count(rows))?, self.operands(read)?)
            }
            (op, Part::Whole) => (op.clone(), self.operands(read)?),
        };
        let outputs = self.builder.add_node(op, operands)?;
        for (&old, new) in node.outputs().iter().zip(outputs) {
            if let Some(name) = self.source.value(old).name() {
                self.builder.set_name(new, name.clone());
            }
            let _: Option<ValueId> = self.made.insert((old, part), new);
        }
        Ok(())
    }

    fn operands(
        &mut self,
        read: impl Iterator<Item = (ValueId, Part)>,
    ) -> Result<Vec<ValueId>, CacheError> {
        read.map(|(value, part)| self.part(value, part)).collect()
    }

    /// `part` of the source's `value`, whose node, if it has one, came
    /// before.
    pub(super) fn part(&mut self, value: ValueId, part: Part) -> Result<ValueId, CacheError> {
        if let Some(&made) = self.made.get(&(value, part)) {
            return Ok(made);
        }
        let made = match (part, self.source.value(value).def()) {
            (Part::Whole, ValueDef::Constant(constant)) => {
                let whole = self.builder.add_constant(self.source.constant(constant).clone());
                if let Some(name) = self.source.value(value).name() {
                    self.builder.set_name(whole, name.clone());
                }
                whole
            }
            (Part::Whole, _) => return Err(NodeError::NotLive(value).into()),
            (Part::Rows { axis, rows }, _) if !self.demands.varies(value) => {
                let table = self.table(value)?;
                let positions = self.positions(rows)?;
                self.add(Op::Gather(axis), &[table, positions])?
            }
            (Part::Rows { axis, .. }, _) => self.last_of_chunk(value, axis)?,
        };
        let _: Option<ValueId> = self.made.insert((value, part), made);
        Ok(made)
    }

    /// All of `value`, known before the graph runs, as a constant.
    fn table(&mut self, value: ValueId) -> Result<ValueId, CacheError> {
        let table = constant_value(self.source, value, &mut self.known)?;
        let table = table.ok_or(NodeError::NotLive(value))?;
        Ok(self.builder.add_constant(table))
    }

    /// The last token's row of `value`, whose every token's was computed.
    fn last_of_chunk(&mut self, value: ValueId, axis: Axis) -> Result<ValueId, CacheError> {
        let chunk = self.made.get(&(value, Part::Rows { axis, rows: Rows::Chunk })).copied();
        let (Some(chunk), Some(last)) = (chunk, self.last) else {
            return Err(NodeError::NotLive(value).into());
        };
        self.add(Op::Gather(axis), &[chunk, last])
    }

    /// The positions in the context of `rows`.
    fn positions(&mut self, rows: Rows) -> Result<ValueId, CacheError> {
        match (rows, self.last) {
            (Rows::Last, Some(last)) => self.sum(self.start, last),
            (Rows::Chunk, Some(_)) => {
                let offsets = (0_i64..).zip(0..self.window.chunk.get()).map(|(offset, _)| offset);
                let offsets = self.add_integers(offsets.collect())?;
                self.sum(self.start, offsets)
            }
            (_, None) => Ok(self.start),
        }
    }

    pub(super) fn sum(&mut self, lhs: ValueId, rhs: ValueId) -> Result<ValueId, CacheError> {
        self.add(Op::Binary(BinaryOp::Add), &[lhs, rhs])
    }

    pub(super) fn add_integers(&mut self, integers: Vec<i64>) -> Result<ValueId, CacheError> {
        let count = u64::try_from(integers.len()).unwrap_or(u64::MAX);
        let tensor = HostTensor::new(Shape::vector(Dim::new(count)), TensorData::I64(integers))?;
        Ok(self.builder.add_constant(tensor))
    }

    /// Adds a node of one output.
    pub(super) fn add(&mut self, op: Op, operands: &[ValueId]) -> Result<ValueId, CacheError> {
        let outputs = self.builder.add_node(op, operands.to_vec())?;
        let missing = || NodeError::NotLive(operands[0]);
        Ok(outputs.into_iter().next().ok_or_else(missing)?)
    }
}

/// The input giving `part` of the source's `input`: the rows a run reads.
fn add_chunk_input(
    builder: &mut GraphBuilder,
    (source, window): (&Graph, &Window),
    (input, part): (ValueId, Part),
) -> Result<ValueId, CacheError> {
    let whole = source.value(input).ty();
    let shape = match part {
        Part::Whole => whole.shape().clone(),
        Part::Rows { axis, .. } => with_extent(whole.shape(), axis, window.chunk)?,
    };
    let given = builder.add_input(TensorType::new(whole.dtype(), shape, Layout::RowMajor));
    if let Some(name) = source.value(input).name() {
        builder.set_name(given, name.clone());
    }
    Ok(given)
}

/// An i64 input of one element.
fn add_scalar_input(builder: &mut GraphBuilder, name: &str) -> ValueId {
    let shape = Shape::vector(Dim::new(1));
    let input = builder.add_input(TensorType::new(DType::I64, shape, Layout::RowMajor));
    builder.set_name(input, ValueName::new(name.to_owned()));
    input
}
