//! `Demands`: which parts of each value a run needs, found from its output
//! back to its inputs.

use super::rows::{Part, Reads, Rows, reads};
use super::{CacheError, OUTPUT_POSITIONS, Window, label};
use crate::pass::PassError;
use ptxc_core::{Axis, Idx, Shape};
use ptxc_graph::{
    AttentionAttrs, AttentionLayout, AttentionMask, Causality, Graph, Node, NodeId,
    NodeOutputIndex, Op, Presence, TensorType, ValueId,
};
use std::collections::{HashMap, HashSet};

/// The parts of each value a run needs.
#[derive(Debug)]
pub(super) struct Demands {
    parts: HashMap<ValueId, Vec<Part>>,
    /// The values computed from the graph's inputs, so not known before it
    /// runs.
    varying: HashSet<ValueId>,
    /// The nodes, each after those it reads.
    order: Vec<NodeId>,
}

impl Demands {
    /// What a run over `window` needs of `graph`.
    pub(super) fn of(graph: &Graph, window: &Window) -> Result<Self, CacheError> {
        let order = graph.topological_order().map_err(PassError::from)?;
        let varying = varying(graph, &order);
        let mut demands = Self { parts: HashMap::new(), varying, order };
        let wanted = Part::Rows { axis: OUTPUT_POSITIONS, rows: window.output_rows() };
        demands.add(graph, window.output, wanted);
        for id in demands.order.clone().into_iter().rev() {
            if let Some(node) = graph.node(id) {
                demands.visit(graph, node)?;
            }
        }
        Ok(demands)
    }

    /// The nodes, each after those it reads.
    pub(super) fn order(&self) -> &[NodeId] {
        &self.order
    }

    /// Whether `value` is computed from the graph's inputs.
    pub(super) fn varies(&self, value: ValueId) -> bool {
        self.varying.contains(&value)
    }

    /// The parts of `value` to compute. Where every token's row is needed,
    /// the last one's is taken from those.
    pub(super) fn parts(&self, value: ValueId) -> Vec<Part> {
        let all = self.parts.get(&value).map_or(&[][..], Vec::as_slice);
        let from_chunk = |part: &Part| match *part {
            Part::Rows { axis, rows: Rows::Last } => {
                all.contains(&Part::Rows { axis, rows: Rows::Chunk })
            }
            _ => false,
        };
        all.iter().copied().filter(|part| !from_chunk(part)).collect()
    }

    /// The parts of `node` to compute, over all its outputs. Rows of a value
    /// known before the graph runs are read from its table instead.
    pub(super) fn node_parts(&self, node: &Node) -> Vec<Part> {
        let mut parts = Vec::new();
        for &output in node.outputs() {
            for part in self.parts(output) {
                let computed = part == Part::Whole || self.varies(output);
                if computed && !parts.contains(&part) {
                    parts.push(part);
                }
            }
        }
        parts
    }

    /// Adds what computing `node`'s parts needs of its operands.
    fn visit(&mut self, graph: &Graph, node: &Node) -> Result<(), CacheError> {
        for part in self.node_parts(node) {
            let needed = operand_parts(graph, node, part)?;
            for (&operand, needed) in node.operands().iter().zip(needed) {
                if needed == Part::Whole && self.varies(operand) {
                    return Err(CacheError::EveryPosition {
                        value: output_label(graph, node),
                        operand: label(graph, operand),
                    });
                }
                self.add(graph, operand, needed);
            }
        }
        Ok(())
    }

    /// Adds `part` to what is needed of `value`: of an input, every token,
    /// which is what a run is given.
    fn add(&mut self, graph: &Graph, value: ValueId, part: Part) {
        let given = graph.inputs().iter().any(|&input| input == value);
        let part = match part {
            Part::Rows { axis, .. } if given => Part::Rows { axis, rows: Rows::Chunk },
            other => other,
        };
        let parts = self.parts.entry(value).or_default();
        if !parts.contains(&part) {
            parts.push(part);
        }
    }
}

/// The values computed from the graph's inputs.
fn varying(graph: &Graph, order: &[NodeId]) -> HashSet<ValueId> {
    let mut varying: HashSet<ValueId> = graph.inputs().iter().copied().collect();
    for node in order.iter().filter_map(|&id| graph.node(id)) {
        if node.operands().iter().any(|operand| varying.contains(operand)) {
            varying.extend(node.outputs());
        }
    }
    varying
}

/// The part of each operand that `part` of `node`'s outputs needs.
pub(super) fn operand_parts(
    graph: &Graph,
    node: &Node,
    part: Part,
) -> Result<Vec<Part>, CacheError> {
    let Part::Rows { axis, rows } = part else {
        return Ok(node.operands().iter().map(|_| Part::Whole).collect());
    };
    let types: Vec<&TensorType> =
        node.operands().iter().map(|&operand| graph.value(operand).ty()).collect();
    if let Op::Attention(attrs) = node.op() {
        if !keeps_keys(attrs, &types, axis) {
            return Err(CacheError::Attention(output_label(graph, node)));
        }
        let kept = Part::Rows { axis, rows: Rows::Chunk };
        return Ok(vec![Part::Rows { axis, rows }, kept, kept]);
    }
    let known = reads(node.op(), &types, (output_shape(graph, node), axis)).ok_or_else(|| {
        CacheError::Together { value: output_label(graph, node), op: Box::new(node.op().clone()) }
    })?;
    Ok(known.into_iter().map(|operand: Reads| operand.part(rows)).collect())
}

/// Whether attention's keys and values are its queries' own sequence, of
/// which each query reads those up to itself, along `axis`.
fn keeps_keys(attrs: &AttentionAttrs, operands: &[&TensorType], axis: Axis) -> bool {
    let sequence = match attrs.layout {
        AttentionLayout::Heads => Axis::new(2),
        AttentionLayout::Packed { .. } | AttentionLayout::SequenceMajor => Axis::new(1),
    };
    let mut lengths = operands.iter().map(|operand| operand.shape().dim(axis));
    let first = lengths.next();
    axis == sequence
        && attrs.causality == Causality::Causal
        && attrs.mask == AttentionMask::None
        && attrs.qk_output.is_none()
        && [attrs.past, attrs.present].iter().all(|cache| *cache == Presence::Absent)
        && lengths.all(|length| Some(length) == first)
}

/// `node` as an error names it: by its first output.
fn output_label(graph: &Graph, node: &Node) -> String {
    label(graph, first_output(node))
}

/// The shape of `node`'s first output, along whose axes its rows run.
pub(super) fn output_shape<'g>(graph: &'g Graph, node: &Node) -> &'g Shape {
    graph.value(first_output(node)).ty().shape()
}

/// `node`'s first output, which every op has.
fn first_output(node: &Node) -> ValueId {
    node.outputs()[NodeOutputIndex::new(0)]
}
