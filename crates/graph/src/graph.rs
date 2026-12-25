//! `Graph`: node, value and constant arenas plus the graph's inputs and outputs.

use crate::node::{Node, NodeId, NodeOutputIndex, NodeSlot, OperandIndex};
use crate::ops::{Op, TypeError, TypeRule};
use crate::state::State;
use crate::tensor_type::{Layout, TensorType};
use crate::value::{
    ConstantId, GraphInputIndex, GraphOutputIndex, Use, Value, ValueDef, ValueId, ValueName,
};
use ptxc_core::{HostTensor, IndexVec};
use std::sync::Arc;
use thiserror::Error;

/// A node that cannot be added.
#[derive(Clone, Debug, PartialEq, Eq, Error)]
pub enum NodeError {
    /// An operand that is not a live value of this graph.
    #[error("operand {0:?} is not a live value of this graph")]
    NotLive(ValueId),
    /// Operands the op's type rule rejects.
    #[error("{op:?}: {source}")]
    Type {
        /// The op, boxed so the error stays small.
        op: Box<Op>,
        /// Why its type rule rejected the operands.
        source: TypeError,
    },
}

/// An SSA dataflow graph in typed arenas, in the style of XLA's HLO module
/// (D2). Built by `GraphBuilder` and changed only through `Rewriter`, which
/// keep the use lists in step with the nodes.
#[derive(Clone, Debug, Default)]
pub struct Graph {
    pub(crate) nodes: IndexVec<NodeId, NodeSlot>,
    pub(crate) values: IndexVec<ValueId, Value>,
    /// Shared with the graphs made from this one.
    pub(crate) constants: IndexVec<ConstantId, Arc<HostTensor>>,
    pub(crate) uses: IndexVec<ValueId, Vec<Use>>,
    pub(crate) inputs: IndexVec<GraphInputIndex, ValueId>,
    pub(crate) outputs: IndexVec<GraphOutputIndex, ValueId>,
    pub(crate) output_names: IndexVec<GraphOutputIndex, Option<ValueName>>,
    pub(crate) states: Vec<State>,
}

impl Graph {
    /// The node `id`, or `None` if it has been erased.
    pub fn node(&self, id: NodeId) -> Option<&Node> {
        self.nodes.get(id).and_then(NodeSlot::live)
    }

    /// The live nodes in id order, which is not in general a topological
    /// order once a graph has been rewritten.
    pub fn nodes(&self) -> impl Iterator<Item = (NodeId, &Node)> {
        self.nodes.iter_enumerated().filter_map(|(id, slot)| Some((id, slot.live()?)))
    }

    /// Every value in id order, those of erased nodes included.
    pub fn values(&self) -> impl Iterator<Item = (ValueId, &Value)> {
        self.values.iter_enumerated()
    }

    /// The value `id`, which must come from this graph.
    pub fn value(&self, id: ValueId) -> &Value {
        &self.values[id]
    }

    /// The constant tensor `id`, which must come from this graph.
    pub fn constant(&self, id: ConstantId) -> &HostTensor {
        &self.constants[id]
    }

    /// The constant tensor `id`, which must come from this graph, for another
    /// graph to hold without a copy of its elements.
    pub fn shared_constant(&self, id: ConstantId) -> Arc<HostTensor> {
        Arc::clone(&self.constants[id])
    }

    /// Every place `value`, a value of this graph, is read.
    pub fn uses(&self, value: ValueId) -> &[Use] {
        &self.uses[value]
    }

    /// The graph inputs, in order.
    pub const fn inputs(&self) -> &IndexVec<GraphInputIndex, ValueId> {
        &self.inputs
    }

    /// The graph outputs, in order.
    pub const fn outputs(&self) -> &IndexVec<GraphOutputIndex, ValueId> {
        &self.outputs
    }

    /// The name of output `index`, which it keeps whichever value a rewrite
    /// makes it read (D79).
    pub fn output_name(&self, index: GraphOutputIndex) -> Option<&ValueName> {
        self.output_names.get(index).and_then(Option::as_ref)
    }

    /// The node defining `value`, if a node defines it.
    pub fn producer(&self, value: ValueId) -> Option<NodeId> {
        match self.values.get(value)?.def {
            ValueDef::Output { node, .. } => Some(node),
            ValueDef::Input(_) | ValueDef::Constant(_) => None,
        }
    }

    /// Whether `id` is a value of this graph whose definition still exists.
    pub fn is_live(&self, id: ValueId) -> bool {
        self.values.get(id).is_some_and(|value| match value.def {
            ValueDef::Output { node, .. } => self.node(node).is_some(),
            ValueDef::Input(_) | ValueDef::Constant(_) => true,
        })
    }

    /// Stores `value` in `layout`: its element type and shape stay as they
    /// are, and every op lowers to read and write it in its layout (D92).
    pub fn set_layout(&mut self, value: ValueId, layout: Layout) {
        let ty = &mut self.values[value].ty;
        *ty = ty.clone().with_layout(layout);
    }

    pub(crate) fn push_input(&mut self, ty: TensorType) -> ValueId {
        let index = self.inputs.next_id();
        let value = self.push_value(ty, ValueDef::Input(index));
        let _: GraphInputIndex = self.inputs.push(value);
        value
    }

    pub(crate) fn push_constant(&mut self, tensor: Arc<HostTensor>) -> ValueId {
        let ty = TensorType::new(tensor.dtype(), tensor.shape().clone(), Layout::RowMajor);
        let constant = self.constants.push(tensor);
        self.push_value(ty, ValueDef::Constant(constant))
    }

    /// Makes `value`, a live value of this graph, its next output, named as
    /// the value is.
    pub(crate) fn push_output(&mut self, value: ValueId) -> Result<GraphOutputIndex, NodeError> {
        let name = self.values.get(value).and_then(|value| value.name.clone());
        self.push_output_as(value, name)
    }

    /// Makes `value`, a live value of this graph, its next output, called
    /// `name`.
    pub(crate) fn push_output_as(
        &mut self,
        value: ValueId,
        name: Option<ValueName>,
    ) -> Result<GraphOutputIndex, NodeError> {
        if !self.is_live(value) {
            return Err(NodeError::NotLive(value));
        }
        let index = self.outputs.push(value);
        let _: GraphOutputIndex = self.output_names.push(name);
        self.uses[value].push(Use::GraphOutput(index));
        Ok(index)
    }

    /// Adds a node, inferring its output types from its op's type rule.
    pub(crate) fn push_node(
        &mut self,
        op: Op,
        operands: Vec<ValueId>,
    ) -> Result<Vec<ValueId>, NodeError> {
        let output_types = self.infer(&op, &operands)?;
        let node = self.nodes.next_id();
        let mut outputs: IndexVec<NodeOutputIndex, ValueId> = IndexVec::new();
        for ty in output_types {
            let value = self.push_value(ty, ValueDef::Output { node, index: outputs.next_id() });
            let _: NodeOutputIndex = outputs.push(value);
        }
        let operands: IndexVec<OperandIndex, ValueId> = operands.into_iter().collect();
        for (index, &operand) in operands.iter_enumerated() {
            self.uses[operand].push(Use::Operand { node, index });
        }
        let output_ids = outputs.iter().copied().collect();
        let _: NodeId = self.nodes.push(NodeSlot::Live(Node { op, operands, outputs }));
        Ok(output_ids)
    }

    fn infer(&self, op: &Op, operands: &[ValueId]) -> Result<Vec<TensorType>, NodeError> {
        let types = operands
            .iter()
            .map(|&id| {
                if self.is_live(id) { Ok(&self.values[id].ty) } else { Err(NodeError::NotLive(id)) }
            })
            .collect::<Result<Vec<_>, _>>()?;
        op.infer(&types).map_err(|source| NodeError::Type { op: Box::new(op.clone()), source })
    }

    fn push_value(&mut self, ty: TensorType, def: ValueDef) -> ValueId {
        let _: ValueId = self.uses.push(Vec::new());
        self.values.push(Value { ty, def, name: None })
    }
}
